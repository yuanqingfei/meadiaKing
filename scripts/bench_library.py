"""Isolated large-library acceptance checks. Uses temporary data only."""
import argparse
import contextlib
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import psutil
from PIL import Image

from mediaking import config, indexer, search
from mediaking.db import DB
from mediaking.engine import MediaEngine

PROCESS = psutil.Process()


def report(stage, **data):
    mem = PROCESS.memory_info()
    print(json.dumps(dict(stage=stage, utc=datetime.now(timezone.utc).isoformat(),
                          rss_mib=round(mem.rss / 2**20, 1),
                          peak_mib=round(getattr(mem, "peak_wset", mem.rss) / 2**20, 1),
                          **data)), flush=True, file=sys.__stdout__)


class Synthetic:
    def __init__(self):
        self.rows = np.eye(512, dtype=np.float32)

    def images(self, images):
        return self.rows[[im.getpixel((0, 0))[0] for im in images]]

    def texts(self, prompts):
        return self.rows[[0] * len(prompts)]


def index_pass(base, stop_at=0, clip=False):
    indexer.Gazetteer = lambda *_: None
    if not clip:
        indexer.get_embedder = lambda _: Synthetic()
    start = time.perf_counter()

    def progress(event):
        if event["stage"] == "photos":
            done = event["done"]
            if stop_at and done >= stop_at:
                os._exit(73)  # abrupt worker termination, in disposable child only
            if done % 1000 < 32:
                report("photos", done=done, seconds=round(time.perf_counter() - start, 2))

    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink):
        result = MediaEngine(base / "test.db").index(
            [base / "album"], model_name=config.MODEL_NAME if clip else "synthetic",
            progress=progress, defer_ocr=True)
    report("pass", seconds=round(time.perf_counter() - start, 3), **result["totals"])
    return result["totals"]


def files(base, n, clip):
    album = base / "album"
    album.mkdir()
    samples = []
    for i in range(256):
        stream = io.BytesIO()
        Image.new("RGB", (96, 96), (i, i, i)).save(stream, format="JPEG", quality=95)
        samples.append(stream.getvalue())
    start = time.perf_counter()
    for i in range(n):
        if i % 1000 == 0:
            folder = album / str(i // 1000)
            folder.mkdir()
        (folder / f"{i}.jpg").write_bytes(samples[i % 256])
        if (i + 1) % 10000 == 0:
            report("created", count=i + 1)
    report("generated", n=n, seconds=time.perf_counter() - start)
    cmd = [sys.executable, str(Path(__file__).resolve()), "interrupt", "--count", str(n)]
    if clip:
        cmd.append("--clip")
    child = subprocess.run(cmd, cwd=base)
    assert child.returncode == 73, child
    db = DB(base / "test.db")
    committed = db.conn.execute("SELECT count(*) FROM media").fetchone()[0]
    db.conn.close()
    report("interrupted", committed=committed)
    assert 0 < committed < n
    resumed = index_pass(base, clip=clip)
    assert resumed["photos"] + resumed["excluded_screen"] == n - committed
    assert not resumed["skipped"]
    assert index_pass(base, clip=clip)["new_or_changed"] == 0
    db = DB(base / "test.db")
    try:
        assert db.conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert not db.conn.execute("PRAGMA foreign_key_check").fetchone()
        seen = 0
        for path, screen, blob in db.conn.execute(
                "SELECT path,is_screen,vec FROM media LEFT JOIN vectors ON id=media_id"):
            if screen:
                assert clip and blob is None
            else:
                vec = np.frombuffer(blob, np.float32)
                assert vec.shape == (512,) and np.isclose(np.linalg.norm(vec), 1, atol=1e-4)
                if not clip:
                    assert np.argmax(vec) == int(Path(path).stem) % 256
            seen += 1
        assert seen == n
        report("verified", files=n, bytes=db.path.stat().st_size)
    finally:
        db.conn.close()


def benchmark(base, args):
    if not 0 < args.vectors <= args.count:
        raise ValueError("Use 0 < vectors <= count")
    path = base / "search.db"
    start = time.perf_counter()
    db = DB(path)
    rng = np.random.default_rng(42)
    with db.conn:
        for i in range(0, args.count, 4096):
            end = min(args.count, i + 4096)
            db.conn.executemany(
                "INSERT INTO media(id,path,kind,taken_at,screen_score) VALUES(?,?,?,?,0)",
                ((j + 1, f"album/{j // 1000}/IMG_{j}.jpg", "photo",
                  f"{2010 + j % 15}-01-01T12:00:00") for j in range(i, end)))
            size = min(args.vectors, end) - i
            if size > 0:
                block = rng.standard_normal((size, 512), dtype=np.float32)
                block /= np.linalg.norm(block, axis=1, keepdims=True)
                db.conn.executemany("INSERT INTO vectors(media_id,t,vec) VALUES(?,0,?)",
                                    ((i + j + 1, v.tobytes()) for j, v in enumerate(block)))
    db.conn.close()
    report("seeded", seconds=time.perf_counter() - start, bytes=path.stat().st_size)
    if not (config.DATA_DIR / "cities15000.txt").exists():
        raise RuntimeError("Offline GeoNames cache required")
    engine = MediaEngine(path)
    start = time.perf_counter()
    assert engine.stats()["total"] == args.count
    report("stats", seconds=time.perf_counter() - start)
    start = time.perf_counter()
    lib = engine.library()
    assert isinstance(lib.vecs, np.memmap)
    report("loaded", seconds=time.perf_counter() - start)
    if not args.clip:
        lib.text_vector = lambda prompts: lib.vecs[0]
    queries = ["海边日落", "蓝天白云", "草地上的小狗", "雪山", "夜晚的街道"]
    start = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        parsed, hits = engine.search(queries[0])
    assert len(hits) == 20
    report("warmup", seconds=time.perf_counter() - start)
    vec = lib.text_vector(search.semantic_prompts(parsed.semantic))
    ref = np.argsort(-(lib.vecs @ vec), kind="stable")[:20]
    assert [h.rec["id"] for h in hits] == lib.vec_ids[ref].tolist()
    assert engine.search("2014年的照片")[1][0].rec["taken_at"].year == 2014
    t = time.perf_counter()
    filtered = engine.search("2014年的海边日落")[1]
    assert filtered and all(hit.rec["taken_at"].year == 2014 for hit in filtered)
    report("verified_top20", filtered_seconds=time.perf_counter() - t)
    start = time.perf_counter()
    durations = []
    baseline = None
    samples = []
    while True:
        q = queries[len(durations) % len(queries)]
        t = time.perf_counter()
        assert len(engine.search(q)[1]) == 20
        durations.append(time.perf_counter() - t)
        if len(durations) % 60 == 1 and args.mode == "soak":
            gc.collect()
            rss = PROCESS.memory_info().rss
            if baseline is None:
                baseline = rss
            samples.append(rss / 2**20)
            report("sample", iteration=len(durations), growth_mib=(rss - baseline) / 2**20,
                   elapsed=time.perf_counter() - start, latency=durations[-1])
        if args.mode == "search":
            if len(durations) >= args.queries:
                break
        elif time.perf_counter() - start >= args.hours * 3600:
            break
        else:
            time.sleep(5)
    if samples:
        window = max(1, min(12, len(samples) // 3))
        delta = float(np.median(samples[-window:]) - np.median(samples[:window]))
        report("memory_trend", samples=len(samples), window=window, median_change_mib=delta,
               sustained_growth_warning=delta > 64,
               coverage_warning=len(durations) < args.hours * 360)
    report("summary", queries=len(durations), elapsed=time.perf_counter() - start,
           median=float(np.median(durations)), p95=float(np.percentile(durations, 95)),
           maximum=max(durations))
    engine.invalidate()
    del lib
    gc.collect()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["files", "interrupt", "search", "soak"])
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--vectors", type=int, default=100000)
    parser.add_argument("--hours", type=float, default=24)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--clip", action="store_true")
    args = parser.parse_args()
    if args.mode in ("search", "soak") and args.vectors < 20:
        parser.error("Search verification needs at least 20 vectors")
    if args.mode in ("files", "interrupt") and args.count <= 32:
        parser.error("Crash recovery requires more than one 32-image batch")
    if not __debug__:
        parser.error("Run without -O to keep validation enabled")
    if args.mode == "interrupt":
        if not Path("album").is_dir() or not Path(".bench").is_file():
            raise RuntimeError("Internal benchmark worker only")
        index_pass(Path.cwd(), min(2048, args.count // 2), args.clip)
        return
    report("start", pid=os.getpid(), **vars(args))
    with tempfile.TemporaryDirectory(prefix="mkbench-") as folder:
        base = Path(folder)
        (base / ".bench").touch()
        if args.mode == "files":
            files(base, args.count, args.clip)
        else:
            benchmark(base, args)
    report("finished")


if __name__ == "__main__":
    main()
