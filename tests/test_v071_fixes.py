"""Reports from v0.7 users: console windows, RAW originals downloading, missing OCR."""
from __future__ import annotations

import ast
import io
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import mediaking
from mediaking import indexer, ocr
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService, ServiceError


def _add(db, path, **extra):
    return db.upsert_media(dict(path=str(path), kind="photo", mtime=1.0, size=1, taken_at="2024-01-01T10:00:00", **extra), [])


def test_every_ffmpeg_call_hides_its_console_window():
    for name in ("indexer", "metadata", "report", "recap"):
        tree = ast.parse((Path(mediaking.__file__).parent / f"{name}.py").read_text(encoding="utf-8"))
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and isinstance(n.func.value, ast.Name) and n.func.value.id == "subprocess"]
        assert calls
        for call in calls:
            assert any(k.arg is None and getattr(k.value, "id", "") == "HIDDEN" for k in call.keywords), (name, call.lineno)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console behaviour")
def test_no_console_window_appears_while_a_video_is_read(tmp_path):
    import ctypes

    from mediaking.metadata import find_ffmpeg

    clip = tmp_path / "clip.mp4"
    subprocess.run([find_ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "testsrc=d=6:s=640x360:r=10",
                    "-pix_fmt", "yuv420p", str(clip)], check=True)
    user32 = ctypes.windll.user32

    def consoles() -> set[int]:
        found = set()

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def visit(hwnd, _):
            name = ctypes.create_unicode_buffer(80)
            user32.GetClassNameW(ctypes.c_void_p(hwnd), name, 80)
            if user32.IsWindowVisible(ctypes.c_void_p(hwnd)) and name.value in (
                    "ConsoleWindowClass", "CASCADIA_HOSTING_WINDOW_CLASS"):
                found.add(hwnd)
            return True

        user32.EnumWindows(visit, None)
        return found

    def seen(code: str) -> set[int]:
        before, new = consoles(), set()
        proc = subprocess.Popen([str(Path(sys.executable).with_name("pythonw.exe")), "-c", code, str(clip)])
        while proc.poll() is None:
            new |= consoles() - before
            time.sleep(0.005)
        assert proc.returncode == 0
        return new

    code = ("import sys\nfrom pathlib import Path\nfrom mediaking import indexer, metadata\n{}"
            "p = Path(sys.argv[1])\nfor _ in range(4):\n"
            "    assert len(indexer.extract_frames(p, metadata.read_video_meta(p).duration)) > 0\n")
    visible = "indexer.HIDDEN.clear()\n"                      # what v0.7 did: proves the check can see them
    assert seen(code.format(visible)), "the check itself does not detect console windows"
    assert not seen(code.format(""))


def test_raw_original_is_shown_instead_of_downloaded(tmp_path, monkeypatch):
    raw = tmp_path / "照片.CR3"
    raw.write_bytes(b"raw bytes")
    Image.new("RGB", (900, 600), "red").save(tmp_path / "scan.tif")
    Image.new("RGB", (90, 60), "red").save(tmp_path / "a.jpg")
    db = DB(tmp_path / "index.db")
    ids = {p: _add(db, tmp_path / p) for p in ("照片.CR3", "scan.tif", "a.jpg")}
    db.commit()
    db.conn.close()
    import mediaking.raw_image as raw_image

    monkeypatch.setattr(raw_image, "load_raw_image", lambda path, max_side: Image.new("RGB", (6000, 4000)))
    srv = create_server(db_path=tmp_path / "index.db", port=0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(kind, name):
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_address[1]}/api/{kind}/{ids[name]}", timeout=20) as r:
            return r.headers, r.read()

    try:
        for name, size in (("照片.CR3", (6000, 4000)), ("scan.tif", (900, 600))):
            headers, body = get("view", name)
            assert headers["Content-Type"] == "image/jpeg" and headers["Content-Disposition"].startswith("inline")
            assert Image.open(io.BytesIO(body)).size == size
        assert get("view", "a.jpg")[1] == (tmp_path / "a.jpg").read_bytes()
        assert get("media", "照片.CR3")[1] == b"raw bytes"
    finally:
        srv.shutdown()
        srv.server_close()


def test_missing_ocr_is_not_started_and_not_reported_as_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "is_available", lambda: False)
    monkeypatch.setattr(indexer, "Gazetteer", lambda *_: None)
    (tmp_path / "empty").mkdir()
    db = DB(tmp_path / "index.db")
    _add(db, tmp_path / "s.png", is_screen=1, screen_score=1)
    db.commit()
    db.conn.close()
    service = MediaService(tmp_path / "index.db")
    service.start_index(str(tmp_path / "empty"))
    deadline = time.time() + 10
    while service.outstanding_jobs():
        assert time.time() < deadline
        time.sleep(0.02)
    assert (service.current_job()["kind"], service.current_job()["state"]) == ("index", "done")
    with pytest.raises(ServiceError):
        service.start_ocr()
    service.close()


def test_photo_without_text_returns_to_normal_search(tmp_path, monkeypatch):
    for name in ("wall.jpg", "invoice.jpg"):
        Image.new("RGB", (64, 64), "white").save(tmp_path / name)
    db = DB(tmp_path / "index.db")
    ids = {n: _add(db, tmp_path / n, is_screen=1, screen_score=.03) for n in ("wall.jpg", "invoice.jpg", "gone.jpg")}
    db.commit()
    db.conn.close()

    class Emb:
        def images(self, ims):
            return np.tile(np.array([[1.0, 0.0]], np.float32), (len(ims), 1))

    monkeypatch.setattr(indexer, "get_embedder", lambda name: Emb())
    monkeypatch.setattr(ocr, "is_available", lambda: True)
    monkeypatch.setattr(ocr, "get_engine", lambda: object())
    monkeypatch.setattr(ocr, "recognize", lambda p: dict(
        text="发票号码 12345" if "invoice" in p else "", line_count=1, mean_score=.9))
    service = MediaService(tmp_path / "index.db")
    job = service.start_ocr()
    deadline = time.time() + 10
    while service.outstanding_jobs():
        assert time.time() < deadline
        time.sleep(0.02)
    assert service.job_status(job["id"])["stats"]["restored"] == 1
    db = DB(tmp_path / "index.db")
    screen = dict(db.conn.execute("SELECT id, is_screen FROM media").fetchall())
    assert screen == {ids["wall.jpg"]: 0, ids["invoice.jpg"]: 1, ids["gone.jpg"]: 1}
    assert [r[0] for r in db.conn.execute("SELECT media_id FROM vectors")] == [ids["wall.jpg"]]
    assert len(ocr.search_ocr(db, "发票号码12345")) == 1        # OCR put a space in between
    db.conn.close()
    service.close()


def test_real_ocr_reads_text(tmp_path):
    pytest.importorskip("rapidocr")
    from PIL import ImageDraw, ImageFont

    im = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(im).text((40, 100), "INVOICE 20261223", font=ImageFont.load_default(64), fill="black")
    im.save(tmp_path / "发票.png")
    assert "20261223" in ocr.recognize(tmp_path / "发票.png")["text"]
