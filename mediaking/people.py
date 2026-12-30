"""People: face scan job, incremental grouping, and user corrections (name / merge / move / hide).

Principles
* The user's decisions always win: faces placed by hand (``manual=1``) are never regrouped.
* Prefer splitting one person into two groups over mixing two people in one: merging two
  groups is one click, untangling a mixed group is not.
* Two different faces in one photo are never the same person.
"""
from __future__ import annotations

import io
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from . import config, faces as F
from .db import DB
from .places import full_address

MATCH = 0.50           # face <-> face / person cosine (300 labelled pairs: no false match >= 0.363)
MERGE = 0.65           # centroid <-> centroid
MIN_GROUP = 3          # smaller unnamed groups are not shown as a person
NEIGHBOURS = 40
EXEMPLARS = 200        # vectors compared per known person
FIRST_GROUP = 300      # regroup after 300, 600, 1200 … files so people appear during a long scan
VIDEO_FACES = 10
UNDO_STEPS = 20       # corrections that can be taken back
MAX_NAME = 40

_PENDING = ("FROM media m LEFT JOIN face_scan s ON s.media_id=m.id AND s.version=? "
            "WHERE m.kind IN ('photo','video') AND COALESCE(m.is_screen,0)=0 AND s.media_id IS NULL")


class PeopleError(ValueError):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def pending_count(db: DB) -> int:
    return db.conn.execute("SELECT COUNT(*) " + _PENDING, (F.SCAN_VERSION,)).fetchone()[0]


# ------------------------------------------------------------------ grouping
def _top_mean(sims: np.ndarray, k: int = 3) -> np.ndarray:
    k = min(k, sims.shape[1])
    return np.partition(sims, sims.shape[1] - k, axis=1)[:, -k:].mean(axis=1)


def _whispers(vecs: np.ndarray, threshold: float, rounds: int = 25) -> np.ndarray:
    """Chinese-whispers labels on a capped nearest-neighbour graph (deterministic)."""
    n = len(vecs)
    links: list[tuple[np.ndarray, np.ndarray]] = []
    k = min(NEIGHBOURS, n - 1)
    for start in range(0, n, 1024):
        sims = vecs[start:start + 1024] @ vecs.T
        rows = np.arange(len(sims))
        sims[rows, rows + start] = -1.0
        near = np.argpartition(sims, n - k, axis=1)[:, -k:] if k else np.zeros((len(sims), 0), int)
        for r in rows:
            weight = sims[r, near[r]]
            keep = weight >= threshold
            links.append((near[r][keep], weight[keep]))
    labels = np.arange(n)
    rng = np.random.default_rng(0)
    for _ in range(rounds):
        changed = False
        for i in rng.permutation(n):
            idx, weight = links[i]
            if not len(idx):
                continue
            found, where = np.unique(labels[idx], return_inverse=True)
            best = found[np.argmax(np.bincount(where, weight))]
            if best != labels[i]:
                labels[i], changed = best, True
        if not changed:
            break
    return labels


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-8)


def group_faces(db: DB) -> dict:
    """Attach new faces to known people, then form new people from what is left."""
    rows = db.conn.execute(
        "SELECT id,media_id,t,vec,person_id,manual FROM faces ORDER BY id").fetchall()
    todo = [i for i, r in enumerate(rows) if r["person_id"] is None and not r["manual"]]
    if not todo:
        return {"matched": 0, "created": 0}
    vecs = np.frombuffer(b"".join(r["vec"] for r in rows), np.float32).reshape(len(rows), -1)
    spot = [(r["media_id"], r["t"]) for r in rows]      # one photo / one video moment

    members: dict[int, list[int]] = {}
    for i, r in enumerate(rows):
        if r["person_id"] is not None:
            members.setdefault(r["person_id"], []).append(i)
    present = {pid: {spot[i] for i in idx} for pid, idx in members.items()}
    placed: dict[int, int] = {}                         # face row -> person id
    blocked: set[int] = set()

    if members:
        people = list(members)
        samples = []
        for pid in people:
            idx = members[pid]
            if len(idx) > EXEMPLARS:
                idx = [idx[j] for j in np.linspace(0, len(idx) - 1, EXEMPLARS).astype(int)]
            samples.append(vecs[idx])
        bounds = np.cumsum([0] + [len(s) for s in samples])
        stacked = np.concatenate(samples)
        wanted: list[tuple[float, int, int]] = []
        for start in range(0, len(todo), 1024):
            part = todo[start:start + 1024]
            sims = vecs[part] @ stacked.T
            score = np.stack([_top_mean(sims[:, a:b]) for a, b in zip(bounds[:-1], bounds[1:])], axis=1)
            best = score.argmax(axis=1)
            for r, i in enumerate(part):
                if score[r, best[r]] >= MATCH:
                    wanted.append((float(score[r, best[r]]), i, people[best[r]]))
        for _, i, pid in sorted(wanted, reverse=True):
            if spot[i] in present[pid]:
                blocked.add(i)      # someone else in this photo already is that person
            else:
                present[pid].add(spot[i])
                placed[i] = pid

    created = 0
    rest = [i for i in todo if i not in placed and i not in blocked]
    groups: list[list[int]] = []
    if len(rest) >= MIN_GROUP:
        sub = vecs[rest]
        labels = _whispers(sub, MATCH)
        for label in np.unique(labels):
            local = np.flatnonzero(labels == label)
            if len(local) < 2:
                continue
            centre = _unit(sub[local].mean(axis=0))
            sims = sub[local] @ centre
            seen, group = set(), []
            for j in np.argsort(-sims, kind="stable"):
                i = rest[local[j]]
                if sims[j] >= MATCH and spot[i] not in seen:
                    seen.add(spot[i])
                    group.append(i)
            if group:
                groups.append(group)
        # Join groups whose averages clearly agree, unless they ever appear together.
        merged: list[list[int]] = []
        for group in sorted(groups, key=len, reverse=True):
            centre = _unit(vecs[group].mean(axis=0))
            for other in merged:
                if (float(centre @ _unit(vecs[other].mean(axis=0))) >= MERGE
                        and not {spot[i] for i in group} & {spot[i] for i in other}):
                    other.extend(group)
                    break
            else:
                merged.append(group)
        groups = []
        for group in merged:
            centre = _unit(vecs[group].mean(axis=0))
            for pid, idx in members.items():
                if (float(centre @ _unit(vecs[idx].mean(axis=0))) >= MERGE
                        and not {spot[i] for i in group} & present[pid]):
                    placed.update((i, pid) for i in group)
                    present[pid].update(spot[i] for i in group)
                    break
            else:
                if len({spot[i][0] for i in group}) >= MIN_GROUP:
                    groups.append(group)

    now = datetime.now().isoformat(timespec="seconds")
    with db.conn:
        for group in groups:
            pid = db.conn.execute("INSERT INTO persons(created_at) VALUES(?)", (now,)).lastrowid
            placed.update((i, pid) for i in group)
            created += 1
        db.conn.executemany("UPDATE faces SET person_id=? WHERE id=?",
                            [(pid, rows[i]["id"]) for i, pid in placed.items()])
    return {"matched": len(placed), "created": created}


# ------------------------------------------------------------------ store
class PeopleStore:
    """All people reads / writes for one index. Safe to call from server threads."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._lock = threading.RLock()     # grouping vs. user edits
        self._engine: F.FaceEngine | None = None

    @contextmanager
    def _db(self):
        db = DB(self.db_path)
        try:
            yield db
        finally:
            db.conn.close()

    # -------------------------------------------------------------- scan
    def is_enabled(self) -> bool:
        with self._db() as db:
            return db.get_kv("faces_enabled") == "1"

    def enable(self) -> None:
        with self._db() as db:
            db.set_kv("faces_enabled", "1")

    def wants_scan(self) -> bool:
        with self._db() as db:
            return db.get_kv("faces_enabled") == "1" and pending_count(db) > 0

    def _load_engine(self, progress, checkpoint) -> F.FaceEngine:
        if self._engine is None:
            if not F.runtime_available():
                raise RuntimeError("人脸识别需要 onnxruntime，请重新安装依赖（pip install -e .）。")
            if not F.models_ready():
                try:
                    F.download_models(progress=progress, checkpoint=checkpoint)
                except OSError as exc:
                    raise RuntimeError(
                        f"人脸模型下载失败（约 39 MB，只需一次）：{exc}。请检查网络后重试，"
                        f"或手动把模型文件放到 {config.FACE_DIR}") from exc
            self._engine = F.FaceEngine()
        return self._engine

    def _find(self, engine: F.FaceEngine, row) -> list[tuple[F.Face, tuple[int, int], bytes | None]]:
        path = Path(row["path"])
        if row["kind"] == "photo":
            from .metadata import load_image

            im = load_image(path, F.LOAD_SIDE)
            return [(f, im.size, None) for f in engine.analyse(im)]
        from .indexer import extract_frames

        found = []
        for t, im in extract_frames(path, row["duration"], width=F.VIDEO_WIDTH, max_frames=F.VIDEO_FRAMES):
            for f in engine.analyse(im):
                f.t = float(t)
                found.append((f, im))
        found.sort(key=lambda x: -x[0].score * min(x[0].box[2] * x[0].box[3], 160 * 160))
        kept: list = []             # the clearest view of each person in the clip
        for f, im in found:
            if len(kept) < VIDEO_FACES and all(float(f.vec @ k.vec) < MATCH for k, _ in kept):
                kept.append((f, im))
        # A seek to ``t`` does not land on exactly the sampled frame, so keep the crop now.
        return [(f, im.size, _crop(im, _relative(f.box, im.size))) for f, im in kept]

    def scan(self, progress: Callable[[dict], None] | None = None,
             checkpoint: Callable[[], None] = lambda: None) -> dict:
        """Find faces in every photo / video not scanned yet. Resumable; commits per item."""
        def emit(event):
            if progress is not None:
                progress(event)

        checkpoint()
        stats = {"processed": 0, "faces": 0, "failed": 0, "missing": 0}
        with self._db() as db:
            total = pending_count(db)
            if total:
                engine = self._load_engine(progress, checkpoint)
                emit({"stage": "faces", "done": 0, "total": total, "faces": 0})
            last, done, next_group = -1, 0, FIRST_GROUP
            try:
                while total:
                    rows = db.conn.execute(
                        "SELECT m.id,m.path,m.kind,m.duration " + _PENDING + " AND m.id>? ORDER BY m.id LIMIT 100",
                        (F.SCAN_VERSION, last)).fetchall()
                    if not rows:
                        break
                    for row in rows:
                        checkpoint()
                        last = row["id"]
                        self._scan_one(db, engine, row, stats)
                        done += 1
                        if done >= next_group:
                            next_group *= 2
                            with self._lock:
                                group_faces(db)
                        emit({"stage": "faces", "done": done, "total": max(total, done),
                              "faces": stats["faces"]})
            finally:
                # Paused or cancelled scans still show the people found so far.
                with self._lock:
                    group_faces(db)
            stats["people"] = db.conn.execute(
                "SELECT COUNT(*) FROM persons p WHERE hidden=0 "
                "AND EXISTS(SELECT 1 FROM faces WHERE person_id=p.id)").fetchone()[0]
        return stats

    def _scan_one(self, db: DB, engine, row, stats) -> None:
        try:
            found = self._find(engine, row)
        except FileNotFoundError:
            stats["missing"] += 1       # perhaps an unplugged drive: try again next time
            return
        except Exception as exc:
            if not Path(row["path"]).exists():
                stats["missing"] += 1
                return
            print(f"  ! faces {row['path']}: {exc}", flush=True)
            stats["failed"] += 1
            found = []
        now = datetime.now().isoformat(timespec="seconds")
        try:
            with db.conn:
                db.conn.execute("DELETE FROM faces WHERE media_id=?", (row["id"],))
                for f, size, thumb in found:
                    x, y, w, h = _relative(f.box, size)
                    db.conn.execute(
                        "INSERT INTO faces(media_id,t,x,y,w,h,score,vec,thumb) VALUES(?,?,?,?,?,?,?,?,?)",
                        (row["id"], f.t, x, y, w, h, f.score, f.vec.astype(np.float32).tobytes(), thumb))
                db.conn.execute("INSERT OR REPLACE INTO face_scan(media_id,version,face_count,scanned_at) "
                                "VALUES(?,?,?,?)", (row["id"], F.SCAN_VERSION, len(found), now))
        except sqlite3.IntegrityError:
            return                      # removed from the library meanwhile
        stats["processed"] += 1
        stats["faces"] += len(found)

    # -------------------------------------------------------------- read
    def overview(self) -> dict:
        with self._db() as db:
            c = db.conn
            people: dict[int, dict] = {
                r["id"]: {"id": r["id"], "name": r["name"], "hidden": bool(r["hidden"]),
                          "cover": None, "_media": set(), "_best": -1.0}
                for r in c.execute("SELECT id,name,hidden FROM persons")}
            for r in c.execute(
                    "SELECT f.id,f.person_id,f.media_id,f.score,f.w*f.h AS area FROM faces f "
                    "JOIN media m ON m.id=f.media_id "
                    "WHERE f.person_id IS NOT NULL AND COALESCE(m.is_screen,0)=0"):
                p = people[r["person_id"]]
                p["_media"].add(r["media_id"])
                quality = r["score"] * min(r["area"], 0.04)
                if quality > p["_best"]:
                    p["_best"], p["cover"] = quality, r["id"]
            out = []
            for p in people.values():
                p["count"] = len(p.pop("_media"))
                del p["_best"]
                if p["count"] or p["name"]:
                    out.append(p)
            out.sort(key=lambda p: (p["hidden"], p["name"] is None, -p["count"], p["id"]))
            step = self._last_step(db)
            return {
                "undo": {"id": step["id"], "label": step["label"]} if step else None,
                "enabled": db.get_kv("faces_enabled") == "1",
                "available": F.runtime_available(),
                "models_ready": F.models_ready(),
                "pending": pending_count(db),
                "faces": c.execute("SELECT COUNT(*) FROM faces").fetchone()[0],
                "removed": c.execute("SELECT COUNT(*) FROM faces WHERE person_id IS NULL AND manual=1").fetchone()[0],
                "people": out,
            }

    def media_of(self, person_id: int, offset: int = 0, limit: int = 60) -> dict:
        with self._db() as db:
            person = self._person(db, person_id)
            rows = db.conn.execute(
                "SELECT m.*, f.id AS face_id, f.t AS face_t FROM faces f JOIN media m ON m.id=f.media_id "
                "WHERE f.person_id=? AND COALESCE(m.is_screen,0)=0 "
                "GROUP BY m.id ORDER BY m.taken_at DESC, m.id DESC LIMIT ? OFFSET ?",
                (person_id, limit + 1, offset)).fetchall()
            total = db.conn.execute(
                "SELECT COUNT(DISTINCT f.media_id) FROM faces f JOIN media m ON m.id=f.media_id "
                "WHERE f.person_id=? AND COALESCE(m.is_screen,0)=0", (person_id,)).fetchone()[0]
            hits = [self._hit(r) for r in rows[:limit]]
            more = len(rows) > limit
            return {"person": {"id": person["id"], "name": person["name"], "hidden": bool(person["hidden"])},
                    "total": total, "hits": hits, "has_more": more,
                    "next_offset": offset + limit if more else None}

    def removed(self, offset: int = 0, limit: int = 60) -> dict:
        """Single faces the user took out of a group: the recycle bin."""
        with self._db() as db:
            rows = db.conn.execute(
                "SELECT m.*, f.id AS face_id, f.t AS face_t, f.removed_from, p.name AS person_name "
                "FROM faces f JOIN media m ON m.id=f.media_id LEFT JOIN persons p ON p.id=f.removed_from "
                "WHERE f.person_id IS NULL AND f.manual=1 ORDER BY m.taken_at DESC, f.id DESC LIMIT ? OFFSET ?",
                (limit + 1, offset)).fetchall()
            hits = [{**self._hit(r), "from": None if r["removed_from"] is None else r["person_name"] or "未命名"}
                    for r in rows[:limit]]
            return {"hits": hits, "next_offset": offset + limit if len(rows) > limit else None}

    @staticmethod
    def _hit(r) -> dict:
        keys = ("id", "kind", "taken_at", "city", "district", "country", "width", "height", "duration", "face_id")
        return {**{k: r[k] for k in keys}, "address": full_address(r), "place_near": r["place_source"] == "near",
                "name": Path(r["path"]).name, "best_t": r["face_t"] if r["kind"] == "video" else None}

    def in_media(self, media_id: int) -> list[dict]:
        with self._db() as db:
            return [{"id": r["id"], "box": [r["x"], r["y"], r["w"], r["h"]], "t": r["t"],
                     "person_id": r["person_id"], "name": r["name"]}
                    for r in db.conn.execute(
                        "SELECT f.*, p.name FROM faces f LEFT JOIN persons p ON p.id=f.person_id "
                        "WHERE f.media_id=? ORDER BY f.t, f.x", (media_id,))]

    def face_thumb(self, face_id: int) -> bytes:
        with self._db() as db:
            r = db.conn.execute(
                "SELECT f.x,f.y,f.w,f.h,f.thumb,m.path FROM faces f JOIN media m ON m.id=f.media_id "
                "WHERE f.id=?", (face_id,)).fetchone()
            if r is None:
                raise PeopleError("not_found", "人脸不存在", 404)
            if r["thumb"]:
                return r["thumb"]
            from .metadata import load_image

            try:
                data = _crop(load_image(Path(r["path"]), F.LOAD_SIDE), (r["x"], r["y"], r["w"], r["h"]))
            except Exception:
                raise PeopleError("not_found", "原始文件暂时无法读取", 404) from None
            try:                        # best-effort cache; never wait for a running index
                db.conn.execute("PRAGMA busy_timeout=50")
                with db.conn:
                    db.conn.execute("UPDATE faces SET thumb=? WHERE id=?", (data, face_id))
            except sqlite3.OperationalError:
                pass
            return data

    def named_in(self, text: str) -> dict[str, dict[int, float]]:
        """``{name: {media_id: second}}`` for every named person mentioned in a query."""
        folded = text.casefold()
        with self._db() as db:
            out = {}
            for p in db.conn.execute("SELECT id,name FROM persons WHERE name IS NOT NULL").fetchall():
                if p["name"].casefold() in folded:
                    out[p["name"]] = {r[0]: r[1] for r in db.conn.execute(
                        "SELECT media_id,MIN(t) FROM faces WHERE person_id=? GROUP BY media_id", (p["id"],))}
            return out

    # -------------------------------------------------------------- write
    @staticmethod
    def _person(db: DB, person_id) -> sqlite3.Row:
        if isinstance(person_id, bool) or not isinstance(person_id, int):
            raise PeopleError("invalid_person", "无效的人物编号")
        row = db.conn.execute("SELECT * FROM persons WHERE id=?", (person_id,)).fetchone()
        if row is None:
            raise PeopleError("person_not_found", "人物不存在，可能已被合并", 404)
        return row

    @staticmethod
    def _clean_name(name) -> str | None:
        if name is not None and not isinstance(name, str):
            raise PeopleError("invalid_name", "姓名必须是文本")
        name = " ".join((name or "").split())
        if len(name) > MAX_NAME:
            raise PeopleError("invalid_name", f"姓名不能超过 {MAX_NAME} 个字")
        return name or None

    @staticmethod
    def _by_name(db: DB, name: str) -> sqlite3.Row | None:
        folded = name.casefold()
        return next((r for r in db.conn.execute("SELECT id,name FROM persons WHERE name IS NOT NULL")
                     if r["name"].casefold() == folded), None)

    @staticmethod
    def _drop_empty(db: DB) -> None:
        db.conn.execute("DELETE FROM persons WHERE name IS NULL "
                        "AND NOT EXISTS(SELECT 1 FROM faces WHERE person_id=persons.id)")

    @staticmethod
    def _rows(db: DB, sql: str, ids) -> list[sqlite3.Row]:
        ids = list(ids)
        return db.conn.execute(sql.format(",".join("?" * len(ids))), ids).fetchall()

    def _snapshot(self, db: DB, person_ids, faces=()) -> dict:
        """What ``_remember`` needs, taken before anything changes."""
        return {"persons": [list(r) for r in self._rows(
                    db, "SELECT id,name,hidden,created_at FROM persons WHERE id IN ({})", person_ids)],
                "faces": [[r["id"], r["media_id"], r["person_id"], r["manual"]] for r in faces],
                # Faces in the recycle bin remember their group, which may be merged or dropped as well.
                "removed": [list(r) for r in self._rows(
                    db, "SELECT id,removed_from FROM faces WHERE removed_from IN ({})", person_ids)],
                "to": None, "new": None}

    @staticmethod
    def _remember(db: DB, label: str, before: dict, *, to=None, new=None) -> dict:
        """Store the step so it can be undone: ``faces`` went to person ``to``, ``new`` was created.

        ``to`` is one person for all, or ``{face id: person id}``."""
        if isinstance(to, dict):
            before["faces"], to = [[*f, to[f[0]]] for f in before["faces"]], None
        before.update(to=to, new=new)
        step = db.conn.execute("INSERT INTO people_undo(label,data,created_at) VALUES(?,?,?)", (
            label, json.dumps(before, ensure_ascii=False), datetime.now().isoformat(timespec="seconds"))).lastrowid
        db.conn.execute("DELETE FROM people_undo WHERE id<=?", (step - UNDO_STEPS,))
        return {"id": step, "label": label}

    @staticmethod
    def _last_step(db: DB) -> sqlite3.Row | None:
        return db.conn.execute("SELECT * FROM people_undo ORDER BY id DESC LIMIT 1").fetchone()

    def undo(self, step_id) -> dict:
        """Take back the newest step. Steps only come off in order, so names and groups always fit."""
        with self._lock, self._db() as db, db.conn:
            step = self._last_step(db)
            if step is None or step["id"] != step_id:
                raise PeopleError("undo_gone", "这一步已经撤销过，或者后面又做了别的更正", 409)
            db.conn.execute("DELETE FROM people_undo WHERE id=?", (step["id"],))
            data = json.loads(step["data"])
            moved: dict[int, int] = {}
            known = {r["id"]: r["created_at"] for r in self._rows(
                db, "SELECT id,created_at FROM persons WHERE id IN ({})", [p[0] for p in data["persons"]])}
            for pid, name, hidden, created in data["persons"]:
                if pid in known and known[pid] == created:
                    db.conn.execute("UPDATE persons SET name=?, hidden=? WHERE id=?", (name, hidden, pid))
                    continue
                # Deleted since. SQLite may have given its number to somebody else.
                back = db.conn.execute("INSERT INTO persons(id,name,hidden,created_at) VALUES(?,?,?,?)",
                                       (None if pid in known else pid, name, hidden, created)).lastrowid
                if back != pid:
                    moved[pid] = back
            # A photo indexed again since has new faces, and a face corrected otherwise stays put.
            db.conn.executemany(
                "UPDATE faces SET person_id=?, manual=? WHERE id=? AND media_id=? AND person_id IS ?",
                [(moved.get(f[2], f[2]), f[3], f[0], f[1], f[4] if len(f) > 4 else data["to"]) for f in data["faces"]])
            db.conn.executemany("UPDATE faces SET removed_from=? WHERE id=? AND person_id IS NULL AND manual=1",
                                [(moved.get(pid, pid), fid) for fid, pid in data.get("removed", [])])
            if data["new"] is not None:
                db.conn.execute("DELETE FROM persons WHERE id=? "
                                "AND NOT EXISTS(SELECT 1 FROM faces WHERE person_id=persons.id)", (data["new"],))
            self._drop_empty(db)
            if moved:
                self._renumber(db, moved)
            return {"label": step["label"]}

    @staticmethod
    def _renumber(db: DB, moved: dict[int, int]) -> None:
        for row in db.conn.execute("SELECT id,data FROM people_undo").fetchall():
            data = json.loads(row["data"])
            for person in data["persons"]:
                person[0] = moved.get(person[0], person[0])
            for face in data["faces"]:
                for i in {2, len(face) - 1} - {3}:
                    face[i] = moved.get(face[i], face[i])
            for face in data.get("removed", []):
                face[1] = moved.get(face[1], face[1])
            data["to"], data["new"] = moved.get(data["to"], data["to"]), moved.get(data["new"], data["new"])
            db.conn.execute("UPDATE people_undo SET data=? WHERE id=?",
                            (json.dumps(data, ensure_ascii=False), row["id"]))

    def update(self, person_id, *, hidden=None, **fields) -> dict:
        with self._lock, self._db() as db, db.conn:
            person = self._person(db, person_id)
            before = self._snapshot(db, [person["id"]])
            label = None
            if "name" in fields:
                name = self._clean_name(fields["name"])
                other = self._by_name(db, name) if name else None
                if other is not None and other["id"] != person["id"]:
                    raise PeopleError("name_exists", f"已经有一位「{other['name']}」", 409)
                db.conn.execute("UPDATE persons SET name=? WHERE id=?", (name, person_id))
                if name != person["name"]:
                    label = f"命名为「{name}」" if name else f"清除姓名「{person['name']}」"
            if hidden is not None:
                db.conn.execute("UPDATE persons SET hidden=? WHERE id=?", (int(bool(hidden)), person_id))
                if bool(hidden) != bool(person["hidden"]):
                    label = label or ("移到回收站" if hidden else "从回收站恢复")
            row = self._person(db, person_id)
            return {"id": row["id"], "name": row["name"], "hidden": bool(row["hidden"]),
                    "undo": self._remember(db, label, before) if label else None}

    def _persons(self, db: DB, ids) -> list[sqlite3.Row]:
        if not isinstance(ids, list) or not ids or len(ids) > 500:
            raise PeopleError("invalid_person", "请选择人物")
        return [self._person(db, i) for i in dict.fromkeys(ids)]

    def hide(self, ids, hidden: bool = True) -> dict:
        """Hide (or show again) several people in one step."""
        with self._lock, self._db() as db, db.conn:
            people = self._persons(db, ids)
            before = self._snapshot(db, [p["id"] for p in people])
            db.conn.executemany("UPDATE persons SET hidden=? WHERE id=?",
                                [(int(bool(hidden)), p["id"]) for p in people])
            label = f"{'移到回收站' if hidden else '从回收站恢复'}：{len(people)} 组"
            return {"count": len(people), "undo": self._remember(db, label, before)}

    def merge(self, source, target) -> dict:
        """Move everybody in ``source`` (an id or a list) to ``target`` (a person id or an existing name)."""
        with self._lock, self._db() as db, db.conn:
            sources = self._persons(db, source if isinstance(source, list) else [source])
            if isinstance(target, str):
                found = self._by_name(db, self._clean_name(target) or "")
                target = found["id"] if found else None
            dest = self._person(db, target)
            ids = [p["id"] for p in sources]
            if dest["id"] in ids:
                raise PeopleError("same_person", "不能与自己合并")
            faces = self._rows(db, "SELECT id,media_id,person_id,manual FROM faces WHERE person_id IN ({})", ids)
            before = self._snapshot(db, [*ids, dest["id"]], faces)
            # Two faces in one picture are two people, so tell the user when that would be joined.
            marks = ",".join("?" * (len(ids) + 1))
            together = db.conn.execute(
                f"SELECT COUNT(*) FROM (SELECT 1 FROM faces WHERE person_id IN ({marks}) "
                "GROUP BY media_id,t HAVING COUNT(DISTINCT person_id)>1)", [*ids, dest["id"]]).fetchone()[0]
            name = dest["name"] or next((p["name"] for p in sources if p["name"]), None)
            db.conn.executemany("UPDATE faces SET person_id=? WHERE person_id=?", [(dest["id"], i) for i in ids])
            db.conn.executemany("UPDATE faces SET removed_from=? WHERE removed_from=?", [(dest["id"], i) for i in ids])
            db.conn.executemany("DELETE FROM persons WHERE id=?", [(i,) for i in ids])
            db.conn.execute("UPDATE persons SET name=?, hidden=0 WHERE id=?", (name, dest["id"]))
            label = f"把 {len(ids)} 组合并到「{name or '未命名'}」"
            return {"id": dest["id"], "name": name, "together": together,
                    "undo": self._remember(db, label, before, to=dest["id"])}

    def assign(self, face_ids, *, name=None, ignore: bool = False) -> dict:
        """Correct faces: give them to ``name`` (created if new), a new unnamed person, or nobody."""
        if (not isinstance(face_ids, list) or not face_ids or len(face_ids) > 500
                or any(isinstance(i, bool) or not isinstance(i, int) for i in face_ids)):
            raise PeopleError("invalid_faces", "请选择要更正的人脸")
        name = self._clean_name(name)
        with self._lock, self._db() as db, db.conn:
            face_ids = list(dict.fromkeys(face_ids))
            faces = self._rows(db, "SELECT id,media_id,person_id,manual FROM faces WHERE id IN ({})", face_ids)
            if len(faces) != len(face_ids):
                raise PeopleError("face_not_found", "人脸不存在，照片可能刚被重新索引", 404)
            before = self._snapshot(db, {f["person_id"] for f in faces if f["person_id"] is not None}, faces)
            pid = created = None
            if not ignore:
                found = self._by_name(db, name) if name else None
                if found:
                    pid = found["id"]
                else:
                    pid = created = db.conn.execute(
                        "INSERT INTO persons(name,created_at) VALUES(?,?)",
                        (name, datetime.now().isoformat(timespec="seconds"))).lastrowid
            if ignore:
                db.conn.executemany("UPDATE faces SET removed_from=person_id WHERE id=? AND person_id IS NOT NULL",
                                    [(i,) for i in face_ids])
            db.conn.executemany("UPDATE faces SET person_id=?, manual=1 WHERE id=?", [(pid, i) for i in face_ids])
            self._drop_empty(db)
            label = (f"把 {len(face_ids)} 张人脸移到" + ("回收站" if ignore else f"「{name or '未命名'}」"))
            return {"person_id": pid, "name": name, "faces": len(face_ids),
                    "undo": self._remember(db, label, before, to=pid, new=created)}

    def put_back(self, face_ids) -> dict:
        """Take faces out of the recycle bin, each into the group it came from.

        Faces whose group no longer exists stay where they are; the user can give them a name."""
        with self._lock, self._db() as db, db.conn:
            if not isinstance(face_ids, list) or not face_ids or len(face_ids) > 500:
                raise PeopleError("invalid_faces", "请选择要恢复的人脸")
            faces = self._rows(db, "SELECT id,media_id,person_id,manual,removed_from FROM faces "
                                   "WHERE id IN ({}) AND person_id IS NULL AND manual=1", dict.fromkeys(face_ids))
            back = {f["id"]: f["removed_from"] for f in faces if f["removed_from"] is not None}
            if not back:
                raise PeopleError("group_gone", "原来的那组已经不在了，请用「其实是…」给出姓名", 409)
            before = self._snapshot(db, set(back.values()), [f for f in faces if f["id"] in back])
            db.conn.executemany("UPDATE faces SET person_id=removed_from WHERE id=?", [(i,) for i in back])
            return {"restored": list(back), "left": len(set(face_ids)) - len(back),
                    "undo": self._remember(db, f"从回收站恢复 {len(back)} 张人脸", before, to=back)}

    def clear(self) -> None:
        """Delete every face vector, crop and person, and switch recognition off."""
        with self._lock, self._db() as db:
            db.conn.execute("PRAGMA secure_delete=ON")
            with db.conn:
                for table in ("faces", "face_scan", "persons", "people_undo"):
                    db.conn.execute(f"DELETE FROM {table}")
                db.conn.execute("INSERT OR REPLACE INTO kv(key,value) VALUES('faces_enabled','0')")


# ------------------------------------------------------------------ crops
def _relative(box, size) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return x / size[0], y / size[1], w / size[0], h / size[1]


def _crop(im: Image.Image, rel, side: int = 160) -> bytes:
    x, y, w, h = rel[0] * im.width, rel[1] * im.height, rel[2] * im.width, rel[3] * im.height
    half = max(w, h) * 0.75
    cx, cy = x + w / 2, y + h / 2
    piece = im.crop(tuple(int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half)))
    buf = io.BytesIO()
    piece.convert("RGB").resize((side, side), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=82)
    return buf.getvalue()
