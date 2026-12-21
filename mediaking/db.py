"""SQLite storage for media metadata and embedding vectors. One local file, no server."""
from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS media(
    id INTEGER PRIMARY KEY,
    path TEXT UNIQUE NOT NULL,
    kind TEXT NOT NULL,              -- photo | video
    mtime REAL, size INTEGER,
    taken_at TEXT, time_source TEXT,
    lat REAL, lon REAL,
    city TEXT, city_en TEXT, country TEXT,
    width INTEGER, height INTEGER, duration REAL, camera TEXT,
    title TEXT, artist TEXT, album TEXT,
    indexed_at TEXT,
    is_screen INTEGER NOT NULL DEFAULT 0,   -- screen/document photo excluded from search
    screen_score REAL                         -- CLIP zero-shot score used for the decision
);
CREATE INDEX IF NOT EXISTS idx_media_taken ON media(taken_at);
CREATE TABLE IF NOT EXISTS vectors(
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    t REAL NOT NULL DEFAULT 0,       -- seconds into video (0 for photos)
    vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_vec_media ON vectors(media_id);
CREATE TABLE IF NOT EXISTS kv(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS ocr_text(
    media_id INTEGER PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
    text TEXT NOT NULL DEFAULT '',
    line_count INTEGER NOT NULL DEFAULT 0,
    mean_score REAL,
    ocr_at TEXT
);
"""


class DB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path))
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self):
        """Add columns that were introduced after the first release (idempotent)."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(media)")}
        if "is_screen" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN is_screen INTEGER NOT NULL DEFAULT 0")
        if "screen_score" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN screen_score REAL")
        for col in ("title", "artist", "album"):
            if col not in cols:
                self.conn.execute(f"ALTER TABLE media ADD COLUMN {col} TEXT")
        self.conn.commit()

    # ---------------------------------------------------------------- kv
    def get_kv(self, key: str) -> str | None:
        r = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def set_kv(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO kv(key,value) VALUES(?,?)", (key, value))
        self.conn.commit()

    # ---------------------------------------------------------------- media
    def existing(self) -> dict[str, tuple[int, float, int, float | None]]:
        return {r["path"]: (r["id"], r["mtime"], r["size"], r["screen_score"])
                for r in self.conn.execute("SELECT id,path,mtime,size,screen_score FROM media")}

    def upsert_media(self, rec: dict, vectors: list[tuple[float, np.ndarray]]) -> int:
        cur = self.conn.cursor()
        cur.execute("DELETE FROM media WHERE path=?", (rec["path"],))
        cols = list(rec.keys()) + ["indexed_at"]
        vals = list(rec.values()) + [datetime.now().isoformat(timespec="seconds")]
        cur.execute(f"INSERT INTO media({','.join(cols)}) VALUES({','.join('?' * len(cols))})", vals)
        mid = cur.lastrowid
        cur.executemany(
            "INSERT INTO vectors(media_id,t,vec) VALUES(?,?,?)",
            [(mid, float(t), np.asarray(v, dtype=np.float32).tobytes()) for t, v in vectors],
        )
        return mid

    def delete_paths(self, paths: list[str]):
        self.conn.executemany("DELETE FROM media WHERE path=?", [(p,) for p in paths])

    def commit(self):
        self.conn.commit()

    def all_media(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM media ORDER BY taken_at").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["taken_at"] = datetime.fromisoformat(d["taken_at"]) if d["taken_at"] else None
            out.append(d)
        return out

    def load_vectors(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (media_ids, times, matrix[N, D]) for every stored vector."""
        rows = self.conn.execute("SELECT media_id,t,vec FROM vectors").fetchall()
        if not rows:
            return np.zeros(0, int), np.zeros(0), np.zeros((0, 0), np.float32)
        ids = np.array([r[0] for r in rows])
        ts = np.array([r[1] for r in rows], dtype=float)
        mat = np.vstack([np.frombuffer(r[2], dtype=np.float32) for r in rows])
        return ids, ts, mat
