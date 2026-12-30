"""SQLite storage for media metadata and embedding vectors. One local file, no server."""
from __future__ import annotations

import sqlite3
import tempfile
from contextlib import closing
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
CREATE TABLE IF NOT EXISTS persons(
    id INTEGER PRIMARY KEY,
    name TEXT,                       -- NULL until the user names the person
    hidden INTEGER NOT NULL DEFAULT 0,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS faces(
    id INTEGER PRIMARY KEY,
    media_id INTEGER NOT NULL REFERENCES media(id) ON DELETE CASCADE,
    t REAL NOT NULL DEFAULT 0,       -- seconds into video (0 for photos)
    x REAL, y REAL, w REAL, h REAL,  -- box relative to the upright image (0..1)
    score REAL,
    vec BLOB NOT NULL,               -- 128 x float32, normalised
    thumb BLOB,                      -- cached JPEG crop
    person_id INTEGER REFERENCES persons(id) ON DELETE SET NULL,
    manual INTEGER NOT NULL DEFAULT 0  -- placed by the user: never regrouped automatically
);
CREATE INDEX IF NOT EXISTS idx_faces_media ON faces(media_id);
CREATE INDEX IF NOT EXISTS idx_faces_person ON faces(person_id);
CREATE TABLE IF NOT EXISTS people_undo(     -- how to take back the last corrections, newest first
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    data TEXT NOT NULL,
    created_at TEXT
);
CREATE TABLE IF NOT EXISTS index_todo(
    root TEXT NOT NULL,
    path TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY(root, path)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS face_scan(
    media_id INTEGER PRIMARY KEY REFERENCES media(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    face_count INTEGER NOT NULL DEFAULT 0,
    scanned_at TEXT
);
"""


class DB:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), timeout=30)      # grouping many faces writes for a while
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
        # What the user decided: 0 = a normal photo, 1 = a screenshot/document, NULL = the filter decides.
        if "screen_user" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN screen_user INTEGER")
        # place_source stays NULL until an address was worked out (see mediaking.place_report.backfill).
        for col in ("province", "district", "township", "village", "place_source"):
            if col not in cols:
                self.conn.execute(f"ALTER TABLE media ADD COLUMN {col} TEXT")
        if "alt" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN alt REAL")
        # NULL: the file was indexed before altitudes were read (see mediaking.place_report.backfill).
        if "alt_read" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN alt_read INTEGER")
        if "file_key" not in cols:
            self.conn.execute("ALTER TABLE media ADD COLUMN file_key TEXT")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_media_file_key ON media(file_key)")
        # Whose group the user took a face out of, so the recycle bin can put it back.
        if "removed_from" not in {r[1] for r in self.conn.execute("PRAGMA table_info(faces)")}:
            self.conn.execute("ALTER TABLE faces ADD COLUMN removed_from INTEGER "
                              "REFERENCES persons(id) ON DELETE SET NULL")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_faces_removed ON faces(removed_from)")
        self.conn.commit()

    # ---------------------------------------------------------------- kv
    def get_kv(self, key: str) -> str | None:
        r = self.conn.execute("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def set_kv(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO kv(key,value) VALUES(?,?)", (key, value))
        self.conn.commit()

    # ---------------------------------------------------------------- files found but not indexed yet
    def save_todo(self, root: str, items) -> None:
        """Remember what a finished scan of ``root`` still has to do; replaces the previous list."""
        with self.conn:
            self.conn.execute("DELETE FROM index_todo WHERE root=?", (root,))
            self.conn.executemany("INSERT OR IGNORE INTO index_todo(root,path,kind) VALUES(?,?,?)",
                                  ((root, str(path), kind) for path, kind in items))

    def todo(self, root: str) -> list[tuple[Path, str]]:
        return [(Path(r[0]), r[1]) for r in self.conn.execute(
            "SELECT path,kind FROM index_todo WHERE root=? ORDER BY path", (root,))]

    def todo_done(self, root: str, paths) -> None:
        with self.conn:
            self.conn.executemany("DELETE FROM index_todo WHERE root=? AND path=?", ((root, str(p)) for p in paths))

    # ---------------------------------------------------------------- media
    def existing(self) -> dict[str, tuple[int, float, int, float | None, str | None]]:
        return {r["path"]: (r["id"], r["mtime"], r["size"], r["screen_score"], r["file_key"])
                for r in self.conn.execute("SELECT id,path,mtime,size,screen_score,file_key FROM media")}

    def screen_choice(self, path: str) -> int | None:
        row = self.conn.execute("SELECT screen_user FROM media WHERE path=?", (path,)).fetchone()
        return row[0] if row else None

    def upsert_media(self, rec: dict, vectors: list[tuple[float, np.ndarray]]) -> int:
        cur = self.conn.cursor()
        choice = self.screen_choice(rec["path"])
        if choice is not None:                      # survives editing or re-reading the file
            rec = {**rec, "screen_user": choice}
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

    def all_media(self, *, visible_only=False) -> list[dict]:
        where = " WHERE is_screen=0" if visible_only else ""
        out = []
        for row in self.conn.execute("SELECT * FROM media" + where + " ORDER BY taken_at"):
            d = dict(row)
            d["taken_at"] = datetime.fromisoformat(d["taken_at"]) if d["taken_at"] else None
            out.append(d)
        return out

    def load_vectors(self, *, visible_only=False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Stream one consistent snapshot into a private, disposable file mapping."""
        source = " FROM vectors v"
        if visible_only:
            source += " JOIN media m ON m.id=v.media_id WHERE m.is_screen=0"
        self.conn.execute("SAVEPOINT vector_read")
        try:
            n, width = self.conn.execute("SELECT count(*), max(length(v.vec))" + source).fetchone()
            if not n:
                return np.zeros(0, int), np.zeros(0), np.zeros((0, 0), np.float32)
            if not width or width % 4:
                raise ValueError("Invalid vector size")
            ids, ts = np.empty(n, np.int64), np.empty(n, float)
            with tempfile.TemporaryFile() as stream:
                cursor = self.conn.execute("SELECT v.media_id,v.t,v.vec" + source)
                i = 0
                while rows := cursor.fetchmany(512):
                    for mid, t, blob in rows:
                        if len(blob) != width:
                            raise ValueError("Inconsistent vector dimensions")
                        ids[i], ts[i] = mid, t
                        stream.write(blob)
                        i += 1
                stream.flush()
                matrix = np.memmap(stream, dtype=np.float32, mode="r", shape=(n, width // 4))
            return ids, ts, matrix
        finally:
            self.conn.execute("RELEASE vector_read")


def copy_index(source: Path, destination: Path):
    """Create an independent, verified SQLite snapshot. Never overwrite an index."""
    source = source.expanduser().resolve(strict=True)
    destination = destination.expanduser()
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
        destination.touch(exist_ok=False)
        try:
            with closing(sqlite3.connect(str(destination))) as dst:
                src.backup(dst)
                for query in ("SELECT id,path,kind FROM media", "SELECT media_id,t,vec FROM vectors",
                              "SELECT key,value FROM kv", "SELECT media_id,text FROM ocr_text"):
                    dst.execute(query + " LIMIT 0")
                if (dst.execute("PRAGMA integrity_check").fetchall() != [("ok",)]
                        or dst.execute("PRAGMA foreign_key_check").fetchone()):
                    raise ValueError("Index integrity check failed")
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
