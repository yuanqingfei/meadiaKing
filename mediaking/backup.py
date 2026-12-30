"""Back up the index to one file and bring it back, also when the photos moved to another place.

The index holds absolute paths. After reinstalling Windows a drive often has another letter, so a
backup is first copied aside and checked; the user says where missing folders are now, and only
then does it replace the current index. The current index is kept in a file of its own.

The page never sends a path: files and folders are chosen in dialogs of this computer.
"""
from __future__ import annotations

import json
import ntpath
import os
import posixpath
import shutil
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Callable

from .db import DB, copy_index
from .exports import show_in_folder
from .service import ServiceError

SAMPLE = 100            # files looked up to tell whether a folder is where the backup says


def _windows(path: str) -> bool:
    return not path.startswith("/")


def is_under(path: str, root: str) -> bool:
    base = root.rstrip("\\/")
    if _windows(root):
        path, base = path.casefold().replace("/", "\\"), base.casefold().replace("/", "\\")
        return path == base or path.startswith(base + "\\")
    return path == base or path.startswith(base + "/")


def moved_path(path: str, old: str, new: str) -> str:
    rest = path[len(old.rstrip("\\/")):]
    parts = rest.replace("\\", "/").split("/") if _windows(old) else rest.split("/")
    return str(Path(new, *filter(None, parts)))


def _folders(raw: str | None) -> list[str]:
    try:
        value = json.loads(raw or "[]")
    except ValueError:
        return []
    return [f for f in value if isinstance(f, str) and f] if isinstance(value, list) else []


def media_roots(db: DB) -> dict[str, list[str]]:
    """``{outermost folder: its files}`` for everything in the index."""
    paths = [r[0] for r in db.conn.execute("SELECT path FROM media ORDER BY path")]
    roots: list[str] = []
    for folder in sorted(_folders(db.get_kv("indexed_folders")) + _folders(db.get_kv("last_folders")), key=len):
        if not any(is_under(folder, r) for r in roots):
            roots.append(folder)
    out: dict[str, list[str]] = {r: [] for r in roots}
    loose: dict[str, list[str]] = {}
    for p in paths:
        root = next((r for r in roots if is_under(p, r)), None)
        if root is not None:
            out[root].append(p)
        else:               # e.g. imported from a phone, or a folder whose first run never finished
            loose.setdefault(ntpath.splitdrive(p)[0].casefold() if _windows(p) else "/", []).append(p)
    for group in loose.values():
        tool = ntpath if _windows(group[0]) else posixpath
        out[tool.commonpath([tool.dirname(p) for p in group])] = group
    return {r: files for r, files in out.items() if files}


def _look_up(files: list[str], old: str, new: str) -> int:
    """How many of some sample files are really in ``new``."""
    if not os.path.isdir(new):          # do not wait for every file of an absent network drive
        return 0
    return sum(os.path.isfile(moved_path(p, old, new)) for p in _sample(files))


def _sample(files: list[str]) -> list[str]:
    return files if len(files) <= SAMPLE else [files[i * len(files) // SAMPLE] for i in range(SAMPLE)]


def remap(db: DB, moves: dict[str, str]) -> None:
    """Point everything below each old folder to its new one."""
    def target(path: str) -> str:
        return next((moved_path(path, old, new) for old, new in moves.items() if is_under(path, old)), path)

    with db.conn:
        rows = db.conn.execute("SELECT id,path FROM media").fetchall()
        changed = [(target(r["path"]), r["id"]) for r in rows]
        if len({p for p, _ in changed}) != len(rows):
            raise ServiceError("same_folder", "有两个文件夹指向了同一个位置，请重新指定。", 409)
        changed = [(new, mid) for (new, mid), r in zip(changed, rows) if new != r["path"]]
        # Two steps, because folders may have swapped their places.
        db.conn.executemany("UPDATE media SET path='?'||id WHERE id=?", [(mid,) for _, mid in changed])
        db.conn.executemany("UPDATE media SET path=? WHERE id=?", changed)
        # File numbers belong to the old disk; the next index run reads the new ones.
        db.conn.execute("UPDATE media SET file_key=NULL")
        todo = [(target(r["root"]), target(r["path"]), r["kind"])
                for r in db.conn.execute("SELECT root,path,kind FROM index_todo")]
        db.conn.execute("DELETE FROM index_todo")
        db.conn.executemany("INSERT OR IGNORE INTO index_todo(root,path,kind) VALUES(?,?,?)", todo)
        for key in ("indexed_folders", "last_folders"):
            folders = list(dict.fromkeys(map(target, _folders(db.get_kv(key)))))
            db.conn.execute("INSERT OR REPLACE INTO kv(key,value) VALUES(?,?)",
                            (key, json.dumps(folders, ensure_ascii=False)))
        db.conn.execute("DELETE FROM kv WHERE key IN ('index_rounds','export_folder')")


class Backup:
    """``pick_folder(title)`` and ``pick_file(title)`` return a path, or ``None`` when cancelled."""

    def __init__(self, service, pick_folder: Callable[[str], str | None], pick_file: Callable[[str], str | None]):
        self._service = service
        self._pick_folder, self._pick_file = pick_folder, pick_file
        self._busy = threading.Lock()
        self._live = Path(service.engine.db_path)
        self._staged = self._live.with_name(self._live.name + ".restore")
        self._previous = self._live.with_name(self._live.stem + ".before-restore.db")
        self._saved: Path | None = None
        self._info: dict | None = None
        self._files: dict[str, list[str]] = {}

    @contextmanager
    def _alone(self):
        if not self._busy.acquire(blocking=False):
            raise ServiceError("backup_busy", "已经有一个备份或恢复正在进行，请先完成它。", 409)
        try:
            yield
        finally:
            self._busy.release()

    @staticmethod
    def _need_space(folder: Path, size: int) -> None:
        if shutil.disk_usage(folder).free < size + 50 * 1024 ** 2:
            raise ServiceError("disk_full", f"磁盘空间不够：需要约 {size / 1024 ** 2:,.0f} MB。请换一个位置或先清理空间。", 409)

    # ---------------------------------------------------------------- back up
    def save(self) -> dict:
        with self._alone():
            if not self._live.is_file() or not self._service.stats()["total"]:
                raise ServiceError("no_index", "还没有索引，没有内容可以备份。", 409)
            self._service.require_idle()
            chosen = self._pick_folder("备份保存到哪个文件夹？建议选移动硬盘或另一个盘")
            if not chosen:
                return {"saved": False}
            path = Path(chosen) / f"MediaKing备份_{time.strftime('%Y%m%d_%H%M%S')}.db"
            tmp = path.with_name(f".{path.name}.tmp")
            try:
                self._need_space(path.parent, self._live.stat().st_size)
                with self._service.exclusive():
                    copy_index(self._live, tmp)
                os.replace(tmp, path)
            except PermissionError:
                raise ServiceError("backup_denied", "没有权限写入这个文件夹，请换一个位置。", 409) from None
            except (OSError, sqlite3.Error, ValueError) as exc:
                raise ServiceError("backup_failed", f"备份没有成功：{exc}", 500) from None
            finally:
                _remove(tmp)
            self._saved = path
            return {"saved": True, "path": str(path), "bytes": path.stat().st_size}

    def reveal(self) -> dict:
        if self._saved is None or not self._saved.parent.is_dir():
            raise ServiceError("backup_missing", "找不到刚才备份的文件夹。", 404)
        show_in_folder(self._saved)
        return {"ok": True}

    # ---------------------------------------------------------------- restore
    def open(self) -> dict:
        """Choose a backup, check it and say which of its folders are found on this computer."""
        with self._alone():
            chosen = self._pick_file("选择 MediaKing 备份文件")
            if not chosen:
                return {"opened": False}
            source = Path(chosen)
            self._forget()
            try:
                if source.resolve() == self._live.resolve():
                    raise ServiceError("same_index", "这就是正在使用的索引，请选择备份文件。", 409)
                self._live.parent.mkdir(parents=True, exist_ok=True)
                self._need_space(self._live.parent, source.stat().st_size)
                copy_index(source, self._staged)
                db = DB(self._staged)               # brings a backup of an older version up to date
                try:
                    count = dict(db.conn.execute("SELECT kind,COUNT(*) FROM media GROUP BY kind").fetchall())
                    people = db.conn.execute("SELECT COUNT(*) FROM persons WHERE name IS NOT NULL").fetchone()[0]
                    self._files = media_roots(db)
                finally:
                    db.conn.close()
            except (sqlite3.Error, ValueError):
                self._forget()
                raise ServiceError("not_a_backup", "这个文件不是 MediaKing 的备份，或者已经损坏。", 400) from None
            except OSError as exc:
                self._forget()
                raise ServiceError("backup_unreadable", f"读不了这个文件：{exc.strerror or exc}", 409) from None
            except BaseException:
                self._forget()
                raise
            self._info = {
                "opened": True, "name": source.name,
                "saved_at": datetime.fromtimestamp(source.stat().st_mtime).isoformat(timespec="minutes"),
                "photos": count.get("photo", 0), "videos": count.get("video", 0), "audios": count.get("audio", 0),
                "people": people, "replaces": self._service.stats()["total"],
                "folders": [self._folder(root, root) for root in self._files]}
            return self._info

    def _folder(self, root: str, now: str) -> dict:
        files = self._files[root]
        return {"path": root, "now": now, "count": len(files), "checked": len(_sample(files)),
                "found": _look_up(files, root, now)}

    def _opened(self) -> dict:
        if self._info is None or not self._staged.is_file():
            raise ServiceError("no_backup_open", "请先选择备份文件。", 409)
        return self._info

    def locate(self, index) -> dict:
        """The user shows where one folder of the backup is now."""
        with self._alone():
            info = self._opened()
            if type(index) is not int or not 0 <= index < len(info["folders"]):
                raise ServiceError("invalid_folder", "找不到这个文件夹", 400)
            root = info["folders"][index]["path"]
            chosen = self._pick_folder(f"「{root}」现在在哪里？")
            if not chosen:
                return info
            base = Path(chosen).resolve()
            name = (ntpath if _windows(root) else posixpath).basename(root.rstrip("\\/"))
            # Choosing the folder around it is an easy mistake to make.
            best = max((self._folder(root, str(p)) for p in ((base, base / name) if name else (base,))),
                       key=lambda f: f["found"])
            if not best["found"]:
                raise ServiceError("not_here", "在这个文件夹里没有找到备份里的照片。请选择和原来对应的那个文件夹。", 409)
            info["folders"][index] = best
            return info

    def restore(self) -> dict:
        with self._alone():
            info = self._opened()
            moves = {f["path"]: f["now"] for f in info["folders"] if f["now"] != f["path"]}
            try:
                with self._service.exclusive():
                    db = DB(self._staged)
                    try:
                        remap(db, moves)
                        gpu = self._service.engine.index_device.status().get("enabled")
                        if isinstance(gpu, bool):       # a matter of this computer, not of the backup
                            db.set_kv("index_gpu", "auto" if gpu else "off")
                    finally:
                        db.conn.close()
                    kept = None
                    if self._live.is_file() and self._service.stats()["total"]:
                        self._need_space(self._live.parent, self._live.stat().st_size)
                        tmp = self._previous.with_name(self._previous.name + ".tmp")
                        _remove(tmp)
                        copy_index(self._live, tmp)
                        os.replace(tmp, self._previous)
                        kept = str(self._previous)
                    self._service.replace_index(self._staged)
            except (OSError, sqlite3.Error) as exc:
                raise ServiceError("restore_failed", f"恢复没有成功，现在的索引没有改变：{exc}", 500) from None
            self._forget()
            return {"total": info["photos"] + info["videos"] + info["audios"], "kept": kept}

    def cancel(self) -> dict:
        with self._alone():
            self._forget()
            return {"ok": True}

    def clean_up(self) -> None:
        """Remove the copy a crash may have left behind."""
        self._forget()

    def _forget(self) -> None:
        self._info, self._files = None, {}
        for suffix in ("", "-journal", "-wal", "-shm"):
            _remove(Path(f"{self._staged}{suffix}"))


def _remove(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass
