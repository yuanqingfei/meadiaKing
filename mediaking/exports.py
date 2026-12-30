"""Save an export where the user wants it, and open that very folder afterwards.

The app window used the download bar built into WebView2, whose folder button always opens the
system's default download folder, wherever the file was saved. So the window asks for the place,
writes the file and shows it in Explorer itself. A normal browser keeps its normal download.
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from . import config, diagnostics, place_report
from .db import DB
from .service import ServiceError

FOLDER_KEY = "export_folder"
KINDS = {"places": ("照片地点", ".xlsx", "Excel 表格 (*.xlsx)"), "diagnostics": ("MediaKing诊断", ".txt", "文本文件 (*.txt)")}


def file_name(what: str) -> str:
    label, ext, _ = KINDS[what]
    return f"{label}_{time.strftime('%Y%m%d_%H%M')}{ext}"


def diagnostics_bytes(service) -> bytes:
    # The BOM and CRLF keep old Notepad versions readable.
    return diagnostics.build(service).replace("\n", "\r\n").encode("utf-8-sig")


def show_in_folder(path: Path) -> None:
    """Open the folder of ``path`` in the file manager, with the file selected where that is possible."""
    if sys.platform == "win32":
        # Explorer wants exactly this quoting; a list would quote "/select," together with the path.
        subprocess.Popen(f'explorer /select,"{path}"' if path.exists() else f'explorer "{path.parent}"')
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path.parent)])


def open_with_default(path: Path) -> None:
    """Open a photo, video or audio file in the program the user chose for its type in the system."""
    if path.suffix.lower() not in config.IMAGE_EXT | config.VIDEO_EXT | config.AUDIO_EXT:
        raise ServiceError("not_media", "只能打开照片、视频和音频", 400)     # never run anything else
    if not path.is_file():
        raise ServiceError("original_missing", "打不开原文件：它可能已被移动或删除，或者移动硬盘、网络盘没有连接。", 404)
    try:
        if sys.platform == "win32":
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
    except OSError as exc:
        raise ServiceError("no_program", f"系统没有能打开 {path.suffix} 的默认程序。请在 Windows 的「设置 → 应用 → 默认应用」"
                           "里指定一个，或点「在浏览器看」。", 409) from exc


class Exporter:
    """``choose(folder, name, file_type)`` shows the save dialog and returns a path or ``None``."""

    def __init__(self, service, choose: Callable[[str, str, str], str | None]):
        self._service = service
        self._choose = choose
        self._busy = threading.Lock()
        self._saved: Path | None = None

    def _folder(self) -> str:
        if self._service.engine.db_path.exists():
            db = DB(self._service.engine.db_path)
            try:
                last = db.get_kv(FOLDER_KEY)
            finally:
                db.conn.close()
            if last and Path(last).is_dir():
                return last
        downloads = Path.home() / "Downloads"
        return str(downloads if downloads.is_dir() else Path.home())

    def _remember(self, folder: Path) -> None:
        if self._service.engine.db_path.exists():
            db = DB(self._service.engine.db_path)
            try:
                db.set_kv(FOLDER_KEY, str(folder))
            finally:
                db.conn.close()

    def save(self, what: str, located_only: bool = True) -> dict:
        if what not in KINDS:
            raise ServiceError("invalid_export", "未知的导出内容", 400)
        if not self._busy.acquire(blocking=False):
            raise ServiceError("export_busy", "已经有一个导出正在进行，请先完成它。", 409)
        try:
            _, ext, file_type = KINDS[what]
            chosen = self._choose(self._folder(), file_name(what), file_type)
            if not chosen:
                return {"saved": False}
            path = Path(chosen)
            if path.suffix.lower() != ext:
                path = path.with_name(path.name + ext)
                if path.exists():               # the dialog could not ask about this name
                    raise ServiceError("export_exists", f"「{path.name}」已经存在，请换一个文件名。", 409)
            tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            try:
                with tmp.open("w+b") as f:
                    if what == "places":
                        place_report.export(self._service.engine.db_path, f, located_only=located_only)
                    else:
                        f.write(diagnostics_bytes(self._service))
                os.replace(tmp, path)
            except PermissionError:
                raise ServiceError("export_denied", "无法保存：这个文件可能正在 Excel 里打开，或者没有权限写入这个文件夹。"
                                   "请关闭文件，或换一个位置再试。", 409) from None
            except OSError as exc:
                raise ServiceError("export_failed", f"保存失败：{exc.strerror or exc}", 500) from None
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass
            self._saved = path
            self._remember(path.parent)
            return {"saved": True, "path": str(path), "name": path.name, "folder": str(path.parent)}
        finally:
            self._busy.release()

    def reveal(self) -> dict:
        """Show the last saved file in its folder. Takes no path, so a page cannot open others."""
        path = self._saved
        if path is None or not path.parent.is_dir():
            raise ServiceError("export_missing", "找不到刚才导出的文件夹。", 404)
        show_in_folder(path)
        return {"ok": True}
