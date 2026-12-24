"""One text file a user can read, check and send when something goes wrong.

It never contains photos, search words, people names, recognised text or coordinates. File names
and folders are replaced by numbered placeholders that keep only the extension. Nothing is sent:
the user saves the file and decides.
"""
from __future__ import annotations

import getpass
import os
import platform
import re
import shutil
import sys
from collections import Counter
from datetime import datetime
from importlib import metadata
from pathlib import Path

import psutil

from . import __version__, config
from .db import DB

LOG_BYTES = 2 * 1024 * 1024
LOG_LINES = 600
_EXTS = "|".join(sorted((e[1:] for e in config.IMAGE_EXT | config.VIDEO_EXT | config.AUDIO_EXT), key=len, reverse=True))
_MEDIA = re.compile(rf"\.({_EXTS})(?![A-Za-z0-9])", re.I)
_START = r"(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\(?=[^\s\\])|(?<![\w:/.<>])/(?=[^\s/]))"
# A quoted path ends at its quote. An unquoted one may hold spaces, so it runs to the next character
# that no Windows file name can contain, or to the drive letter of the next path: hiding too much is better than leaking half a name.
_PATH = re.compile(rf"""(?P<q>["'])(?P<quoted>{_START}[^"'\r\n]*)(?P=q)|(?P<bare>{_START}(?:(?!(?<![A-Za-z])[A-Za-z]:[\\/])[^:*?"<>|\r\n])*)""")
_BARE_NAME = re.compile(rf"[^\s\0:*?\"'<>|\\/]+\.(?:{_EXTS})(?![A-Za-z0-9])", re.I)
_CODE = re.compile(r'(?P<head>File ")[^"\r\n]*[\\/](?P<tail>(?:mediaking|site-packages|[Ll]ib|python3\.\d+)[\\/][^"\r\n]*\.pyw?")')
_IP = re.compile(r"(?<![\d.])(?!127\.0\.0\.1|0\.0\.0\.0)\d{1,3}(?:\.\d{1,3}){3}(?![\d.])")


class Redactor:
    def __init__(self, words=()):
        self._seen: dict[str, int] = {}
        words = sorted({w for w in words if w and len(w) >= 2}, key=len, reverse=True)
        self._words = re.compile("|".join(rf"(?<![A-Za-z0-9_]){re.escape(w)}(?![A-Za-z0-9_])" for w in words),
                                 re.I) if words else None

    def path(self, text: str) -> str:
        text = text.strip().rstrip("\\/")
        key = re.sub(r"[\\/]+", "/", text).casefold()
        number = self._seen.setdefault(key, len(self._seen) + 1)
        ext = _MEDIA.search(text)
        return f"<文件{number}.{ext[1].lower()}>" if ext else f"<路径{number}>"

    def __call__(self, text: str) -> str:
        done: list[str] = []            # finished pieces, out of reach of the following rules

        def put(piece: str) -> str:
            done.append(piece)
            return f"\0{len(done) - 1}\0"

        # Our own source lines are what a traceback is for.
        text = _CODE.sub(lambda m: put(m["head"] + m["tail"]), text.replace("\0", ""))
        text = _PATH.sub(lambda m: put(self.path(m["quoted"] or m["bare"])), text)
        text = _BARE_NAME.sub(lambda m: put(self.path(m[0])), text)
        text = _IP.sub("<IP>", text)
        if self._words:
            text = self._words.sub("<用户名>", text)
        return re.sub("\0(\\d+)\0", lambda m: done[int(m[1])], text)


def _user_words() -> list[str]:
    words = [Path.home().name, platform.node()]
    try:
        words.append(getpass.getuser())
    except Exception:  # noqa: BLE001 - no user database
        pass
    return [w for w in words if w.lower() not in ("root", "user", "users", "admin", "administrator", "localhost")]


def _drive(folder: str) -> str:
    if folder.startswith(("\\\\", "//")):
        return "网络共享"
    if sys.platform != "win32":
        return "本机"
    try:
        import ctypes

        kind = ctypes.windll.kernel32.GetDriveTypeW(os.path.splitdrive(folder)[0] + "\\")
        return {1: "盘符不存在", 2: "可移动磁盘", 3: "本地磁盘", 4: "网络盘", 5: "光盘"}.get(kind, "未知")
    except Exception:  # noqa: BLE001
        return "未知"


def _gb(n: float) -> str:
    return f"{n / 1024 ** 3:.1f} GB"


def _package(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "未知"


def _read_log(path: Path) -> list[str]:
    try:
        with path.open("rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - LOG_BYTES))
            lines = f.read().decode("utf-8", errors="replace").splitlines()
        return lines[1:] if size > LOG_BYTES else lines
    except OSError:
        return []


def _index_section(db_path: Path) -> list[str]:
    if not db_path.exists():
        return ["还没有索引"]
    db = DB(db_path)
    try:
        rows = db.conn.execute
        counts: Counter = Counter()
        for path, screen in rows("SELECT path, is_screen FROM media"):
            counts[(Path(path.replace("\\", "/")).suffix.lower() or "无扩展名", bool(screen))] += 1
        out = [f"索引文件 {db_path.stat().st_size / 1024 ** 2:.1f} MB；模型 {db.get_kv('model') or '—'}"]
        for ext in sorted({e for e, _ in counts}, key=lambda e: -(counts[e, False] + counts[e, True])):
            hidden = counts[ext, True]
            out.append(f"{ext}：{counts[ext, False] + hidden}" + (f"（其中隔离为截图/文档 {hidden}）" if hidden else ""))
        one = lambda sql: rows(sql).fetchone()[0]  # noqa: E731
        out += [
            f"有定位 {one('SELECT count(*) FROM media WHERE lat IS NOT NULL')}；"
            f"有地址 {one('SELECT count(*) FROM media WHERE place_source IS NOT NULL')}；"
            f"向量 {one('SELECT count(*) FROM vectors')}",
            f"上次清点后尚未处理 {one('SELECT count(*) FROM index_todo')}",
            f"文字识别已处理 {one('SELECT count(*) FROM ocr_text')}；人脸 {one('SELECT count(*) FROM faces')}；"
            f"人物识别{'已开启' if db.get_kv('faces_enabled') == '1' else '未开启'}",
        ]
        fixed = [r[0] for r in rows("SELECT screen_score FROM media WHERE screen_user=0 AND screen_score IS NOT NULL "
                                    "ORDER BY screen_score")]
        if fixed:                       # labelled examples for tuning the filter: scores only
            shown = fixed[::max(1, len(fixed) // 100)]
            out.append(f"用户放回普通搜索 {len(fixed)} 张，过滤分数：" + " ".join(f"{s:.4f}" for s in shown))
        return out
    finally:
        db.conn.close()


def build(service, *, log_path: Path | None = None) -> str:
    """The report as text. A part that fails is reported as failed; the rest is still useful."""
    redact = Redactor(_user_words())
    out: list[str] = []

    def section(title: str, make):
        out.append(f"\n== {title} ==")
        try:
            out.extend(redact(str(line)) for line in make())
        except Exception as exc:  # noqa: BLE001
            out.append(redact(f"（这部分读取失败：{type(exc).__name__}: {exc}）"))

    def system():
        mem, own = psutil.virtual_memory(), psutil.Process().memory_info().rss
        free = shutil.disk_usage(service.engine.db_path.parent).free
        return [f"MediaKing {__version__}（{'安装包' if getattr(sys, 'frozen', False) else '源码环境'}）",
                f"{platform.platform()} {platform.machine()}；Python {platform.python_version()}",
                f"CPU {os.cpu_count()} 线程；内存 {_gb(mem.total)}，可用 {_gb(mem.available)}；本程序占用 {_gb(own)}",
                f"索引所在磁盘剩余 {_gb(free)}",
                f"推理后端 {config.EMBED_BACKEND} / {config.ONNX_VARIANT}；"
                + "，".join(f"{p} {_package(p)}" for p in ("onnxruntime", "rapidocr", "rawpy", "pillow", "pywebview"))]

    def capabilities():
        stats = service.stats()
        return ["；".join(f"{k}={v}" for k, v in (stats.get("capabilities") or {}).items()),
                f"图片文字识别组件：{'可用' if stats.get('ocr_available') else '不可用'}",
                f"后台自动索引：{(stats.get('auto_index') or {}).get('minutes', 0)} 分钟"]

    def folders():
        found = service.stats().get("folders") or []
        return [f"{redact.path(f)}：{_drive(f)}" for f in found] or ["无"]

    def jobs():
        found = service.job_history()
        lines = []
        for j in found:
            p = j["progress"]
            done = f" {p.get('done')}/{p.get('total')}" if p.get("total") else ""
            lines.append(f"{j['created_at']} {j['kind']} {j['state']} {p.get('stage', '')}{done}"
                         + (f"；错误 {j['error']}" if j["error"] else ""))
            totals = (j["stats"] or {}).get("totals")
            if totals:
                lines.append("    " + "，".join(f"{k}={v}" for k, v in totals.items() if v))
        return lines or ["无"]

    log = _read_log(log_path or config.HOME / "mediaking.log")

    def skipped():
        counts: Counter = Counter()
        for line in log:
            m = re.match(r"\s*! (skip|faces|restore) (.*)", line)
            if m:
                ext = _MEDIA.search(m[2])
                counts[(m[1], "." + ext[1].lower() if ext else "其他", redact(m[2]).split(": ", 1)[-1])] += 1
        # The same error with different file numbers is one kind of error.
        merged: Counter = Counter()
        for (kind, ext, error), n in counts.items():
            merged[(kind, ext, re.sub(r"<(文件|路径)\d+", r"<\1", error)[:160])] += n
        return [f"{n} 次 {ext}（{ {'skip': '索引', 'faces': '人脸', 'restore': '放回搜索'}[kind] }）：{error}"
                for (kind, ext, error), n in merged.most_common(30)] or ["无"]

    section("程序与电脑", system)
    section("功能", capabilities)
    section("索引", lambda: _index_section(service.engine.db_path))
    section("相册文件夹", folders)
    section("任务", jobs)
    section("读取失败的文件（按原因合并）", skipped)
    section(f"日志最后 {LOG_LINES} 行", lambda: log[-LOG_LINES:] or ["无"])
    head = [f"MediaKing 诊断信息  {datetime.now().astimezone().isoformat(timespec='seconds')}",
            "不包含照片、搜索词、人物姓名、识别出的文字和坐标；文件名、文件夹和用户名已用编号代替。",
            "发送前可以先打开看一遍。"]
    return "\n".join(head + out) + "\n"
