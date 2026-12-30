"""Local filesystem browsing helpers for the novice-friendly folder picker dialog."""
from __future__ import annotations

import os
import shutil
import string
import subprocess
import sys
from pathlib import Path

from . import config
from .service import ServiceError

_SKIP_NAMES = {"$recycle.bin", "system volume information", "recovery"}
PICK_MEDIA = "请选择包含照片、视频或音频的文件夹"
_MEDIA_EXTS = config.IMAGE_EXT | config.VIDEO_EXT | config.AUDIO_EXT


def _is_hidden_name(name: str) -> bool:
    lower = name.lower()
    return name.startswith(".") or lower in _SKIP_NAMES


def list_roots() -> list[dict]:
    """Return quick-jump root folders (user libraries + drives/mounts)."""
    home = Path.home()
    candidates: list[tuple[str, Path]] = []
    if sys.platform == "win32":
        for label, sub in (("图片", "Pictures"), ("视频", "Videos"), ("桌面", "Desktop"), ("下载", "Downloads")):
            candidates.append((label, home / sub))
        candidates.append(("用户目录", home))
        for letter in string.ascii_uppercase:
            drive = Path(f"{letter}:\\")
            # Probe in the guarded is_dir() loop below: an offline volume can raise.
            candidates.append((f"{letter}: 盘", drive))
    else:
        for label, sub in (("图片", "Pictures"), ("视频", "Videos"), ("桌面", "Desktop"), ("下载", "Downloads")):
            candidates.append((label, home / sub))
        candidates.append(("主目录", home))
        for label, root in (("外接卷", Path("/Volumes")), ("挂载目录", Path("/mnt")), ("媒体目录", Path("/media")), ("根目录", Path("/"))):
            if root.exists():
                candidates.append((label, root))

    out: list[dict] = []
    seen: set[str] = set()
    for label, path in candidates:
        try:
            if not path.is_dir():
                continue
            resolved = str(path.resolve())
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append({"label": label, "path": resolved})
    return out


def default_browse_path() -> Path:
    pictures = Path.home() / "Pictures"
    if pictures.is_dir():
        return pictures
    return Path.home()


def list_directory(raw_path: str | None = None, max_scan: int = 500) -> dict:
    """List non-hidden immediate subdirectories and a quick count of direct media files."""
    if raw_path and raw_path.strip():
        target = Path(raw_path.strip().strip('"')).expanduser()
    else:
        target = default_browse_path()
    try:
        resolved = target.resolve()
    except OSError as exc:
        raise ServiceError("invalid_path", f"无法访问路径：{exc}", 400) from None
    if not resolved.exists() or not resolved.is_dir():
        raise ServiceError("not_a_directory", f"文件夹不存在：{resolved}", 400)

    dirs: list[dict] = []
    direct_media_count = 0
    scanned = 0
    try:
        with os.scandir(resolved) as it:
            for entry in it:
                name = entry.name
                if _is_hidden_name(name):
                    continue
                try:
                    if entry.is_dir(follow_symlinks=False):
                        dirs.append({"name": name, "path": str(Path(entry.path))})
                    elif scanned < max_scan:
                        scanned += 1
                        if os.path.splitext(name)[1].lower() in _MEDIA_EXTS:
                            direct_media_count += 1
                except OSError:
                    continue
    except PermissionError:
        raise ServiceError("permission_denied", f"没有权限访问此文件夹：{resolved}", 403) from None
    except OSError as exc:
        raise ServiceError("read_error", f"读取文件夹失败：{exc}", 400) from None

    dirs.sort(key=lambda item: item["name"].lower())
    parent = str(resolved.parent) if resolved.parent != resolved else None
    return {
        "current": str(resolved),
        "parent": parent,
        "dirs": dirs,
        "direct_media_count": direct_media_count,
        "count_capped": scanned >= max_scan,
    }


_WINDOWS_PICKER = """
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.StartPosition = 'CenterScreen'
$owner.Width = 0
$owner.Height = 0
$owner.ShowInTaskbar = $false
$owner.Opacity = 0
if ($env:MEDIAKING_PICK_FILE) {
    $dialog = New-Object System.Windows.Forms.OpenFileDialog
    $dialog.Title = $env:MEDIAKING_PICK_TITLE
    $dialog.Filter = 'MediaKing (*.db)|*.db|*.*|*.*'
} else {
    $dialog = New-Object System.Windows.Forms.FolderBrowserDialog
    $dialog.Description = $env:MEDIAKING_PICK_TITLE
    $dialog.ShowNewFolderButton = $false
    # Only newer PowerShell versions know these; without them the dialog still works.
    try { $dialog.UseDescriptionForTitle = $true } catch {}
    try { $dialog.AutoUpgradeEnabled = $true } catch {}
}
if (-not $env:MEDIAKING_PICK_FILE -and $env:MEDIAKING_PICK_INIT -and (Test-Path -LiteralPath $env:MEDIAKING_PICK_INIT -PathType Container)) {
    $dialog.SelectedPath = $env:MEDIAKING_PICK_INIT
}
try {
    $result = $dialog.ShowDialog($owner)
    $chosen = if ($env:MEDIAKING_PICK_FILE) { $dialog.FileName } else { $dialog.SelectedPath }
    if ($result -eq [System.Windows.Forms.DialogResult]::OK -and $chosen) {
        [Console]::Out.Write($chosen)
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"""


def _run_windows_picker(initial_dir: str | None, title: str = PICK_MEDIA, file: bool = False) -> str | None:
    env = {**os.environ, "MEDIAKING_PICK_TITLE": title, "MEDIAKING_PICK_FILE": "1" if file else ""}
    if initial_dir:
        env["MEDIAKING_PICK_INIT"] = str(initial_dir)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", _WINDOWS_PICKER],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=300, creationflags=creationflags,
    )
    if proc.returncode != 0:
        raise ServiceError("picker_failed", "无法打开系统文件夹选择窗口，请直接在下方目录列表中点选。", 500)
    selected = (proc.stdout or "").strip()
    return selected or None


def _run_macos_picker(initial_dir: str | None, title: str = PICK_MEDIA, file: bool = False) -> str | None:
    prompt = title.replace("\\", "\\\\").replace('"', '\\"')
    choose = f'choose {"file" if file else "folder"} with prompt "{prompt}"'
    cmd = ["osascript", "-e", f"POSIX path of ({choose})"]
    if initial_dir and Path(initial_dir).is_dir():
        escaped = str(initial_dir).replace("\\", "\\\\").replace('"', '\\"')
        cmd = [
            "osascript", "-e",
            f'POSIX path of ({choose} default location POSIX file "{escaped}")',
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if proc.returncode != 0:
        if "User canceled" in (proc.stderr or "") or "-128" in (proc.stderr or ""):
            return None
        raise ServiceError("picker_failed", "无法打开系统文件夹选择窗口，请直接在下方目录列表中点选。", 500)
    selected = (proc.stdout or "").strip()
    return selected.rstrip("/") if selected and selected != "/" else (selected or None)


def _run_linux_picker(initial_dir: str | None, title: str = PICK_MEDIA, file: bool = False) -> str | None:
    zenity = shutil.which("zenity")
    if zenity:
        cmd = [zenity, "--file-selection", f"--title={title}", *([] if file else ["--directory"])]
        if initial_dir and Path(initial_dir).is_dir():
            cmd.append(f"--filename={str(initial_dir).rstrip('/')}/")
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        if proc.returncode == 0:
            return (proc.stdout or "").strip() or None
        if proc.returncode == 1:
            return None
    kdialog = shutil.which("kdialog")
    if kdialog:
        start = str(initial_dir) if initial_dir and Path(initial_dir).is_dir() else str(Path.home())
        proc = subprocess.run(
            [kdialog, "--title", title, "--getopenfilename" if file else "--getexistingdirectory", start],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip() or None
        if proc.returncode == 1:
            return None
    raise ServiceError("picker_unavailable", "当前环境不支持系统弹窗，请直接在下方目录列表中点选文件夹。", 501)


def _pick(initial_dir: str | None, title: str, file: bool) -> str | None:
    run = {"win32": _run_windows_picker, "darwin": _run_macos_picker}.get(sys.platform, _run_linux_picker)
    try:
        return run(initial_dir, title, file)
    except subprocess.TimeoutExpired:
        return None


def pick_folder_native(initial_dir: str | None = None, title: str = PICK_MEDIA) -> dict:
    """Open a native OS folder selection dialog on the host desktop."""
    init = initial_dir.strip().strip('"') if isinstance(initial_dir, str) and initial_dir.strip() else None
    selected = _pick(init, title, False)
    return {"path": selected, "cancelled": not bool(selected)}


def pick_file_native(title: str) -> str | None:
    return _pick(None, title, True)
