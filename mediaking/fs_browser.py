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


def _run_windows_picker(initial_dir: str | None) -> str | None:
    ps_script = """
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Windows.Forms
$owner = New-Object System.Windows.Forms.Form
$owner.TopMost = $true
$owner.StartPosition = 'CenterScreen'
$owner.Width = 0
$owner.Height = 0
$owner.ShowInTaskbar = $false
$owner.Opacity = 0
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.Description = '请选择包含照片、视频或音频的文件夹'
$dialog.UseDescriptionForTitle = $true
$dialog.AutoUpgradeEnabled = $true
$dialog.ShowNewFolderButton = $false
if ($env:MEDIAKING_PICK_INIT -and (Test-Path -LiteralPath $env:MEDIAKING_PICK_INIT -PathType Container)) {
    $dialog.SelectedPath = $env:MEDIAKING_PICK_INIT
}
try {
    $result = $dialog.ShowDialog($owner)
    if ($result -eq [System.Windows.Forms.DialogResult]::OK -and $dialog.SelectedPath) {
        [Console]::Out.Write($dialog.SelectedPath)
    }
} finally {
    $dialog.Dispose()
    $owner.Dispose()
}
"""
    env = os.environ.copy()
    if initial_dir:
        env["MEDIAKING_PICK_INIT"] = str(initial_dir)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-STA", "-Command", ps_script],
        env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=300, creationflags=creationflags,
    )
    if proc.returncode != 0:
        raise ServiceError("picker_failed", "无法打开系统文件夹选择窗口，请直接在下方目录列表中点选。", 500)
    selected = (proc.stdout or "").strip()
    return selected or None


def _run_macos_picker(initial_dir: str | None) -> str | None:
    cmd = ["osascript", "-e", 'POSIX path of (choose folder with prompt "请选择照片或视频文件夹")']
    if initial_dir and Path(initial_dir).is_dir():
        escaped = str(initial_dir).replace("\\", "\\\\").replace('"', '\\"')
        cmd = [
            "osascript", "-e",
            f'POSIX path of (choose folder with prompt "请选择照片或视频文件夹" default location POSIX file "{escaped}")',
        ]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    if proc.returncode != 0:
        if "User canceled" in (proc.stderr or "") or "-128" in (proc.stderr or ""):
            return None
        raise ServiceError("picker_failed", "无法打开系统文件夹选择窗口，请直接在下方目录列表中点选。", 500)
    selected = (proc.stdout or "").strip()
    return selected.rstrip("/") if selected and selected != "/" else (selected or None)


def _run_linux_picker(initial_dir: str | None) -> str | None:
    zenity = shutil.which("zenity")
    if zenity:
        cmd = [zenity, "--file-selection", "--directory", "--title=请选择照片或视频文件夹"]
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
            [kdialog, "--getexistingdirectory", start],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300,
        )
        if proc.returncode == 0:
            return (proc.stdout or "").strip() or None
        if proc.returncode == 1:
            return None
    raise ServiceError("picker_unavailable", "当前环境不支持系统弹窗，请直接在下方目录列表中点选文件夹。", 501)


def pick_folder_native(initial_dir: str | None = None) -> dict:
    """Open a native OS folder selection dialog on the host desktop."""
    init = initial_dir.strip().strip('"') if isinstance(initial_dir, str) and initial_dir.strip() else None
    try:
        if sys.platform == "win32":
            selected = _run_windows_picker(init)
        elif sys.platform == "darwin":
            selected = _run_macos_picker(init)
        else:
            selected = _run_linux_picker(init)
    except subprocess.TimeoutExpired:
        return {"path": None, "cancelled": True}
    return {"path": selected, "cancelled": not bool(selected)}
