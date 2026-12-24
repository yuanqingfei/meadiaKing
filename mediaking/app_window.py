"""Standalone desktop app window controller & persistent remote-access settings.

Uses pywebview (WebView2 on Windows 10/11) when installed so MediaKing runs in its own
dedicated window instead of a browser tab. When pywebview is unavailable, falls back to
a chromeless browser app window (Edge/Chrome ``--app=...``) and finally the default
browser. Closing the window hides to the system tray whenever resident mode is active,
keeping background indexing and mobile browser LAN/Tailscale access alive.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Callable

DEFAULT_PORT = 8765


def server_config_path(data_home: Path) -> Path:
    return Path(data_home) / "server_config.json"


def load_server_config(data_home: Path) -> dict:
    """Read ``<MEDIAKING_HOME>/server_config.json`` safely with defaults."""
    defaults = {"remote_enabled": False, "port": DEFAULT_PORT, "password": ""}
    path = server_config_path(data_home)
    if not path.is_file():
        return defaults
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return defaults
    if not isinstance(raw, dict):
        return defaults
    try:
        port = int(raw.get("port") or DEFAULT_PORT)
        if not (1 <= port <= 65535):
            port = DEFAULT_PORT
    except (TypeError, ValueError):
        port = DEFAULT_PORT
    pwd = raw.get("password")
    return {
        "remote_enabled": bool(raw.get("remote_enabled", False)),
        "port": port,
        "password": pwd.strip() if isinstance(pwd, str) else "",
    }


def save_server_config(
    data_home: Path,
    *,
    remote_enabled: bool,
    password: str,
    port: int = DEFAULT_PORT,
) -> dict:
    """Atomically persist remote-access settings under ``<MEDIAKING_HOME>/server_config.json``."""
    try:
        port_val = int(port)
        if not (1 <= port_val <= 65535):
            port_val = DEFAULT_PORT
    except (TypeError, ValueError):
        port_val = DEFAULT_PORT
    payload = {
        "remote_enabled": bool(remote_enabled),
        "port": port_val,
        "password": str(password or "").strip(),
    }
    path = server_config_path(data_home)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return payload


def find_app_mode_browser() -> str | None:
    """Locate Edge or Chrome/Chromium for standalone ``--app=<url>`` fallback window."""
    if sys.platform == "win32":
        pf86 = os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
        pf = os.environ.get("ProgramFiles") or r"C:\Program Files"
        local = os.environ.get("LOCALAPPDATA") or ""
        candidates = [
            Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
            Path(local) / "Microsoft" / "Edge" / "Application" / "msedge.exe" if local else None,
            Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(local) / "Google" / "Chrome" / "Application" / "chrome.exe" if local else None,
        ]
        for cand in candidates:
            if cand is not None and cand.is_file():
                return str(cand)
        for name in ("msedge.exe", "msedge", "chrome.exe", "chrome"):
            found = shutil.which(name)
            if found:
                return found
        return None
    if sys.platform == "darwin":
        for cand in (
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ):
            if Path(cand).is_file():
                return cand
        return None
    for name in ("microsoft-edge", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


def webview2_available() -> bool:
    """False on Windows without WebView2: pywebview would silently use the IE engine, which cannot run our UI."""
    if sys.platform != "win32":
        return True
    import winreg

    client = r"Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}"
    for root, path in ((winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\WOW6432Node\{client}"),
                       (winreg.HKEY_LOCAL_MACHINE, rf"SOFTWARE\{client}"),
                       (winreg.HKEY_CURRENT_USER, rf"SOFTWARE\{client}")):
        try:
            with winreg.OpenKey(root, path) as key:
                version = str(winreg.QueryValueEx(key, "pv")[0])
                if version and version != "0.0.0.0":
                    return True
        except OSError:
            continue
    return False


def build_app_mode_command(browser_exe: str, url: str) -> list[str]:
    """Return argv for opening ``url`` in a standalone chromeless app window."""
    return [browser_exe, f"--app={url}"]


class DesktopWindowController:
    """Manages MediaKing's dedicated desktop UI window with close-to-tray support."""

    def __init__(
        self,
        url: str,
        *,
        title: str = "MediaKing · 本地相册搜索",
        resident_getter: Callable[[], bool] = lambda: False,
        notify_minimized: Callable[[str], None] | None = None,
        on_closed_exit: Callable[[], None] | None = None,
        ui_mode: str = "auto",
        storage_dir: Path | None = None,
    ):
        self.url = url
        self.title = title
        self._resident_getter = resident_getter
        self._notify_minimized = notify_minimized
        self._on_closed_exit = on_closed_exit
        mode = str(ui_mode or "auto").strip().lower()
        self.ui_mode = mode if mode in ("auto", "window", "browser") else "auto"
        self._storage_dir = storage_dir
        self._window = None
        self.allow_close = False
        self._notified_minimize = False

    @staticmethod
    def pywebview_available() -> bool:
        try:
            import webview  # noqa: F401

            return True
        except Exception:
            return False

    def can_run_native_window(self) -> bool:
        return self.ui_mode in ("auto", "window") and webview2_available() and self.pywebview_available()

    def _on_closing(self) -> bool:
        """Intercept window close: hide to tray while resident mode is active."""
        if not self.allow_close and self._resident_getter():
            if self._window is not None:
                try:
                    self._window.hide()
                except Exception:
                    pass
            if not self._notified_minimize and self._notify_minimized is not None:
                self._notified_minimize = True
                try:
                    self._notify_minimized("MediaKing 已隐藏到系统托盘，后台索引与手机访问继续运行。")
                except Exception:
                    pass
            return False
        if not self._resident_getter() and self._on_closed_exit is not None:
            threading.Timer(0.1, self._on_closed_exit).start()
        return True

    def open_or_focus(self) -> str:
        """Show the native window if active, else launch a chromeless app window or browser."""
        if self._window is not None:
            try:
                self._window.show()
            except Exception:
                pass
            try:
                self._window.restore()
            except Exception:
                pass
            return "pywebview"
        if self.ui_mode in ("auto", "window"):
            exe = find_app_mode_browser()
            if exe:
                try:
                    subprocess.Popen(build_app_mode_command(exe, self.url))
                    return "app_browser"
                except Exception:
                    pass
        webbrowser.open(self.url)
        return "browser"

    def window_failed(self) -> None:
        """The native window could not start: open the UI in Edge / Chrome or the default browser."""
        self._window = None
        self.open_or_focus()

    def request_close(self) -> None:
        """Allow the native window to exit and destroy it (used on explicit app quit)."""
        self.allow_close = True
        if self._window is not None:
            win = self._window
            self._window = None
            try:
                win.destroy()
            except Exception:
                pass

    def choose_save_path(self, folder: str, name: str, file_type: str) -> str | None:
        """Native "save as" dialog of the app window; ``None`` when cancelled."""
        window = self._window
        if window is None:
            from .service import ServiceError

            raise ServiceError("no_window", "应用窗口没有打开", 409)
        import webview

        kind = webview.FileDialog.SAVE if hasattr(webview, "FileDialog") else webview.SAVE_DIALOG
        chosen = window.create_file_dialog(kind, directory=folder, save_filename=name, file_types=(file_type,))
        if isinstance(chosen, (tuple, list)):       # pywebview 6 returns a tuple, 5 a string
            chosen = chosen[0] if chosen else None
        return chosen or None

    def run_main_loop(self) -> None:
        """Create the native pywebview window and enter its GUI loop on the main thread."""
        import webview

        webview.settings["ALLOW_DOWNLOADS"] = True      # originals of files no browser can show
        self._window = webview.create_window(
            self.title,
            f"{self.url.rstrip('/')}/?app=window",      # the page saves exports through choose_save_path
            width=1280,
            height=860,
            min_size=(900, 620),
            text_select=True,
        )
        self._window.events.closing += self._on_closing
        self._window.events.loaded += lambda: print("[window] page loaded", flush=True)
        # Keep UI preferences between runs instead of pywebview's default private session.
        options = {}
        if self._storage_dir is not None:
            options = {"private_mode": False, "storage_path": str(self._storage_dir)}
        webview.start(**options)
