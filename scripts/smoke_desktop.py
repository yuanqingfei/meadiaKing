#!/usr/bin/env python3
"""Start the real desktop app (window + tray), check it, close it. Used by CI on Windows.

    python scripts/smoke_desktop.py                       # from source
    python scripts/smoke_desktop.py dist/.../MediaKing.exe
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

PORT = 18766
BASE = f"http://127.0.0.1:{PORT}"


def request(path: str, body: dict | None = None, timeout: float = 10) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait(what: str, check, proc, seconds: int = 90):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"app exited with code {proc.returncode} while waiting for {what}")
        try:
            result = check()
            if result:
                return result
        except OSError:
            pass
        time.sleep(0.5)
    raise TimeoutError(what)


def check_export(home: Path) -> None:
    """Save through the native dialog into another folder, then open that folder."""
    import ctypes
    import threading
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, ctypes.c_wchar_p]
    user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    proto = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def children(parent):
        found = []
        callback = proto(lambda h, _: found.append(h) or True)
        (user32.EnumChildWindows(parent, callback, 0) if parent else user32.EnumWindows(callback, 0))
        return found

    def class_name(h):
        buf = ctypes.create_unicode_buffer(64)
        user32.GetClassNameW(h, buf, 64)
        return buf.value

    folder = home / "导出 位置"
    folder.mkdir()
    target = folder / "我的 表格.xlsx"
    result = {}

    def call():
        try:
            result["value"] = request("/api/export/save", {"what": "places", "located": False}, timeout=60)
        except Exception as exc:  # noqa: BLE001
            result["error"] = getattr(exc, "read", lambda: repr(exc))()

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    deadline = time.time() + 40
    done = False
    while thread.is_alive() and time.time() < deadline:
        time.sleep(1)
        for dialog in children(None):
            if done or class_name(dialog) != "#32770" or not user32.IsWindowVisible(dialog):
                continue
            edits = [h for h in children(dialog) if class_name(h) == "Edit" and user32.GetDlgCtrlID(h) == 1001]
            print("dialog edits:", [(class_name(h), user32.GetDlgCtrlID(h)) for h in children(dialog) if "Edit" in class_name(h)])
            if edits:
                time.sleep(2)                                               # let it fill in its own name first
                user32.PostMessageW(edits[0], 0x00B1, 0, -1)                # select all, then type like a user
                for char in str(target):
                    user32.PostMessageW(edits[0], 0x0102, ord(char), 0)
                time.sleep(1)
                buf = ctypes.create_unicode_buffer(512)
                user32.SendMessageW(edits[0], 0x000D, 512, buf)
                print("typed:", buf.value)
                user32.PostMessageW(dialog, 0x0111, 1, 0)                   # Save
                done = True
    thread.join(5)
    print("export:", result)
    assert result.get("value", {}).get("saved") and target.stat().st_size > 1000, result
    assert os.path.samefile(result["value"]["folder"], folder), result
    request("/api/export/reveal", {})
    script = ("[Console]::OutputEncoding=[Text.Encoding]::UTF8;"
              "(New-Object -ComObject Shell.Application).Windows() | % { $_.Document.Folder.Self.Path }")
    for _ in range(20):
        time.sleep(1)
        opened = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True).stdout
        if folder.name in opened.decode("utf-8", errors="replace"):
            print("explorer opened:", opened.decode("utf-8").split())
            return
    raise AssertionError(f"Explorer did not open {folder}: {opened!r}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    command = [str(Path(sys.argv[1]).resolve())] if len(sys.argv) > 1 else [sys.executable, "-m", "mediaking.desktop"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
        env = {**os.environ, "MEDIAKING_HOME": home, "MEDIAKING_DESKTOP_PORT": str(PORT),
               "MEDIAKING_UI_MODE": "window", "PYTHONUTF8": "1"}
        for key in ("MEDIAKING_NO_BROWSER", "MEDIAKING_NO_TRAY"):
            env.pop(key, None)
        log = Path(home) / "mediaking.log"

        def text() -> str:
            return log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""

        proc = subprocess.Popen(command, env=env)
        try:
            health = wait("server", lambda: request("/api/health"), proc)
            wait("window", lambda: "[window] page loaded" in text(), proc)
            assert health["resident"], f"tray icon did not start: {health}"
            # A second launch must wake the first instance and leave, not start another server.
            second = subprocess.run(command, env=env, timeout=90)
            assert second.returncode == 0 and "already running" in text()
            assert proc.poll() is None
            if os.environ.get("SMOKE_SCREENSHOT"):
                from PIL import ImageGrab

                time.sleep(2)
                ImageGrab.grab().save(os.environ["SMOKE_SCREENSHOT"])
            check_export(Path(home))
            with urllib.request.urlopen(BASE + "/api/diagnostics.txt", timeout=30) as resp:
                report = resp.read().decode("utf-8-sig")
            print("=== diagnostics ===\n" + report)
            assert health["version"] in report and "这部分读取失败" not in report
            assert home not in report and Path(home).name not in report, "diagnostics leak a folder name"
            started = time.time()
            request("/api/shutdown", {})
            assert proc.wait(timeout=30) == 0
            took = time.time() - started
            print(f"quit took {took:.1f}s")
            assert took < 2, "quitting is too slow"
            print("Desktop smoke test PASSED: window, tray, single instance, clean exit")
            return 0
        except BaseException:
            print("=== mediaking.log ===\n" + text())
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=15)


if __name__ == "__main__":
    raise SystemExit(main())
