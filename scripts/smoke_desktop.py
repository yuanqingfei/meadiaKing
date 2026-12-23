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


def request(path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data, {"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=10) as resp:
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
            assert took < 10, "quitting is too slow"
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
