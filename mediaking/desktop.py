"""Windowed desktop launcher for the packaged (PyInstaller) MediaKing app.

The packaged distribution is deliberately just the local Web App in a native launcher:
it picks a free loopback port, opens the default browser, and stores data in the platform
user-data directory. No console window is shown; logs go to ``<home>/mediaking.log``.

Bundled layout next to the executable::

    models/chinese-clip-vit-base-patch16/{config.json,preprocessor_config.json,vocab.txt,pytorch_model.bin}
    data/cities15000.txt

If those assets are absent (development / smaller build), the normal model download and
GeoNames download paths are used instead.
"""
from __future__ import annotations

import os
import shutil
import sys
import traceback
from pathlib import Path

APP_NAME = "MediaKing"


def _app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def _default_data_home() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    xdg = os.environ.get("XDG_DATA_HOME")
    return (Path(xdg) if xdg else Path.home() / ".local" / "share") / "mediaking"


def _redirect_streams(log_path: Path):
    """With PyInstaller --windowed sys.stdout/stderr are None; send output to a log file."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = log
        sys.stderr = log
        return log
    except Exception:
        try:
            devnull = open(os.devnull, "w", encoding="utf-8")
            sys.stdout = sys.stderr = devnull
        except Exception:
            pass
        return None


def _show_error(message: str, title: str = "MediaKing 启动失败"):
    """Best-effort native error dialog; the log file is the fallback."""
    try:
        if sys.platform == "win32":
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)
        elif sys.platform == "darwin":
            import subprocess

            text = message.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            subprocess.run(
                ["osascript", "-e",
                 f'display dialog "{text}" with title "{title}" buttons {{"好"}} '
                 'default button "好" with icon stop'],
                check=False, capture_output=True,
            )
    except Exception:
        pass


def _prepare_bundled_assets(app_dir: Path, data_home: Path) -> None:
    model_dir = app_dir / "models" / "chinese-clip-vit-base-patch16"
    if model_dir.is_dir():
        os.environ.setdefault("MEDIAKING_MODEL", str(model_dir))
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ.setdefault(key, "1")

    # GeoNames cities15000 is tiny; ship it so the first search never needs the network.
    geo_src = app_dir / "data" / "cities15000.txt"
    geo_dst = data_home / "data" / "cities15000.txt"
    if geo_src.is_file() and not geo_dst.exists():
        geo_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(geo_src, geo_dst)


def main() -> int:
    app_dir = _app_dir()
    data_home = Path(os.environ.get("MEDIAKING_HOME") or _default_data_home()).expanduser()
    data_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MEDIAKING_HOME", str(data_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    _redirect_streams(data_home / "mediaking.log")
    try:
        _prepare_bundled_assets(app_dir, data_home)
        from mediaking import config  # imported after env vars are set

        print(f"[desktop] MediaKing starting; home={config.HOME}; db={config.DEFAULT_DB}", flush=True)
        if os.environ.get("MEDIAKING_MODEL"):
            print(f"[desktop] model={os.environ['MEDIAKING_MODEL']}", flush=True)
        from mediaking.server import serve_app

        # MEDIAKING_DESKTOP_PORT / MEDIAKING_NO_BROWSER exist for automated smoke tests.
        try:
            port = int(os.environ.get("MEDIAKING_DESKTOP_PORT", "0"))
        except ValueError:
            port = 0
        open_browser = os.environ.get("MEDIAKING_NO_BROWSER") != "1"
        auto_mins = config.AUTO_INDEX_MINUTES if "MEDIAKING_AUTO_INDEX_MINUTES" in os.environ else None
        serve_app(
            db_path=None, port=port, open_browser=open_browser,
            host=config.BIND_HOST, password=config.ACCESS_PASSWORD or None,
            allow_no_auth=config.ALLOW_NO_AUTH, auto_index_minutes=auto_mins,
        )
        return 0
    except KeyboardInterrupt:
        return 0
    except SystemExit:
        raise
    except BaseException as exc:  # keep the windowed app from dying silently
        traceback.print_exc()
        try:
            sys.stderr.flush()
        except Exception:
            pass
        _show_error(f"MediaKing 未能启动：\n{type(exc).__name__}: {exc}\n\n日志：{data_home / 'mediaking.log'}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
