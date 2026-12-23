"""Windowed desktop launcher for the packaged (PyInstaller) MediaKing app.

The packaged distribution runs the local Web App in a native launcher: it prefers port
8765 (falling back to a free loopback port if busy), opens the default browser, and stores
data in the platform user-data directory. No console window is shown; logs go to
``<home>/mediaking.log``. Passing CLI arguments (e.g. ``MediaKing.exe serve --host 0.0.0.0
--password ...``) delegates directly to ``mediaking.cli.main`` using the bundled assets.

Preferred slim ONNX layout next to the executable::

    models/onnx/{image_fp16.onnx,text_fp16.onnx,vocab.txt,preprocessor_config.json,config.json}
    data/cities15000.txt

Legacy PyTorch layout (still supported)::

    models/chinese-clip-vit-base-patch16/{config.json,preprocessor_config.json,vocab.txt,pytorch_model.bin}
    data/cities15000.txt

If those assets are absent (development / smaller build), the normal model download and
GeoNames download paths are used instead.
"""
from __future__ import annotations

import os
import shutil
import socket
import sys
import traceback
from pathlib import Path

APP_NAME = "MediaKing"
PREFERRED_PORT = 8765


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


def _attach_console_or_log(log_path: Path) -> None:
    """When a windowed exe is invoked with CLI args, attach to the parent console if present."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    if sys.platform == "win32":
        try:
            import ctypes

            if ctypes.windll.kernel32.AttachConsole(-1):
                if sys.stdout is None:
                    sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
                if sys.stderr is None:
                    sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1)
                return
        except Exception:
            pass
    _redirect_streams(log_path)


def _pick_desktop_port(host: str, preferred: int = PREFERRED_PORT) -> int:
    """Return ``preferred`` (8765) if bindable without reuse, otherwise 0 (OS-chosen)."""
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    family = socket.AF_INET6 if ":" in probe_host else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((probe_host, preferred))
            return preferred
    except OSError:
        return 0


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
    onnx_dir = app_dir / "models" / "onnx"
    if (onnx_dir / "image_fp16.onnx").is_file() or (onnx_dir / "image_fp32.onnx").is_file():
        variant = "fp16" if (onnx_dir / "image_fp16.onnx").is_file() else "fp32"
        os.environ.setdefault("MEDIAKING_BACKEND", "onnx")
        os.environ.setdefault("MEDIAKING_ONNX_DIR", str(onnx_dir))
        os.environ.setdefault("MEDIAKING_ONNX_VARIANT", variant)
        for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
            os.environ.setdefault(key, "1")
    else:
        model_dir = app_dir / "models" / "chinese-clip-vit-base-patch16"
        if model_dir.is_dir():
            os.environ.setdefault("MEDIAKING_MODEL", str(model_dir))
            for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
                os.environ.setdefault(key, "1")

    face_dir = app_dir / "models" / "face"
    if face_dir.is_dir():
        os.environ.setdefault("MEDIAKING_FACE_DIR", str(face_dir))

    # GeoNames cities15000 is tiny; ship it so the first search never needs the network.
    geo_src = app_dir / "data" / "cities15000.txt"
    geo_dst = data_home / "data" / "cities15000.txt"
    if geo_src.is_file() and not geo_dst.exists():
        geo_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(geo_src, geo_dst)


def main(argv: list[str] | None = None) -> int:
    args_list = list(sys.argv[1:] if argv is None else argv)
    app_dir = _app_dir()
    data_home = Path(os.environ.get("MEDIAKING_HOME") or _default_data_home()).expanduser()
    data_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MEDIAKING_HOME", str(data_home))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    background = False
    if args_list == ["--background"]:
        background = True
        args_list = []

    if args_list:
        _attach_console_or_log(data_home / "mediaking.log")
        _prepare_bundled_assets(app_dir, data_home)
        from mediaking.cli import main as cli_main

        cli_main(args_list)
        return 0

    _redirect_streams(data_home / "mediaking.log")
    try:
        from mediaking.tray import SingleInstanceFile

        # Never run two servers on one index, also not when autostart fires twice.
        if SingleInstanceFile.try_wake_existing(data_home, open_ui=not background):
            print("[desktop] MediaKing is already running", flush=True)
            return 0
        _prepare_bundled_assets(app_dir, data_home)
        from mediaking import config  # imported after env vars are set

        print(f"[desktop] MediaKing starting; home={config.HOME}; db={config.DEFAULT_DB}", flush=True)
        print(
            f"[desktop] backend={config.EMBED_BACKEND}; "
            f"onnx_dir={config.ONNX_DIR}; variant={config.ONNX_VARIANT}",
            flush=True,
        )
        if os.environ.get("MEDIAKING_MODEL"):
            print(f"[desktop] model={os.environ['MEDIAKING_MODEL']}", flush=True)
        from mediaking.app_window import load_server_config
        from mediaking.server import serve_app

        saved_cfg = load_server_config(data_home)
        if "MEDIAKING_HOST" in os.environ:
            bind_host = config.BIND_HOST
        else:
            bind_host = "0.0.0.0" if (saved_cfg["remote_enabled"] and saved_cfg["password"]) else "127.0.0.1"
        if "MEDIAKING_PASSWORD" in os.environ:
            bind_password = config.ACCESS_PASSWORD or None
        else:
            bind_password = saved_cfg["password"] if (bind_host != "127.0.0.1" and saved_cfg["password"]) else None

        # MEDIAKING_DESKTOP_PORT / MEDIAKING_NO_BROWSER exist for automated smoke tests.
        if "MEDIAKING_DESKTOP_PORT" in os.environ:
            try:
                port = int(os.environ["MEDIAKING_DESKTOP_PORT"])
            except ValueError:
                port = 0
        else:
            port = _pick_desktop_port(bind_host, saved_cfg.get("port") or PREFERRED_PORT)
        open_browser = (not background) and os.environ.get("MEDIAKING_NO_BROWSER") != "1"
        use_tray = os.environ.get("MEDIAKING_NO_TRAY") != "1"
        ui_mode = os.environ.get("MEDIAKING_UI_MODE", "auto")
        auto_mins = config.AUTO_INDEX_MINUTES if "MEDIAKING_AUTO_INDEX_MINUTES" in os.environ else None
        serve_app(
            db_path=None, port=port, open_browser=open_browser,
            host=bind_host, password=bind_password,
            allow_no_auth=config.ALLOW_NO_AUTH, auto_index_minutes=auto_mins,
            tray=use_tray, ui_mode=ui_mode,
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
