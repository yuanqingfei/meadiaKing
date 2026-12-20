#!/usr/bin/env python3
"""Build the double-click MediaKing desktop distribution with PyInstaller.

Run on the target OS (PyInstaller does not cross-compile):

    python scripts/build_desktop.py                 # bundle Chinese-CLIP + GeoNames by default
    python scripts/build_desktop.py --no-model      # smaller zip; model downloads on first run
    python scripts/build_desktop.py --no-zip        # leave only the unpacked directory

Output:
    dist/MediaKing-win-x64.zip       Windows x64 (folder inside, MediaKing.exe at its root)
    dist/MediaKing-mac-x86_64.zip    Intel macOS (.app + README inside)
    dist/MediaKing-mac-arm64.zip     Apple Silicon macOS
"""
from __future__ import annotations

import argparse
import io
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENTRY = ROOT / "scripts" / "desktop_entry.py"
ASSETS = ROOT / "build_assets"
DIST = ROOT / "dist"
APP_NAME = "MediaKing"
MODEL_REPO = "OFA-Sys/chinese-clip-vit-base-patch16"
MODEL_FILES = ("config.json", "preprocessor_config.json", "vocab.txt", "pytorch_model.bin")
MODEL_SUBDIR = Path("models") / "chinese-clip-vit-base-patch16"
GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"


def platform_tag() -> str:
    if sys.platform == "win32":
        os_name = "win"
    elif sys.platform == "darwin":
        os_name = "mac"
    else:
        os_name = sys.platform
    machine = platform.machine().lower()
    if machine in ("amd64", "x86_64"):
        arch = "x64" if os_name == "win" else "x86_64"
    elif machine in ("arm64", "aarch64"):
        arch = "arm64"
    else:
        arch = machine
    return f"{os_name}-{arch}"


def run(cmd: list[str], **kwargs) -> None:
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT), **kwargs)


def _copy_if_needed(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copy2(src, dst)


def prepare_model() -> None:
    """Download (or reuse HF cache) the exact snapshot files and keep one copy in build_assets."""
    dest = ASSETS / MODEL_SUBDIR
    if all((dest / name).is_file() and (dest / name).stat().st_size > 0 for name in MODEL_FILES):
        print(f"[assets] model already prepared: {dest}")
        return
    from huggingface_hub import snapshot_download

    src = Path(snapshot_download(repo_id=MODEL_REPO, allow_patterns=list(MODEL_FILES)))
    for name in MODEL_FILES:
        source = src / name
        if not source.is_file():
            raise SystemExit(f"模型文件缺失: {source}")
        _copy_if_needed(source, dest / name)
    size = sum((dest / name).stat().st_size for name in MODEL_FILES)
    print(f"[assets] model -> {dest}  ({size / 1024**2:.0f} MB)")


def prepare_geonames() -> None:
    dest = ASSETS / "data" / "cities15000.txt"
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        print(f"[assets] GeoNames already prepared: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Prefer an already-downloaded copy from the normal MediaKing data dir.
    try:
        from mediaking import config

        local = config.DATA_DIR / "cities15000.txt"
        if local.is_file():
            shutil.copy2(local, dest)
            print(f"[assets] GeoNames <- {local}")
            return
    except Exception:
        pass
    print("[assets] downloading GeoNames cities15000 ...", flush=True)
    req = urllib.request.Request(GEONAMES_URL, headers={"User-Agent": "mediaking-build/0.1"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        raw = zf.read("cities15000.txt")
    with open(dest, "wb") as f:
        f.write(raw)
    print(f"[assets] GeoNames -> {dest}")


def pyinstaller(no_model: bool) -> Path:
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", APP_NAME,
        "--specpath", str(ROOT / "build"),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'mediaking' / 'web'}{os.pathsep}mediaking/web",
        "--collect-all", "imageio_ffmpeg",
        "--collect-all", "pillow_heif",
        "--collect-all", "kernels",
        "--collect-submodules", "transformers.models.chinese_clip",
        str(ENTRY),
    ]
    run(cmd)
    app_dir = DIST / f"{APP_NAME}.app"
    folder = DIST / APP_NAME
    if sys.platform == "darwin" and app_dir.is_dir():
        return app_dir
    if folder.is_dir():
        return folder
    raise SystemExit(f"PyInstaller 输出未找到: {DIST / APP_NAME}")


def write_readme(stage: Path) -> None:
    is_mac = sys.platform == "darwin"
    if is_mac:
        text = """MediaKing 试用版（Intel Mac / macOS x86_64）

启动
1. 解压整个压缩包，得到 MediaKing.app 和这份说明。
2. 第一次启动：右键点击 MediaKing.app → 「打开」→ 在弹窗里再点「打开」。
   （未签名的试用版会被 Gatekeeper 拦截；也可以在 系统设置 → 隐私与安全性 里点「仍要打开」。）
3. 浏览器会自动打开本机页面（地址是 127.0.0.1 的某个端口，不需要联网）。
4. 在页面右上角「相册与索引」里填写本机照片文件夹，开始建立索引。
5. 退出：点页面右上角的「退出」。

数据位置
~/Library/Application Support/MediaKing/
  index.db     索引数据库（可以删除后重建，不会动原照片）
  mediaking.log 启动日志（出问题先看这里）

说明
- 照片不会上传，也不会被复制；索引只读取原始文件夹。
- 本包已内置 Chinese-CLIP 模型（约 0.75 GB）和离线地名库，可断网使用；内置 ffmpeg 用于视频。
- 首次索引 500 张照片在本机 CPU 上大约需要几分钟（后台进度可见）。
- 已知问题：年度回忆/人脸尚未接入界面；屏幕翻拍照片可能影响事件标签；
  “低置信度”是提示而不是绝对可靠的无答案判断；Android 视频的时区换算仍可能偏差。
"""
    else:
        text = """MediaKing 试用版（Windows x64）

启动
1. 解压整个压缩包到任意文件夹（不要只拖出 MediaKing.exe，_internal 文件夹必须一起保留）。
2. 双击 MediaKing.exe。几秒后会打开默认浏览器。
3. 如果 Windows SmartScreen 弹出提示：点「更多信息」→「仍要运行」。
4. 在页面右上角「相册与索引」里填写本机照片文件夹，开始建立索引。
5. 退出：点页面右上角的「退出」。

数据位置
%LOCALAPPDATA%\\MediaKing\\
  index.db      索引数据库（可以删除后重建，不会动原照片）
  mediaking.log  启动日志（出问题先看这里）

说明
- 照片不会上传，也不会被复制；索引只读取原始文件夹。
- 本包已内置 Chinese-CLIP 模型（约 0.75 GB）和离线地名库，可断网使用；内置 ffmpeg 用于视频。
- 首次索引 500 张照片在本机 CPU 上大约需要几分钟（后台进度可见）。
- 已知问题：年度回忆/人脸尚未接入界面；屏幕翻拍照片可能影响事件标签；
  “低置信度”是提示而不是绝对可靠的无答案判断；Android 视频的时区换算仍可能偏差。
"""
    (stage / "使用说明.txt").write_text(text, encoding="utf-8")


def make_zip(stage: Path) -> Path:
    zip_path = DIST / f"{stage.name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    if sys.platform == "darwin":
        # ditto preserves symlinks and executable bits inside .app bundles.
        run(["ditto", "-c", "-k", "--keepParent", str(stage), str(zip_path)])
    else:
        shutil.make_archive(str(DIST / stage.name), "zip", root_dir=str(DIST), base_dir=stage.name)
    print(f"[done] {zip_path}  ({zip_path.stat().st_size / 1024**2:.0f} MB)")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-model", action="store_true", help="不内置模型（首次启动下载）")
    parser.add_argument("--no-data", action="store_true", help="不内置离线地名库")
    parser.add_argument("--no-zip", action="store_true", help="只生成 dist 目录，不压缩")
    args = parser.parse_args()

    tag = platform_tag()
    if sys.platform not in ("win32", "darwin"):
        print("提示：这个脚本只用于 Windows / macOS 桌面版。", file=sys.stderr)
    print(f"[build] platform={tag}  python={sys.version.split()[0]}")
    if not args.no_model:
        prepare_model()
    if not args.no_data:
        prepare_geonames()

    artifact = pyinstaller(args.no_model)
    exe_dir = artifact / "Contents" / "MacOS" if artifact.suffix == ".app" else artifact
    if not args.no_model:
        _copy_tree(ASSETS / MODEL_SUBDIR, exe_dir / MODEL_SUBDIR)
    if not args.no_data:
        _copy_if_needed(ASSETS / "data" / "cities15000.txt", exe_dir / "data" / "cities15000.txt")

    stage = DIST / f"{APP_NAME}-{tag}"
    if stage.exists():
        shutil.rmtree(stage)
    if artifact.suffix == ".app":
        stage.mkdir(parents=True, exist_ok=True)
        shutil.move(str(artifact), str(stage / artifact.name))
        readme_dir = stage
    else:
        shutil.move(str(artifact), str(stage))
        readme_dir = stage
    write_readme(readme_dir)
    if not args.no_zip:
        make_zip(stage)
    else:
        print(f"[done] {stage}")
    return 0


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"[assets] copied model into {dst}")


if __name__ == "__main__":
    raise SystemExit(main())
