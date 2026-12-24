#!/usr/bin/env python3
"""Build the double-click MediaKing desktop distribution with PyInstaller.

Run on the target OS (PyInstaller does not cross-compile):

    python scripts/build_desktop.py                                  # Windows defaults to slim ONNX fp16
    python scripts/build_desktop.py --backend onnx --installer       # Windows setup.exe via Inno Setup 6
    python scripts/build_desktop.py --backend torch                  # legacy PyTorch bundle
    python scripts/build_desktop.py --no-model                       # smallest build; model downloads on first run
    python scripts/build_desktop.py --no-zip                         # leave only the unpacked directory

Output:
    dist/MediaKing-<ver>-win-x64-setup.exe   Windows x64 installer (with --installer)
    dist/MediaKing-win-x64.zip               Windows x64 portable zip (without --no-zip)
    dist/MediaKing-mac-x86_64.zip            Intel macOS (.app + README inside)
    dist/MediaKing-mac-arm64.zip             Apple Silicon macOS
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENTRY = ROOT / "scripts" / "desktop_entry.py"
ASSETS = ROOT / "build_assets"
DIST = ROOT / "dist"
ISS_SCRIPT = ROOT / "packaging" / "windows" / "mediaking.iss"
APP_NAME = "MediaKing"
MODEL_REPO = "OFA-Sys/chinese-clip-vit-base-patch16"
MODEL_FILES = ("config.json", "preprocessor_config.json", "vocab.txt", "pytorch_model.bin")
MODEL_SUBDIR = Path("models") / "chinese-clip-vit-base-patch16"
ONNX_SUBDIR = Path("models") / "onnx"
FACE_SUBDIR = Path("models") / "face"
ONNX_COMMON_FILES = ("vocab.txt", "preprocessor_config.json", "config.json")
GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"

ONNX_EXCLUDES = (
    "torch",
    "torchvision",
    "torchaudio",
    "transformers",
    "tokenizers",
    "huggingface_hub",
    "safetensors",
    "kernels",
    "sympy",
    "networkx",
    "scipy",
    "onnx",
    "pytest",
    "piexif",
)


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


def _onnx_files_for_variant(variant: str) -> tuple[str, ...]:
    return (f"image_{variant}.onnx", f"text_{variant}.onnx", *ONNX_COMMON_FILES)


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


def prepare_onnx_model(variant: str) -> None:
    """Ensure ONNX model + processor assets exist in build_assets/models/onnx."""
    dest = ASSETS / ONNX_SUBDIR
    required = _onnx_files_for_variant(variant)
    if all((dest / name).is_file() and (dest / name).stat().st_size > 0 for name in required):
        size = sum((dest / name).stat().st_size for name in required)
        print(f"[assets] ONNX ({variant}) already prepared: {dest}  ({size / 1024**2:.0f} MB)")
        return
    dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "export_onnx.py"),
        "--outdir", str(dest),
        "--no-quantize",
    ]
    if variant == "fp32":
        cmd.append("--no-fp16")
    else:
        cmd.append("--drop-fp32")
    run(cmd)
    missing = [name for name in required if not (dest / name).is_file() or (dest / name).stat().st_size == 0]
    if missing:
        raise SystemExit(f"ONNX 资产缺失: {', '.join(missing)} (in {dest})")
    size = sum((dest / name).stat().st_size for name in required)
    print(f"[assets] ONNX ({variant}) -> {dest}  ({size / 1024**2:.0f} MB)")


def prepare_face_models() -> tuple[str, ...]:
    """Download (checksum-verified) YuNet / SFace once into build_assets."""
    from mediaking.faces import MODELS, download_models

    download_models(ASSETS / FACE_SUBDIR)
    print(f"[assets] face models -> {ASSETS / FACE_SUBDIR}")
    return tuple(MODELS)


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
    req = urllib.request.Request(GEONAMES_URL, headers={"User-Agent": "mediaking-build"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        raw = zf.read("cities15000.txt")
    with open(dest, "wb") as f:
        f.write(raw)
    print(f"[assets] GeoNames -> {dest}")


def pyinstaller(no_model: bool, backend: str) -> Path:
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--windowed",
        "--name", APP_NAME,
        "--specpath", str(ROOT / "build"),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'mediaking' / 'web'}{os.pathsep}mediaking/web",
        "--add-data", f"{ROOT / 'mediaking' / 'geodata'}{os.pathsep}mediaking/geodata",
        "--collect-all", "imageio_ffmpeg",
        "--collect-all", "pillow_heif",
        "--collect-all", "rawpy",
        "--collect-all", "pystray",
    ]
    import importlib.util
    for pkg in ("webview", "pythonnet", "clr_loader", "rapidocr"):
        if importlib.util.find_spec(pkg) is not None:
            cmd.extend(["--collect-all", pkg])
    cmd.extend(["--collect-all", "onnxruntime"])   # faces need it with either backend
    if importlib.util.find_spec("jieba") is not None:
        jieba_dir = Path(importlib.util.find_spec("jieba").origin).parent
        cmd.extend(["--hidden-import", "jieba", "--add-data", f"{jieba_dir / 'dict.txt'}{os.pathsep}jieba",
                    "--exclude-module", "jieba.lac_small"])
    if backend == "onnx":
        cmd.extend([
            "--hidden-import", "mediaking.embed_onnx",
            "--hidden-import", "mediaking.clip_processor",
        ])
        for mod in ONNX_EXCLUDES:
            cmd.extend(["--exclude-module", mod])
    else:
        cmd.extend([
            "--collect-all", "kernels",
            "--collect-submodules", "transformers.models.chinese_clip",
        ])
    cmd.append(str(ENTRY))
    run(cmd)
    app_dir = DIST / f"{APP_NAME}.app"
    folder = DIST / APP_NAME
    if sys.platform == "darwin" and app_dir.is_dir():
        return app_dir
    if folder.is_dir():
        return folder
    raise SystemExit(f"PyInstaller 输出未找到: {DIST / APP_NAME}")


def write_readme(stage: Path, backend: str = "onnx", onnx_variant: str = "fp16") -> None:
    from mediaking import __version__

    is_mac = sys.platform == "darwin"
    if backend == "onnx":
        if onnx_variant == "fp16":
            model_note = "本包已内置无损 FP16 权重存储 / FP32 推理的 Chinese-CLIP ONNX 模型（约 370 MB，与原 PyTorch FP32 向量一致性 0.9999997）和离线地名库，可断网使用；内置 ffmpeg 用于视频。"
        else:
            model_note = "本包已内置 FP32 Chinese-CLIP ONNX 模型和离线地名库，可断网使用；内置 ffmpeg 用于视频。"
    else:
        model_note = "本包已内置 Chinese-CLIP 模型（约 0.75 GB）和离线地名库，可断网使用；内置 ffmpeg 用于视频。"

    if is_mac:
        text = f"""MediaKing v{__version__}（Intel Mac / macOS x86_64）

启动
1. 解压整个压缩包，得到 MediaKing.app 和这份说明。
2. 第一次启动：右键点击 MediaKing.app → 「打开」→ 在弹窗里再点「打开」。
   （未签名的版本会被 Gatekeeper 拦截；也可以在 系统设置 → 隐私与安全性 里点「仍要打开」。）
3. 浏览器会自动打开本机页面（默认 http://127.0.0.1:8765/，端口被占用时自动切换）。
4. 在页面右上角「相册与索引」里填写本机照片文件夹，开始建立索引。
5. 退出：点页面右上角的「退出」。

数据位置
~/Library/Application Support/MediaKing/
  index.db      索引数据库（可以删除后重建，不会动原照片）
  mediaking.log 启动日志（出问题先看这里）

说明
- 照片不会上传，也不会被复制；索引只读取原始文件夹。
- {model_note}
- 支持自然语言搜索、分页加载更多、低相关度提示分隔线、折叠连拍与灯箱连拍胶片条。
"""
    else:
        text = f"""MediaKing v{__version__}（Windows x64）

一、启动与使用
1. 安装包版：双击桌面或开始菜单中的「MediaKing」图标。
   便携版：解压整个压缩包到任意文件夹（不要只拖出 MediaKing.exe，_internal 与 models 文件夹必须一起保留），然后双击 MediaKing.exe。
2. 几秒后会打开独立应用窗口；也可以用浏览器访问 http://127.0.0.1:8765/（若端口被占用则自动换用空闲端口）。
3. 如果 Windows SmartScreen 弹出提示：点「更多信息」→「仍要运行」。
4. 在页面右上角「相册与索引」里填写本机照片文件夹（如 D:\\照片视频），点击开始建立索引。
5. 关闭窗口只会收到系统托盘，索引继续；彻底退出：点页面右上角「退出后台」，或右键托盘图标退出。
6. 从旧版升级：直接运行新安装包，原有索引会保留。

二、手机远程访问（局域网 / Tailscale）与自动增量索引
如果希望在外面用手机浏览器看照片/视频（支持视频拖动播放、网页上传新拍照片）：
1. 安装包命令行模式（在安装目录打开 PowerShell）：
   .\\MediaKing.exe serve --host 0.0.0.0 --port 8765 --password "你的口令" --auto-index-minutes 15 --open
2. 源码 / Python 虚拟环境模式（示例）：
   .\\.venv\\Scripts\\mediaking.exe --db "$env:MEDIAKING_HOME\\index.db" serve --host 0.0.0.0 --port 8765 --password "你的口令" --auto-index-minutes 15 --open
   说明：--db 是全局参数，必须写在 serve 前面；其余参数写在 serve 后面。
   不写 --db 时默认使用 $env:MEDIAKING_HOME\\index.db（未设置环境变量时为 ~\\.mediaking\\index.db）。
   --port 默认 8765。

详细图文说明请查看项目仓库 docs/USER_GUIDE.md。

三、数据位置
%LOCALAPPDATA%\\MediaKing\\
  index.db      索引数据库（只含元数据、向量与 OCR 文字，不含原图/原视频；可随时备份）
  index.db.jobs.json  任务队列状态
  mediaking.log 启动日志（出问题先看这里）

四、说明
- 照片不会上传，也不会被复制；索引只读取原始文件夹。
- {model_note}
- 已支持：分页「加载更多」、精确匹配总数、低相关度提示分隔线、折叠连拍与灯箱连拍胶片条、后台定时自动增量索引、手机浏览器导入照片和视频。
- 人物识别：点页面右上角「人物」→「开始识别人物」，命名后可搜索「妈妈在海边」。人脸数据只存本机，可一键清除。
- 已知限制：年度回忆尚未接入 Web 界面；屏幕翻拍、截图和文档会单独存放，勾选「也搜图片文字」可搜索其中的文字；未签名安装包首次运行可能触发 SmartScreen 提示。
"""
    (stage / "使用说明.txt").write_text(text, encoding="utf-8")


def find_iscc() -> Path:
    found = shutil.which("ISCC") or shutil.which("ISCC.exe")
    if found:
        return Path(found)
    candidates = (
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise SystemExit("未找到 Inno Setup 6 (ISCC.exe)，无法生成 Windows 安装包。")


def build_windows_installer(stage: Path) -> Path:
    from mediaking import __version__

    iscc = find_iscc()
    DIST.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(iscc),
        f"/DMyAppVersion={__version__}",
        f"/DMyStageDir={stage}",
        f"/DMyDistDir={DIST}",
        str(ISS_SCRIPT),
    ]
    run(cmd)
    out = DIST / f"{APP_NAME}-{__version__}-win-x64-setup.exe"
    if not out.is_file():
        raise SystemExit(f"Inno Setup 输出未找到: {out}")
    print(f"[done] {out}  ({out.stat().st_size / 1024**2:.1f} MB)")
    return out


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
    default_backend = "onnx" if sys.platform == "win32" else "torch"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("onnx", "torch"), default=default_backend,
                        help="打包推理后端（Windows 默认 onnx）")
    parser.add_argument("--onnx-variant", choices=("fp16", "fp32"), default="fp16",
                        help="ONNX 权重变体（默认 fp16 无损权重存储 + FP32 推理）")
    parser.add_argument("--installer", action="store_true",
                        help="在 Windows 上使用 Inno Setup 6 生成 setup.exe 安装包")
    parser.add_argument("--no-model", action="store_true", help="不内置模型（首次启动下载）")
    parser.add_argument("--no-data", action="store_true", help="不内置离线地名库")
    parser.add_argument("--no-zip", action="store_true", help="只生成 dist 目录，不压缩 zip")
    args = parser.parse_args()

    tag = platform_tag()
    if sys.platform not in ("win32", "darwin"):
        print("提示：这个脚本只用于 Windows / macOS 桌面版。", file=sys.stderr)
    print(
        f"[build] platform={tag}  python={sys.version.split()[0]}  "
        f"backend={args.backend}  onnx_variant={args.onnx_variant}"
    )
    if not args.no_model:
        if args.backend == "onnx":
            prepare_onnx_model(args.onnx_variant)
        else:
            prepare_model()
        face_files = prepare_face_models()
    if not args.no_data:
        prepare_geonames()

    artifact = pyinstaller(args.no_model, args.backend)
    for unused in artifact.rglob("opencv_videoio_ffmpeg*.dll"):     # 28 MB; MediaKing has its own ffmpeg
        unused.unlink()
    exe_dir = artifact / "Contents" / "MacOS" if artifact.suffix == ".app" else artifact
    if not args.no_model:
        if args.backend == "onnx":
            _copy_selected_files(
                ASSETS / ONNX_SUBDIR,
                exe_dir / ONNX_SUBDIR,
                _onnx_files_for_variant(args.onnx_variant),
            )
        else:
            _copy_tree(ASSETS / MODEL_SUBDIR, exe_dir / MODEL_SUBDIR)
        _copy_selected_files(ASSETS / FACE_SUBDIR, exe_dir / FACE_SUBDIR, face_files)
        for lic in (ROOT / "packaging" / "licenses").glob("*.txt"):
            shutil.copy2(lic, exe_dir / FACE_SUBDIR / lic.name)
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
    write_readme(readme_dir, backend=args.backend, onnx_variant=args.onnx_variant)
    if args.installer:
        if sys.platform != "win32":
            raise SystemExit("--installer 仅支持在 Windows 上运行。")
        build_windows_installer(stage)
    if not args.no_zip:
        make_zip(stage)
    elif not args.installer:
        print(f"[done] {stage}")
    return 0


def _copy_selected_files(src: Path, dst: Path, names: tuple[str, ...]) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for name in names:
        source = src / name
        if not source.is_file():
            raise SystemExit(f"待拷贝的模型文件缺失: {source}")
        shutil.copy2(source, dst / name)
    size = sum((dst / name).stat().st_size for name in names)
    print(f"[assets] copied model files ({', '.join(names)}) into {dst}  ({size / 1024**2:.1f} MB)")


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    print(f"[assets] copied model into {dst}")


if __name__ == "__main__":
    raise SystemExit(main())
