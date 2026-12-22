"""Tests for pure-Python ChineseClipProcessor, weight-only FP16 ONNX export, and desktop launcher."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mediaking import desktop
from mediaking.clip_processor import ChineseClipProcessor
from mediaking.screen import NEGATIVE_PROMPTS, POSITIVE_PROMPTS

ROOT = Path(__file__).resolve().parent.parent


def _cached_clip_snapshot() -> Path | None:
    hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--OFA-Sys--chinese-clip-vit-base-patch16" / "snapshots"
    if not hub.is_dir():
        return None
    for snap in sorted(hub.iterdir(), reverse=True):
        if (snap / "vocab.txt").is_file() and (snap / "preprocessor_config.json").is_file():
            return snap
    return None


def test_clip_processor_matches_transformers():
    snap = _cached_clip_snapshot()
    if snap is None:
        pytest.skip("Chinese-CLIP snapshot not cached locally")
    transformers = pytest.importorskip("transformers")

    hf_proc = transformers.AutoProcessor.from_pretrained(str(snap))
    our_proc = ChineseClipProcessor.from_dir(snap)

    rng = np.random.default_rng(7)
    imgs = [
        Image.fromarray(rng.integers(0, 256, (300, 400, 3), dtype=np.uint8)),
        Image.fromarray(rng.integers(0, 256, (400, 250), dtype=np.uint8), mode="L"),
        Image.fromarray(rng.integers(0, 256, (128, 128, 4), dtype=np.uint8), mode="RGBA"),
    ]
    hf_pix = hf_proc(images=imgs, return_tensors="np")["pixel_values"].astype(np.float32)
    our_pix = our_proc(images=imgs, return_tensors="np")["pixel_values"]
    assert our_pix.shape == hf_pix.shape
    assert our_pix.dtype == np.float32
    assert float(np.max(np.abs(hf_pix - our_pix))) < 1e-6

    queries = [
        "三年前在杭州吃火锅的照片",
        "2024年夏天去Sanya海边冲浪、看日落！",
        "Café résumé naïve 123-456_789 (test)",
        "😊 生日快乐 Happy Birthday!!",
        "   ",
        "A" * 120 + " 中文测试",
        *POSITIVE_PROMPTS,
        *NEGATIVE_PROMPTS,
    ]
    hf_tok = hf_proc(text=queries, padding=True, truncation=True, max_length=512, return_tensors="np")
    our_tok = our_proc(text=queries, padding=True, truncation=True, max_length=512, return_tensors="np")
    assert np.array_equal(hf_tok["input_ids"], our_tok["input_ids"])
    assert np.array_equal(hf_tok["attention_mask"], our_tok["attention_mask"])


def test_convert_onnx_weights_to_fp16_preserves_outputs(tmp_path: Path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    sys.path.insert(0, str(ROOT / "scripts"))
    from export_onnx import convert_onnx_weights_to_fp16

    rng = np.random.default_rng(11)
    w = rng.normal(0, 0.2, size=(64, 64)).astype(np.float32)
    b = rng.normal(0, 0.05, size=(64,)).astype(np.float32)

    x_info = helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 64])
    y_info = helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 64])
    w_init = numpy_helper.from_array(w, name="W")
    b_init = numpy_helper.from_array(b, name="B")
    nodes = [
        helper.make_node("MatMul", ["x", "W"], ["mm"]),
        helper.make_node("Add", ["mm", "B"], ["y"]),
    ]
    graph = helper.make_graph(nodes, "tiny", [x_info], [y_info], [w_init, b_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    src = tmp_path / "fp32.onnx"
    dst = tmp_path / "fp16.onnx"
    onnx.save(model, str(src))

    info = convert_onnx_weights_to_fp16(src, dst, min_elements=1024)
    assert info["converted"] == 1  # W (4096 elems) converted, B (64 elems) kept in FP32
    assert info["kept"] == 1

    loaded = onnx.load(str(dst))
    dtypes = {init.name: init.data_type for init in loaded.graph.initializer}
    assert dtypes["W__fp16"] == TensorProto.FLOAT16
    assert dtypes["B"] == TensorProto.FLOAT

    x = rng.normal(0, 1.0, size=(5, 64)).astype(np.float32)
    y32 = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    y16 = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    cos = np.sum(y32 * y16, axis=-1) / (np.linalg.norm(y32, axis=-1) * np.linalg.norm(y16, axis=-1))
    assert float(np.min(cos)) > 0.99999


def test_desktop_prepare_bundled_assets_onnx_and_cli(tmp_path: Path, monkeypatch):
    app_dir = tmp_path / "app"
    onnx_dir = app_dir / "models" / "onnx"
    onnx_dir.mkdir(parents=True)
    (onnx_dir / "image_fp16.onnx").write_bytes(b"img")
    (onnx_dir / "text_fp16.onnx").write_bytes(b"txt")
    data_dir = app_dir / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "cities15000.txt").write_text("sample", encoding="utf-8")

    data_home = tmp_path / "home"
    data_home.mkdir()
    for k in ("MEDIAKING_BACKEND", "MEDIAKING_ONNX_DIR", "MEDIAKING_ONNX_VARIANT", "MEDIAKING_MODEL",
              "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
        monkeypatch.delenv(k, raising=False)

    desktop._prepare_bundled_assets(app_dir, data_home)
    assert os.environ["MEDIAKING_BACKEND"] == "onnx"
    assert os.environ["MEDIAKING_ONNX_DIR"] == str(onnx_dir)
    assert os.environ["MEDIAKING_ONNX_VARIANT"] == "fp16"
    assert "MEDIAKING_MODEL" not in os.environ
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert (data_home / "data" / "cities15000.txt").is_file()

    # CLI passthrough mode should run stats cleanly without starting the HTTP server.
    cli_db = tmp_path / "cli.db"
    monkeypatch.setenv("MEDIAKING_HOME", str(data_home))
    assert desktop.main(["--db", str(cli_db), "stats"]) == 0
    assert cli_db.is_file()


def test_desktop_pick_port_falls_back_when_busy():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]
        assert desktop._pick_desktop_port("127.0.0.1", busy_port) == 0

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]
    assert desktop._pick_desktop_port("127.0.0.1", free_port) == free_port
