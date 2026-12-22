#!/usr/bin/env python3
"""Export Chinese-CLIP's image/text towers to ONNX (fp32 + weight-only fp16 + optional INT8).

Requires:  pip install -e ".[onnx]"   (onnxruntime + onnx; torch/transformers already deps)

Examples:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --outdir build_assets/models/onnx --no-quantize --drop-fp32

Weight-only FP16 stores large weight tensors as FLOAT16 with Cast(to=FLOAT) nodes so all
activations, LayerNorm, Softmax, and MatMul execute in full FP32 — cutting model size roughly
in half (~753 MB -> ~370 MB) while keeping cosine similarity ~0.9999997 vs PyTorch FP32 and
full compatibility with the calibrated FP32 screen-filter thresholds.

The exported graphs match mediaking.embed.Embedder: image tower takes ``pixel_values``,
text tower takes ``input_ids`` / ``attention_mask`` / ``token_type_ids``; outputs are the
512-d embeddings before L2 normalisation (the runtime normalises them).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _unique_name(base: str, used: set[str]) -> str:
    name = base
    idx = 1
    while name in used:
        name = f"{base}_{idx}"
        idx += 1
    used.add(name)
    return name


def convert_onnx_weights_to_fp16(src_path: Path, dst_path: Path, min_elements: int = 1024) -> dict[str, int]:
    """Store large finite FP32 initializers as FP16 with Cast-to-FP32 nodes.

    All compute remains in FP32, avoiding INT8/FP16 activation drift and overflow.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(src_path))
    used_names: set[str] = set()
    for init in model.graph.initializer:
        used_names.add(init.name)
    for node in model.graph.node:
        if node.name:
            used_names.add(node.name)
        used_names.update(node.input)
        used_names.update(node.output)
    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        used_names.add(vi.name)

    new_initializers = []
    cast_nodes = []
    converted_names: set[str] = set()
    converted = 0
    kept = 0

    for init in model.graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements and np.all(np.isfinite(arr)) and float(np.max(np.abs(arr))) <= 65500.0:
                fp16_name = _unique_name(f"{init.name}__fp16", used_names)
                cast_name = _unique_name(f"{init.name}__cast_fp32", used_names)
                new_initializers.append(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
                cast_nodes.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[init.name],
                        name=cast_name,
                        to=TensorProto.FLOAT,
                    )
                )
                converted_names.add(init.name)
                converted += 1
                continue
        new_initializers.append(init)
        kept += 1

    if converted_names:
        remaining_inputs = [vi for vi in model.graph.input if vi.name not in converted_names]
        del model.graph.input[:]
        model.graph.input.extend(remaining_inputs)

    del model.graph.initializer[:]
    model.graph.initializer.extend(new_initializers)
    existing_nodes = list(model.graph.node)
    del model.graph.node[:]
    model.graph.node.extend(cast_nodes)
    model.graph.node.extend(existing_nodes)

    onnx.checker.check_model(model)
    onnx.save(model, str(dst_path))
    return {"converted": converted, "kept": kept}


def _export_processor_assets(e, outdir: Path) -> None:
    """Save config.json, preprocessor_config.json, and vocab.txt for transformers-free runtime."""
    import json

    e.model.config.to_json_file(str(outdir / "config.json"))

    preproc_path = outdir / "preprocessor_config.json"
    img_proc = getattr(e.proc, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "to_json_file"):
            img_proc.to_json_file(str(preproc_path))
        else:
            preproc_path.write_text(json.dumps(img_proc.to_dict(), indent=2), encoding="utf-8")
    if not preproc_path.is_file() or preproc_path.stat().st_size == 0:
        e.proc.save_pretrained(str(outdir))
        proc_cfg = outdir / "processor_config.json"
        if proc_cfg.is_file() and (not preproc_path.is_file() or preproc_path.stat().st_size == 0):
            parsed = json.loads(proc_cfg.read_text(encoding="utf-8"))
            if isinstance(parsed.get("image_processor"), dict):
                preproc_path.write_text(json.dumps(parsed["image_processor"], indent=2), encoding="utf-8")

    vocab_path = outdir / "vocab.txt"
    if not vocab_path.is_file() or vocab_path.stat().st_size == 0:
        tok = getattr(e.proc, "tokenizer", None)
        if tok is not None and hasattr(tok, "save_vocabulary"):
            try:
                tok.save_vocabulary(str(outdir))
            except Exception:
                pass
        if (not vocab_path.is_file() or vocab_path.stat().st_size == 0) and tok is not None:
            vocab = tok.get_vocab()
            ordered = sorted(vocab.items(), key=lambda kv: kv[1])
            with vocab_path.open("w", encoding="utf-8", newline="\n") as f:
                for token, _ in ordered:
                    f.write(f"{token}\n")

    if not vocab_path.is_file() or vocab_path.stat().st_size == 0:
        raise RuntimeError(f"未能导出 vocab.txt 到 {outdir}")
    if not preproc_path.is_file() or preproc_path.stat().st_size == 0:
        raise RuntimeError(f"未能导出 preprocessor_config.json 到 {outdir}")


def main(argv=None) -> int:
    from mediaking import config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--outdir", default=str(config.ONNX_DIR))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-fp16", action="store_true", help="skip generating weight-only fp16 ONNX files")
    parser.add_argument("--no-quantize", action="store_true", help="skip generating experimental dynamic INT8 files")
    parser.add_argument("--drop-fp32", action="store_true", help="remove intermediate fp32 ONNX files after conversion")
    args = parser.parse_args(argv)

    if args.drop_fp32 and args.no_fp16 and args.no_quantize:
        raise SystemExit("--drop-fp32 requires keeping at least one converted variant (fp16 or int8).")

    import torch
    from PIL import Image

    from mediaking.embed import Embedder, _as_tensor

    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    e = Embedder(args.model, device="cpu")
    model = e.model.eval()
    _export_processor_assets(e, outdir)
    print(f"[onnx] saved processor assets -> {outdir}", flush=True)

    class ImageTower(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return _as_tensor(self.m.get_image_features(pixel_values=pixel_values))

    class TextTower(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return _as_tensor(
                self.m.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids,
                )
            )

    dummy = Image.new("RGB", (224, 224), (128, 128, 128))
    img_in = e.proc(images=[dummy], return_tensors="pt")["pixel_values"]
    tin = e.proc(text=["坐船"], padding=True, truncation=True, return_tensors="pt")
    if "token_type_ids" not in tin:
        tin["token_type_ids"] = torch.zeros_like(tin["input_ids"])

    t0 = time.time()
    torch.onnx.export(
        ImageTower(model), (img_in,), str(outdir / "image_fp32.onnx"),
        dynamo=False, opset_version=args.opset,
        input_names=["pixel_values"], output_names=["embedding"],
        dynamic_axes={"pixel_values": {0: "batch"}, "embedding": {0: "batch"}},
    )
    print(f"[onnx] image_fp32.onnx  {time.time() - t0:.1f}s", flush=True)
    t0 = time.time()
    torch.onnx.export(
        TextTower(model), (tin["input_ids"], tin["attention_mask"], tin["token_type_ids"]),
        str(outdir / "text_fp32.onnx"), dynamo=False, opset_version=args.opset,
        input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["embedding"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "token_type_ids": {0: "batch", 1: "seq"}, "embedding": {0: "batch"}},
    )
    print(f"[onnx] text_fp32.onnx   {time.time() - t0:.1f}s", flush=True)

    for name in ("image_fp32.onnx", "text_fp32.onnx"):
        print(f"  {name}: {(outdir / name).stat().st_size / 1024**2:.1f} MB", flush=True)

    if not args.no_fp16:
        for tower in ("image", "text"):
            t0 = time.time()
            src = outdir / f"{tower}_fp32.onnx"
            dst = outdir / f"{tower}_fp16.onnx"
            info = convert_onnx_weights_to_fp16(src, dst)
            print(
                f"[onnx] {dst.name}: {dst.stat().st_size / 1024**2:.1f} MB "
                f"(converted={info['converted']}, kept_fp32={info['kept']}, {time.time() - t0:.1f}s)",
                flush=True,
            )

    if not args.no_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for tower in ("image", "text"):
            t0 = time.time()
            src = outdir / f"{tower}_fp32.onnx"
            dst = outdir / f"{tower}_int8.onnx"
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True)
            print(f"[onnx] {dst.name}: {(dst.stat().st_size / 1024**2):.1f} MB ({time.time() - t0:.1f}s)",
                  flush=True)

    if args.drop_fp32:
        for name in ("image_fp32.onnx", "text_fp32.onnx"):
            path = outdir / name
            if path.is_file():
                path.unlink()
                print(f"[onnx] removed intermediate {name}", flush=True)

    print(f"[onnx] wrote to {outdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
