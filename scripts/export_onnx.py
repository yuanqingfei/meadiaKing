#!/usr/bin/env python3
"""Export Chinese-CLIP's image/text towers to ONNX (fp32 + optional dynamic INT8).

Requires:  pip install -e ".[onnx]"   (onnxruntime + onnx; torch/transformers already deps)

Example:
    python scripts/export_onnx.py
    python scripts/export_onnx.py --outdir ~/.mediaking/models/onnx --no-quantize

Then enable the backend for a NEW/rebuilt index:
    MEDIAKING_BACKEND=onnx MEDIAKING_ONNX_VARIANT=int8 mediaking --db new.db index <folder>

The exported graphs match mediaking.embed.Embedder: image tower takes ``pixel_values``,
text tower takes ``input_ids`` / ``attention_mask`` / ``token_type_ids``; outputs are the
512-d embeddings before L2 normalisation (the runtime normalises them).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    from mediaking import config

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=config.MODEL_NAME)
    parser.add_argument("--outdir", default=str(config.ONNX_DIR))
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args(argv)

    import torch
    from mediaking.embed import Embedder

    outdir = Path(args.outdir).expanduser()
    outdir.mkdir(parents=True, exist_ok=True)
    e = Embedder(args.model, device="cpu")
    model = e.model.eval()

    class ImageTower(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            return self.m.get_image_features(pixel_values=pixel_values).pooler_output

    class TextTower(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.m.get_text_features(
                input_ids=input_ids, attention_mask=attention_mask,
                token_type_ids=token_type_ids).pooler_output

    # A real photo is not required; a small PIL image is enough for tracing.
    from PIL import Image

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
        print(f"  {name}: {(outdir / name).stat().st_size / 1024**2:.1f} MB")

    if not args.no_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for tower in ("image", "text"):
            t0 = time.time()
            src = outdir / f"{tower}_fp32.onnx"
            dst = outdir / f"{tower}_int8.onnx"
            quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8, per_channel=True)
            print(f"[onnx] {dst.name}: {(dst.stat().st_size / 1024**2):.1f} MB ({time.time() - t0:.1f}s)",
                  flush=True)
    print(f"[onnx] wrote to {outdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
