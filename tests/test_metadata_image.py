"""Image decoding: JPEG draft scaling keeps orientation and is visually equivalent."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

from mediaking.metadata import load_image


def test_load_image_jpeg_draft_respects_exif_orientation(tmp_path):
    size = (2000, 1500)
    gradient = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    gradient[..., 0] = np.linspace(0, 255, size[0], dtype=np.uint8)[None, :]
    gradient[..., 1] = np.linspace(0, 255, size[1], dtype=np.uint8)[:, None]
    gradient[..., 2] = 120
    image = Image.fromarray(gradient, "RGB")
    exif = Image.Exif()
    exif[0x0112] = 6  # EXIF Orientation: Rotate 90 CW
    path = tmp_path / "rotated.jpg"
    image.save(path, quality=92, exif=exif)

    loaded = load_image(path, 512)
    with Image.open(path) as original:
        expected = ImageOps.exif_transpose(original).convert("RGB")
        expected.thumbnail((512, 512))
        expected = expected.copy()

    assert loaded.size == expected.size == (384, 512)
    diff = np.abs(np.asarray(loaded, dtype=np.int16) - np.asarray(expected, dtype=np.int16))
    assert diff.mean() < 2.0
    # Draft scaling should have decoded this 2000px JPEG well below full resolution.
    with Image.open(path) as original:
        original.draft("RGB", (512, 512))
        original.load()
        assert original.size[0] <= 1024
