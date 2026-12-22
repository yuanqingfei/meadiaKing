"""Exercise the FFmpeg JPEG encoder with limited-range video."""
import io
import subprocess

import pytest
from PIL import Image

from mediaking import config
from mediaking.indexer import extract_frames
from mediaking.metadata import find_ffmpeg
from mediaking.report import thumb_jpeg


@pytest.mark.parametrize("duration, expected", [(0.25, 1), (6, 2)])
def test_limited_range_sampling_and_thumbnail(tmp_path, monkeypatch, duration, expected):
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable")
    monkeypatch.setattr(config, "VIDEO_MIN_INTERVAL", 3)
    monkeypatch.setattr(config, "VIDEO_MAX_FRAMES", 24)
    path = tmp_path / "limited range.mp4"
    subprocess.run([
        ffmpeg, "-v", "error", "-f", "lavfi", "-i",
        f"testsrc2=size=160x90:rate=8:duration={duration}",
        "-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-color_range", "tv", str(path),
    ], check=True, timeout=30)
    frames = extract_frames(path, duration)
    assert [t for t, _ in frames] == [i * 3 for i in range(expected)]
    for t, frame in frames:
        assert frame.size == (448, 252)
        data = thumb_jpeg({"kind": "video", "path": str(path)}, t, size=160)
        with Image.open(io.BytesIO(data)) as thumb:
            assert thumb.size == (160, 90)
            assert any(low != high for low, high in thumb.getextrema())
