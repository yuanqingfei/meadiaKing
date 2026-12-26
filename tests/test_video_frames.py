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


@pytest.mark.parametrize("gop, fallback", [(8, False), (120, True)])
def test_index_keyframes_or_sparse_fallback(tmp_path, monkeypatch, gop, fallback):
    from mediaking import indexer

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("FFmpeg unavailable")
    path = tmp_path / "clip.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=160x90:rate=8:duration=9",
                    "-c:v", "mpeg4", "-g", str(gop), str(path)], check=True, timeout=30)
    calls = []
    monkeypatch.setattr(indexer, "extract_frames", lambda *a: calls.append(a) or [])
    frames = indexer._index_frames(path, 9)
    assert bool(calls) == fallback
    if not fallback:
        assert [t for t, _ in frames] == [0, 3, 6]


def test_prefetch_keeps_order_and_bounds_read_ahead():
    import threading
    from mediaking.indexer import _prefetch

    second = threading.Event()
    seen = []

    def read(n):
        seen.append(n)
        if n == 1:
            second.set()
            raise ValueError("bad file")
        return n

    it = _prefetch([[0], [1], [2]], read, lambda _: True, lambda: None)
    assert next(it)[1][0][1] == 0
    assert second.wait(2) and seen == [0, 1]
    assert isinstance(next(it)[1][0][2], ValueError)
    assert next(it)[1][0][1] == 2
    it.close()
