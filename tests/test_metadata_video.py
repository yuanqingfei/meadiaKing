"""Video probing without a system ffprobe, plus ffmpeg discovery overrides."""
from __future__ import annotations

import pytest

from mediaking.metadata import (
    MediaMeta, _apply_video_probe, _parse_ffmpeg_probe, find_ffmpeg, find_ffprobe,
    video_capabilities,
)

SAMPLE = """Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'clip.mp4':
  Metadata:
    major_brand     : mp42
    creation_time   : 2017-04-12T17:45:11.000000Z
    location        : +45.9391-066.6134/
    location-eng    : +45.9391-066.6134/
  Duration: 00:00:31.93, start: 0.000000, bitrate: 17282 kb/s
  Stream #0:0[0x1](eng): Video: h264 (High) (avc1 / 0x31637661), yuv420p(progressive), 1920x1080, 17022 kb/s, 30.03 fps
    Metadata:
      creation_time   : 2017-04-12T17:45:47.000000Z
      handler_name    : VideoHandle
  Stream #0:1[0x2](eng): Audio: aac (LC), 48000 Hz, stereo, fltp, 256 kb/s
At least one output file must be specified
"""


def test_parse_ffmpeg_probe_extracts_duration_size_tags():
    info = _parse_ffmpeg_probe(SAMPLE)
    assert info["duration"] == pytest.approx(31.93)
    assert (info["width"], info["height"]) == (1920, 1080)
    assert info["tags"]["creation_time"] == "2017-04-12T17:45:11.000000Z"
    assert info["tags"]["location"] == "+45.9391-066.6134/"
    # format-level metadata must win over the per-stream creation_time
    assert "17:45:11" in info["tags"]["creation_time"]


def test_apply_video_probe_gives_time_and_location():
    meta = _apply_video_probe(MediaMeta(), _parse_ffmpeg_probe(SAMPLE))
    assert meta.duration == pytest.approx(31.93)
    assert (meta.width, meta.height) == (1920, 1080)
    assert meta.taken_at is not None
    assert meta.time_source == "video"
    assert meta.lat == pytest.approx(45.9391)
    assert meta.lon == pytest.approx(-66.6134)


def test_env_overrides_are_used(monkeypatch, tmp_path):
    fake_ffmpeg = tmp_path / "ffmpeg.exe"
    fake_ffmpeg.write_bytes(b"")
    monkeypatch.setenv("MEDIAKING_FFMPEG", str(fake_ffmpeg))
    monkeypatch.delenv("MEDIAKING_FFPROBE", raising=False)
    find_ffmpeg.cache_clear()
    find_ffprobe.cache_clear()
    try:
        assert find_ffmpeg() == str(fake_ffmpeg)
        caps = video_capabilities()
        assert caps["video_ready"] is True
        assert caps["ffmpeg_path"] == str(fake_ffmpeg)
    finally:
        find_ffmpeg.cache_clear()
        find_ffprobe.cache_clear()


def test_video_capabilities_shape():
    find_ffmpeg.cache_clear()
    find_ffprobe.cache_clear()
    caps = video_capabilities()
    assert set(caps) == {"video_ready", "ffmpeg", "ffprobe", "ffmpeg_path", "ffprobe_path"}
    assert caps["video_ready"] == bool(caps["ffmpeg"])
