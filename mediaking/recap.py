"""Annual recap video: best shots of the year, title cards per trip, Ken Burns + cross-fades.

Rendering is done frame-by-frame in Python and piped into ffmpeg — no cloud, no templates.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .memories import Memories
from .metadata import find_ffmpeg, load_image
from .proc import HIDDEN

W, H, FPS = 1280, 720, 24
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "C:/Windows/Fonts/msyh.ttc",
]


def _font(size: int):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _fit(im: Image.Image, scale: float = 1.12) -> Image.Image:
    """Photo centred on a blurred copy of itself, rendered slightly larger for zooming."""
    cw, ch = int(W * scale), int(H * scale)
    bg = im.copy()
    r = max(cw / bg.width, ch / bg.height)
    bg = bg.resize((int(bg.width * r) + 1, int(bg.height * r) + 1)).filter(ImageFilter.GaussianBlur(30))
    bg = bg.crop(((bg.width - cw) // 2, (bg.height - ch) // 2, (bg.width - cw) // 2 + cw, (bg.height - ch) // 2 + ch))
    bg = Image.blend(bg, Image.new("RGB", bg.size, (0, 0, 0)), 0.35)
    r = min(cw / im.width, ch / im.height)
    fg = im.resize((int(im.width * r), int(im.height * r)), Image.LANCZOS)
    bg.paste(fg, ((cw - fg.width) // 2, (ch - fg.height) // 2))
    return bg


def _caption(canvas: Image.Image, text: str):
    d = ImageDraw.Draw(canvas)
    f = _font(28)
    # Safe area: the centre W×H region is visible in every Ken Burns frame.
    mx, my = (canvas.width - W) // 2, (canvas.height - H) // 2
    x, y = mx + 40, canvas.height - my - 70
    d.text((x + 2, y + 2), text, font=f, fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=(255, 255, 255))


def _title_card(title: str, subtitle: str = "", scale: float = 1.12) -> Image.Image:
    cw, ch = int(W * scale), int(H * scale)
    im = Image.new("RGB", (cw, ch), (15, 17, 21))
    d = ImageDraw.Draw(im)
    f1, f2 = _font(64), _font(30)
    tw = d.textlength(title, font=f1)
    d.text(((cw - tw) / 2, ch / 2 - 70), title, font=f1, fill=(245, 176, 65))
    if subtitle:
        sw = d.textlength(subtitle, font=f2)
        d.text(((cw - sw) / 2, ch / 2 + 20), subtitle, font=f2, fill=(220, 224, 235))
    return im


def _slides_for_year(mem: Memories, year: int, max_photos: int):
    st = mem.year_story(year)
    cities = "、".join(c for c, _ in st.cities[:4])
    slides = [(_title_card(f"{year} 年度回忆", f"{st.photos} 张照片 · {st.videos} 段视频 · {len(st.cities)} 座城市"), None)]
    per_event = max(1, max_photos // max(1, len(st.events)))
    trip_of = {id(e): t for t in st.trips for e in t.events}
    announced = set()
    budget = max_photos
    for ev in st.events:
        trip = trip_of.get(id(ev))
        if trip and id(trip) not in announced:
            announced.add(id(trip))
            slides.append((_title_card("、".join(trip.cities[:2]), trip.title.split(" · ", 1)[1]), None))
        for rec in ev.picks[:min(3, per_event)]:
            if budget <= 0:
                break
            if rec["kind"] == "video":
                continue  # stills only in this prototype
            try:
                canvas = _fit(load_image(Path(rec["path"]), 1600))
            except Exception:
                continue
            _caption(canvas, f"{rec['taken_at']:%Y.%m.%d} · {rec.get('city') or ''} · {ev.label}")
            slides.append((canvas, rec))
            budget -= 1
    slides.append((_title_card("感谢这一年", cities), None))
    return slides


def render_recap(mem: Memories, year: int, out: Path, seconds: float = 3.0, fade: float = 0.6,
                 max_photos: int = 40) -> Path:
    slides = _slides_for_year(mem, year, max_photos)
    n_hold = int(seconds * FPS)
    n_fade = int(fade * FPS)
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg：年度视频渲染需要 FFmpeg，或安装 imageio-ffmpeg")
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE, **HIDDEN,
    )

    def frame(canvas: Image.Image, k: int, n: int, zoom_in: bool) -> np.ndarray:
        # Ken Burns: crop window shrinks (zoom in) or grows (zoom out) over the slide.
        p = k / max(1, n - 1)
        z = p if zoom_in else 1 - p
        cw, ch = canvas.size
        w = cw - (cw - W) * z
        h = min(w * H / W, ch)
        x0, y0 = max(0.0, (cw - w) / 2), max(0.0, (ch - h) / 2)
        return np.asarray(canvas.resize((W, H), Image.BILINEAR, box=(x0, y0, x0 + w, y0 + h)))

    total = n_hold + n_fade
    prev_tail = None
    for i, (canvas, _) in enumerate(slides):
        frames = [frame(canvas, k, total, i % 2 == 0) for k in range(total)]
        if prev_tail is not None:
            for k in range(n_fade):
                a = (k + 1) / (n_fade + 1)
                frames[k] = (prev_tail[k] * (1 - a) + frames[k] * a).astype(np.uint8)
        body = frames[:n_hold] if i < len(slides) - 1 else frames
        for f in body:
            proc.stdin.write(f.tobytes())
        prev_tail = frames[n_hold:]
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg failed while rendering recap")
    return out
