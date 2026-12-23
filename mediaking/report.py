"""Self-contained HTML reports (thumbnails embedded as base64, nothing leaves the machine)."""
from __future__ import annotations

import base64
import html
import io
import subprocess
import tempfile
from pathlib import Path

from PIL import Image

from .metadata import find_ffmpeg, jpeg_frame_filter, load_image
from .proc import HIDDEN

CSS = """
:root{--bg:#0f1115;--card:#181b22;--muted:#8b93a7;--fg:#e8ebf2;--acc:#f5b041}
*{box-sizing:border-box}body{margin:0;font-family:-apple-system,"PingFang SC","Noto Sans CJK SC","Microsoft YaHei",sans-serif;background:var(--bg);color:var(--fg)}
header{padding:28px 32px 8px}h1{margin:0 0 6px;font-size:26px}h2{margin:36px 0 12px;font-size:22px}h3{margin:18px 0 8px;font-size:16px}
.muted{color:var(--muted);font-size:13px}main{padding:0 32px 48px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.chip{background:#232838;border:1px solid #2f3650;border-radius:999px;padding:4px 12px;font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:14px}
.card{background:var(--card);border-radius:12px;overflow:hidden;border:1px solid #232838}
.card img{width:100%;height:160px;object-fit:cover;display:block}.card .meta{padding:8px 10px;font-size:12px;line-height:1.6}
.badge{display:inline-block;background:var(--acc);color:#000;border-radius:4px;padding:0 6px;font-size:11px;margin-right:4px}
.stat{display:inline-block;margin-right:22px}.stat b{font-size:22px;color:var(--acc)}
.trip{background:var(--card);border-radius:14px;padding:14px 16px;margin:12px 0;border:1px solid #232838}
.strip{display:flex;gap:6px;overflow-x:auto}.strip img{height:110px;border-radius:8px}
a{color:inherit;text-decoration:none}
"""


def thumb_jpeg(rec: dict, t: float | None = None, size: int = 360) -> bytes:
    """Return an upright JPEG thumbnail as bytes (shared by HTML reports and the local app)."""
    try:
        if rec["kind"] == "video":
            with tempfile.TemporaryDirectory() as td:
                out = Path(td) / "f.jpg"
                ffmpeg = find_ffmpeg()
                if not ffmpeg:
                    raise RuntimeError("未找到 ffmpeg，无法生成视频缩略图")
                subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t or 0:.2f}", "-i", rec["path"],
                                "-vf", jpeg_frame_filter(size), "-frames:v", "1", str(out)],
                               check=True, timeout=30, stdin=subprocess.DEVNULL, **HIDDEN)
                im = load_image(out, size)
        else:
            im = load_image(Path(rec["path"]), size)
    except Exception:
        im = Image.new("RGB", (size, size * 3 // 4), (40, 44, 56))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85 if size >= 1024 else 78)
    return buf.getvalue()


# Formats every current browser shows by itself; anything else is converted for viewing.
BROWSER_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif"}


def view_jpeg(path: Path) -> bytes:
    """Full-size JPEG of a RAW / HEIC / TIFF photo, for looking at the original in a browser."""
    im = load_image(path, 20_000)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def thumb_b64(rec: dict, t: float | None = None, size: int = 360) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(thumb_jpeg(rec, t, size)).decode()


def _card(rec: dict, extra: str = "", t: float | None = None) -> str:
    when = rec["taken_at"].strftime("%Y-%m-%d %H:%M") if rec["taken_at"] else "?"
    where = html.escape(rec.get("city") or "无定位")
    badge = '<span class="badge">视频</span>' if rec["kind"] == "video" else ""
    uri = Path(rec["path"]).as_uri()
    return (f'<div class="card"><a href="{uri}"><img src="{thumb_b64(rec, t)}" loading="lazy"></a>'
            f'<div class="meta">{badge}{when} · {where}<br><span class="muted">{html.escape(Path(rec["path"]).name)}'
            f'</span>{extra}</div></div>')


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="zh"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{CSS}</style>'
            f'</head><body>{body}</body></html>')


def search_html(query, hits) -> str:
    chips = "".join(f'<span class="chip">{html.escape(e)}</span>' for e in query.explain) or '<span class="chip">无过滤条件</span>'
    cards = []
    for h in hits:
        extra = ""
        if h.score is not None:
            extra = f'<br><span class="muted">相似度 {h.score:.3f}'
            if h.rec["kind"] == "video" and h.best_t is not None:
                extra += f" · 最佳片段 {h.best_t:.0f}s"
            extra += "</span>"
        cards.append(_card(h.rec, extra, h.best_t))
    body = (f'<header><h1>“{html.escape(query.raw)}”</h1><div class="muted">共 {len(hits)} 个结果 · 全部在本机完成</div>'
            f'<div class="chips">{chips}</div></header><main><div class="grid">{"".join(cards) or "没有找到匹配的照片或视频"}</div></main>')
    return _page(f"搜索: {query.raw}", body)


def memories_html(mem, years: list[int] | None = None, on_this_day=None) -> str:
    parts = [f'<header><h1>我的回忆</h1><div class="muted">常住地（推断）：{html.escape(mem.home or "未知")} · '
             f'{len(mem.events)} 个事件 · {len(mem.trips)} 次旅行 · 全部在本机生成</div></header><main>']
    if on_this_day:
        parts.append("<h2>那年今日</h2>")
        for ago, items in on_this_day:
            parts.append(f"<h3>{ago} 年前</h3><div class='grid'>{''.join(_card(m) for m in items[:8])}</div>")
    for y in years or mem.years():
        st = mem.year_story(y)
        cities = "、".join(f"{c}" for c, _ in st.cities[:6]) or "—"
        labels = "".join(f'<span class="chip">{html.escape(l)} ×{n}</span>' for l, n in st.top_labels)
        parts.append(
            f"<h2>{y} 年</h2><div><span class='stat'><b>{st.photos}</b> 张照片</span>"
            f"<span class='stat'><b>{st.videos}</b> 段视频</span><span class='stat'><b>{len(st.trips)}</b> 次旅行</span>"
            f"<span class='stat'><b>{len(st.cities)}</b> 座城市</span></div>"
            f"<div class='muted'>足迹：{html.escape(cities)}</div><div class='chips'>{labels}</div>")
        for trip in st.trips:
            imgs = "".join(f'<img src="{thumb_b64(p, size=240)}">' for e in trip.events for p in e.picks[:3])
            evs = " → ".join(html.escape(e.label) for e in trip.events)
            parts.append(f"<div class='trip'><h3>✈️ {html.escape(trip.title)}</h3>"
                         f"<div class='muted'>{trip.count} 个文件 · {evs}</div><div class='strip'>{imgs}</div></div>")
        home_events = [e for e in st.events if not any(e in t.events for t in st.trips)]
        if home_events:
            parts.append("<h3>日常片段</h3><div class='grid'>")
            for e in home_events:
                parts.append(_card(e.cover, f"<br><b>{html.escape(e.label)}</b> · {len(e.items)} 个文件"))
            parts.append("</div>")
    parts.append("</main>")
    return _page("我的回忆", "".join(parts))
