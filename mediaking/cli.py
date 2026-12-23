"""Command-line interface.

  mediaking index ~/Pictures
  mediaking search "三年前在杭州吃火锅的照片" --html out.html
  mediaking memories --html memories.html
  mediaking recap --year 2024 -o recap_2024.mp4
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from . import config


def _db(args):
    from .db import DB
    return DB(Path(args.db).expanduser())


def cmd_snapshot(args):
    from .db import copy_index
    source, dest = Path(args.db), Path(args.file)
    if args.restore:
        source, dest = dest, source
    copy_index(source, dest)
    print(f"Verified index: {dest.expanduser()}")


def cmd_index(args):
    from .indexer import index_folder
    db = _db(args)
    for folder in args.folders:
        print(f"[index] {folder}")
        stats = index_folder(Path(folder), db, model_name=args.model, allow_large_prune=args.allow_large_prune)
        print("[index] " + ", ".join(f"{k}={v}" for k, v in stats.items()))


def _now(args):
    return datetime.fromisoformat(args.now) if getattr(args, "now", None) else None


def cmd_search(args):
    from .search import Library
    lib = Library(_db(args))
    if not lib.media:
        sys.exit("Index is empty. Run `mediaking index <folder>` first.")
    queries = [args.query] if args.query else None
    if queries is None:  # interactive REPL: model stays loaded between queries
        print("输入查询（空行退出）")
        while True:
            try:
                q = input("🔎 ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                break
            _run_search(lib, q, args)
        return
    for q in queries:
        _run_search(lib, q, args)


def _run_search(lib, text, args):
    from .search import search_confidence

    q, hits = lib.search(text, top_k=args.top, min_score=args.min_score, now=_now(args))
    print("解析: " + (" | ".join(q.explain) or "(无)"))
    confidence = search_confidence(q, hits)
    if not hits:
        print("  没有找到匹配的照片或视频")
    elif confidence and confidence["level"] == "low":
        print("  ⚠ " + confidence["message"])
    for h in hits:
        r = h.rec
        when = r["taken_at"].strftime("%Y-%m-%d %H:%M") if r["taken_at"] else "?"
        score = f"{h.score:.3f}" if h.score is not None else "  -  "
        extra = f" @{h.best_t:.0f}s" if r["kind"] == "video" and h.best_t is not None else ""
        print(f"  {score}  {when}  {(r['city'] or '-'):<6}  {r['kind']:<5}  {r['path']}{extra}")
    if args.html:
        from .report import search_html
        Path(args.html).write_text(search_html(q, hits), encoding="utf-8")
        print(f"→ {args.html}")


def cmd_memories(args):
    from .memories import Memories
    from .search import Library
    lib = Library(_db(args))
    mem = Memories(lib, gap_hours=args.gap_hours)
    print(f"常住地（推断）: {mem.home}   事件: {len(mem.events)}   旅行: {len(mem.trips)}")
    years = [args.year] if args.year else mem.years()
    for y in years:
        st = mem.year_story(y)
        print(f"\n== {y} ==  照片 {st.photos} · 视频 {st.videos} · 城市 {len(st.cities)} · 旅行 {len(st.trips)}")
        if st.top_labels:
            print("   主题: " + "、".join(f"{l}×{n}" for l, n in st.top_labels))
        for t in st.trips:
            print(f"   ✈ {t.title}  ({t.count} 个文件)  " + " → ".join(e.label for e in t.events))
        for e in st.events:
            print(f"     · {e.title}  [{len(e.items)}]  封面: {Path(e.cover['path']).name}")
    otd = mem.on_this_day(_now(args))
    if otd:
        print("\n那年今日: " + "；".join(f"{a}年前 {len(v)} 个" for a, v in otd))
    if args.html:
        from .report import memories_html
        Path(args.html).write_text(memories_html(mem, years, otd), encoding="utf-8")
        print(f"→ {args.html}")


def cmd_search_text(args):
    from .engine import MediaEngine

    hits = MediaEngine(Path(args.db).expanduser()).search_text(args.query, top_k=args.top)
    if not hits:
        print("没有找到图片文字匹配（OCR 是否已建立？运行一次 index 即可补上）")
    for h in hits:
        when = (h.get("taken_at") or "?").replace("T", " ")[:16]
        fuzzy = "  [近似匹配]" if h.get("match_type") == "fuzzy" else ""
        print(f"  {when}  {(h.get('city') or '-'):<6}  {h['name']}  ×{h['match_count']}{fuzzy}")
        print("    " + h["snippet"])


def cmd_faces(args):
    from .people import PeopleStore

    store = PeopleStore(Path(args.db).expanduser())
    store.enable()

    def show(event):
        if event.get("done") and (event["done"] % 50 == 0 or event["done"] == event.get("total")):
            label = "下载人脸模型" if event["stage"] == "face_model" else "识别人物"
            print(f"  {label} {event['done']}/{event['total']}", flush=True)

    r = store.scan(progress=show)
    print(f"处理 {r['processed']} 个文件，找到 {r['faces']} 张人脸，共 {r['people']} 个人物；"
          "请在网页的「人物」里命名。")


def cmd_recap(args):
    from .memories import Memories
    from .recap import render_recap
    from .search import Library
    lib = Library(_db(args))
    mem = Memories(lib)
    year = args.year or max(mem.years())
    out = Path(args.output or f"recap_{year}.mp4")
    render_recap(mem, year, out, seconds=args.seconds, max_photos=args.max_photos)
    print(f"→ {out}")


def cmd_stats(args):
    db = _db(args)
    c = db.conn
    visible = "COALESCE(is_screen, 0)=0"
    n = c.execute(f"SELECT kind, COUNT(*) FROM media WHERE {visible} GROUP BY kind").fetchall()
    geo = c.execute(f"SELECT COUNT(*) FROM media WHERE lat IS NOT NULL AND {visible}").fetchone()[0]
    rng = c.execute(f"SELECT MIN(taken_at), MAX(taken_at) FROM media WHERE {visible}").fetchone()
    cities = c.execute(f"SELECT city, COUNT(*) n FROM media WHERE city IS NOT NULL AND {visible} GROUP BY city ORDER BY n DESC LIMIT 10").fetchall()
    excluded = c.execute("SELECT COUNT(*) FROM media WHERE COALESCE(is_screen, 0)=1").fetchone()[0]
    print(f"db: {db.path}\nmodel: {db.get_kv('model')}")
    print("items: " + ", ".join(f"{k}={v}" for k, v in n) + f"   geotagged={geo}   excluded_screen={excluded}")
    print(f"range: {rng[0]} → {rng[1]}")
    print("cities: " + ", ".join(f"{a}({b})" for a, b in cities))


def cmd_serve(args):
    from .server import serve_app
    try:
        open_ui = bool(args.open or args.window or args.browser)
        if args.browser:
            ui_mode = "browser"
        elif args.window:
            ui_mode = "window"
        else:
            ui_mode = "browser"
        serve_app(
            db_path=args.db, port=args.port, open_browser=open_ui,
            host=args.host, password=args.password, allow_no_auth=args.allow_no_auth,
            auto_index_minutes=args.auto_index_minutes, tray=args.tray, ui_mode=ui_mode,
        )
    except ValueError as exc:
        sys.exit(str(exc))
    except OSError as exc:
        sys.exit(f"无法启动本地应用（端口 {args.port} 可能已被占用）: {exc}")


def main(argv=None):
    # Redirected Windows streams can default to a code page that cannot print
    # Chinese progress messages or media paths. Respect explicit user encodings.
    if sys.platform == "win32":
        import os
        if not os.environ.get("PYTHONIOENCODING"):
            for stream in (sys.stdout, sys.stderr):
                if hasattr(stream, "reconfigure") and not stream.isatty():
                    stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="mediaking", description="本地私有的照片/视频 AI 搜索与回忆整理")
    p.add_argument("--db", default=str(config.DEFAULT_DB), help="index file (default: %(default)s)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("index", help="index one or more folders (incremental)")
    s.add_argument("folders", nargs="+")
    s.add_argument("--model", default=config.MODEL_NAME)
    s.add_argument("--allow-large-prune", action="store_true",
                   help="allow bulk removal of missing index entries after a complete scan")
    s.set_defaults(func=cmd_index)

    for name in ("backup", "restore"):
        s = sub.add_parser(name, help=f"{name} index to a new file (never overwrites)")
        s.add_argument("file", help="backup file")
        s.set_defaults(func=cmd_snapshot, restore=name == "restore")

    s = sub.add_parser("search", help="natural-language search; omit query for interactive mode")
    s.add_argument("query", nargs="?")
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--min-score", type=float, default=None)
    s.add_argument("--html", help="write an HTML result page")
    s.add_argument("--now", help="pretend current time (ISO), for relative dates in tests")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("faces", help="find and group people locally (then name them in the web UI)")
    s.set_defaults(func=cmd_faces)

    s = sub.add_parser("search-text", help="search OCR text found in screen/document photos")
    s.add_argument("query")
    s.add_argument("--top", type=int, default=20)
    s.set_defaults(func=cmd_search_text)

    s = sub.add_parser("memories", help="events, trips and yearly stories")
    s.add_argument("--year", type=int)
    s.add_argument("--gap-hours", type=float, default=4.0)
    s.add_argument("--html")
    s.add_argument("--now")
    s.set_defaults(func=cmd_memories)

    s = sub.add_parser("recap", help="render an annual recap video")
    s.add_argument("--year", type=int)
    s.add_argument("-o", "--output")
    s.add_argument("--seconds", type=float, default=3.0)
    s.add_argument("--max-photos", type=int, default=40)
    s.set_defaults(func=cmd_recap)

    s = sub.add_parser("stats", help="index statistics")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("serve", help="start the Web App (loopback only by default)")
    s.add_argument("--host", default=config.BIND_HOST,
                   help="bind address (default: %(default)s; use 0.0.0.0 or a Tailscale IP for phone access)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--password", default=config.ACCESS_PASSWORD or None,
                   help="access password (required for non-loopback bind unless --allow-no-auth)")
    s.add_argument("--allow-no-auth", action="store_true", default=config.ALLOW_NO_AUTH,
                   help="allow binding a non-loopback address without a password")
    s.add_argument("--auto-index-minutes", type=int, default=None,
                   help="periodically scan indexed folders every N minutes (0 disables)")
    s.add_argument("--open", action="store_true", help="open the local URL in the default browser")
    s.add_argument("--window", action="store_true", help="open in a standalone desktop software window instead of a browser tab")
    s.add_argument("--browser", action="store_true", help="open in the default web browser")
    s.add_argument("--tray", action="store_true", help="run with a background resident system tray icon")
    s.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
