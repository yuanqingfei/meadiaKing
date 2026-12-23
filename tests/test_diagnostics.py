from __future__ import annotations

import threading
import urllib.request

import pytest

from mediaking import config, diagnostics
from mediaking.db import DB
from mediaking.server import create_server
from mediaking.service import MediaService

R = diagnostics.Redactor

LEAKS = [
    r"  ! skip C:\Users\张三\照片 2020\小明 生日.CR3: cannot decode",
    r"  ! skip D:\Tom's trip\a b.jpg: [Errno 2] No such file or directory: 'D:\\Tom\\a b.jpg'",
    r"PIL.UnidentifiedImageError: cannot identify image file 'C:\\Users\\张三\\小明 生日.heic'",
    r"Command '['C:\\Program Files\\ffmpeg.exe', '-i', 'E:\\小明\\v.mp4']' returned non-zero exit status 1",
    r"  ! scan: [WinError 53] 找不到网络路径。: '\\\\nas\\家庭相册\\小明'",
    r"  ! skip \\nas\家庭相册\小明.jpg: timed out",
    r"  ! retained 5 unseen records under D:\家庭相册\小明",
    "  ! skip /home/zhangsan/家庭相册/小明 生日.jpg: broken",
    r"[desktop] MediaKing starting; home=C:\Users\张三\小明; db=C:\Users\张三\小明\index.db",
    r"cannot move D:\小明 生日\a.jpg to E:\家庭相册\小明.jpg",
    r"\\nas\小明\a.jpg -> D:/家庭相册/小明 生日",
    "FileNotFoundError: 小明.jpg",
    "局域网 / Tailscale 可访问：http://192.168.1.23:8765/",
    "user 张三 / zhangsan",
]


@pytest.mark.parametrize("line", LEAKS)
def test_names_and_places_are_hidden(line):
    out = R(["张三", "zhangsan"])(line)
    for secret in ("小明", "张三", "zhangsan", "家庭相册", "Tom", "生日", "a b", "192.168", "nas"):
        assert secret not in out, out


def test_what_helps_to_find_the_problem_stays():
    r = R(["张三"])
    assert r(LEAKS[0]) == "  ! skip <文件1.cr3>: cannot decode"
    assert r(LEAKS[0]).count("<文件1.cr3>") == 1                     # same file, same number
    assert "exit status 1" in r(LEAKS[3]) and ".mp4>" in r(LEAKS[3])
    trace = r'  File "C:\Users\张三\app\mediaking\indexer.py", line 42, in store'
    assert r(trace) == r'  File "mediaking\indexer.py", line 42, in store'
    for plain in ("  photos 32/600  (12s)", "MediaKing 本地应用：http://127.0.0.1:8765/", "[model] loading OFA-Sys/chinese-clip-vit-base-patch16 (x)…"):
        assert r(plain) == plain


def test_report_from_the_real_server(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HOME", tmp_path)
    monkeypatch.setattr(diagnostics, "_user_words", lambda: ["张三"])
    folder = r"D:\家庭相册"
    (tmp_path / "mediaking.log").write_text(
        "\n".join([rf"  ! skip {folder}\小明{i}.cr3: bad header" for i in range(3)] + ["last line"]), encoding="utf-8")
    db = DB(tmp_path / "index.db")
    mid = db.upsert_media(dict(path=folder + r"\小明.jpg", kind="photo", mtime=1, size=1, taken_at="2024-01-01T10:00:00",
                               is_screen=1, lat=30.12345, lon=120.5), [])
    db.conn.execute("INSERT INTO ocr_text(media_id,text) VALUES(?,?)", (mid, "机密合同"))
    db.set_kv("indexed_folders", f'["{folder}"]'.replace("\\", "\\\\"))
    db.conn.close()
    service = MediaService(tmp_path / "index.db")
    server = create_server(service=service, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_address[1]}/api/diagnostics.txt") as resp:
            assert resp.headers["Content-Disposition"].startswith("attachment")
            text = resp.read().decode("utf-8-sig")
    finally:
        server.shutdown()
        server.server_close()
    assert "读取失败：" not in text, text
    assert ".jpg：1（其中隔离为截图/文档 1）" in text
    assert "3 次 .cr3（索引）：bad header" in text
    assert "last line" in text
    for secret in ("小明", "家庭相册", "机密合同", "30.12", str(tmp_path)):
        assert secret not in text
