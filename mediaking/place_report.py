"""Where / when / which folder: statistics, preview and Excel export of the indexed library."""
from __future__ import annotations

from collections import Counter
from pathlib import Path, PureWindowsPath

from .db import DB
from .places import SOURCE_LABELS, full_address
from .xlsx import write_xlsx

KIND = {"photo": "照片", "video": "视频"}
TIME_SOURCE = {"exif": "照片信息", "video": "视频信息", "mtime": "文件修改时间（不一定是拍摄时间）"}
REGION = {"CN": "中国", "HK": "香港", "MO": "澳门", "TW": "台湾", "US": "美国", "CA": "加拿大", "JP": "日本", "KR": "韩国",
          "TH": "泰国", "SG": "新加坡", "MY": "马来西亚", "VN": "越南", "ID": "印度尼西亚", "PH": "菲律宾", "KH": "柬埔寨",
          "LA": "老挝", "MM": "缅甸", "IN": "印度", "NP": "尼泊尔", "LK": "斯里兰卡", "MV": "马尔代夫", "AE": "阿联酋",
          "TR": "土耳其", "EG": "埃及", "ZA": "南非", "KE": "肯尼亚", "MA": "摩洛哥", "GB": "英国", "IE": "爱尔兰", "FR": "法国",
          "DE": "德国", "IT": "意大利", "ES": "西班牙", "PT": "葡萄牙", "CH": "瑞士", "AT": "奥地利", "NL": "荷兰", "BE": "比利时",
          "DK": "丹麦", "SE": "瑞典", "NO": "挪威", "FI": "芬兰", "IS": "冰岛", "GR": "希腊", "CZ": "捷克", "HU": "匈牙利",
          "PL": "波兰", "RU": "俄罗斯", "AU": "澳大利亚", "NZ": "新西兰", "MX": "墨西哥", "CU": "古巴", "BR": "巴西",
          "AR": "阿根廷", "CL": "智利", "PE": "秘鲁", "MN": "蒙古", "KZ": "哈萨克斯坦"}
WHERE = "WHERE kind IN ('photo','video') AND COALESCE(is_screen,0)=0"
HEADER = ("文件名", "文件夹", "类型", "拍摄时间", "时间来源", "国家/地区", "省", "市", "区县", "乡镇/街道", "附近村/社区",
          "完整地址", "纬度（WGS84）", "经度（WGS84）", "海拔（米）", "地址来源", "相机")
WIDTHS = (28, 46, 6, 20, 14, 10, 16, 16, 14, 18, 16, 52, 15, 15, 11, 16, 22)
GPS_HEADER = ("时间点", "纬度（WGS84）", "经度（WGS84）", "海拔（米）", "文件名", "文件夹", "时间来源")
GPS_WIDTHS = (20, 15, 15, 11, 28, 60, 34)


def _folder(path: str) -> tuple[str, str]:
    p = PureWindowsPath(path) if "\\" in path else Path(path)
    return str(p.parent), p.name


def _row(r) -> tuple:
    folder, name = _folder(r["path"])
    return (name, folder, KIND.get(r["kind"], r["kind"]), (r["taken_at"] or "").replace("T", " "),
            TIME_SOURCE.get(r["time_source"], ""), REGION.get(r["country"], r["country"]), r["province"], r["city"],
            r["district"], r["township"], r["village"], full_address(r), r["lat"], r["lon"], r["alt"],
            SOURCE_LABELS.get(r["place_source"], ""), r["camera"])


def _gps_row(r) -> tuple:
    """One GPS point: yyyymmdd:hh:mm:ss, latitude, longitude, altitude."""
    folder, name = _folder(r["path"])
    day, _, clock = (r["taken_at"] or "").partition("T")
    return (f"{day.replace('-', '')}:{clock[:8]}" if clock else "", r["lat"], r["lon"], r["alt"], name, folder,
            TIME_SOURCE.get(r["time_source"], ""))


def summary(db_path: Path, preview: int = 50) -> dict:
    db = DB(db_path)
    try:
        c = db.conn
        regions = [{"country": REGION.get(r["country"], r["country"]), "province": r["province"], "city": r["city"],
                    "district": r["district"], "count": r["n"], "near": r["place_source"] == "near"} for r in c.execute(
                        f"SELECT country,province,city,district,place_source,COUNT(*) n FROM media {WHERE} "
                        "AND city IS NOT NULL GROUP BY 1,2,3,4,5 ORDER BY n DESC")]
        months = [{"month": r[0] or "时间未知", "count": r[1]} for r in c.execute(
            f"SELECT substr(taken_at,1,7),COUNT(*) FROM media {WHERE} GROUP BY 1 ORDER BY 1 DESC")]
        folders = Counter(_folder(r[0])[0] for r in c.execute(f"SELECT path FROM media {WHERE}"))
        total, with_gps = c.execute(f"SELECT COUNT(*),COUNT(lat) FROM media {WHERE}").fetchone()
        rows = [_row(r) for r in c.execute(
            f"SELECT * FROM media {WHERE} ORDER BY city IS NULL, taken_at DESC LIMIT ?", (preview,))]
        return {"total": total, "with_gps": with_gps, "with_place": sum(r["count"] for r in regions),
                "pending": pending_count(db), "altitude_pending": altitude_pending(db), "regions": regions, "months": months,
                "folders": [{"path": p, "count": n} for p, n in folders.most_common()],
                "header": HEADER, "rows": rows}
    finally:
        db.conn.close()


def export(db_path: Path, target, *, located_only: bool = False) -> None:
    data = summary(db_path, preview=0)
    db = DB(db_path)
    try:
        where = WHERE + (" AND city IS NOT NULL" if located_only else "")
        rows = (_row(r) for r in db.conn.execute(f"SELECT * FROM media {where} ORDER BY taken_at, path"))
        write_xlsx(target, [
            ("照片清单", HEADER, WIDTHS, rows),
            ("GPS（WGS84）", GPS_HEADER, GPS_WIDTHS, (_gps_row(r) for r in db.conn.execute(
                f"SELECT * FROM media {WHERE} AND lat IS NOT NULL ORDER BY taken_at, path"))),
            ("按地区", ("国家/地区", "省", "市", "区县", "数量", "备注"), (12, 18, 18, 18, 10, 24),
             ((r["country"], r["province"], r["city"], r["district"], r["count"],
               "只知道最近的城镇" if r["near"] else "") for r in data["regions"])),
            ("时间线", ("年月", "数量"), (12, 10), ((r["month"], r["count"]) for r in reversed(data["months"]))),
            ("按文件夹", ("文件夹", "数量"), (70, 10), ((r["path"], r["count"]) for r in data["folders"])),
        ])
    finally:
        db.conn.close()


# ------------------------------------------------------------------ filling in older indexes
def pending_count(db: DB) -> int:
    return db.conn.execute(
        "SELECT COUNT(*) FROM media WHERE place_source IS NULL AND kind IN ('photo','video')").fetchone()[0]


_ALT = "FROM media WHERE alt_read IS NULL AND lat IS NOT NULL AND kind IN ('photo','video')"


def altitude_pending(db: DB) -> int:
    return db.conn.execute(f"SELECT COUNT(*) {_ALT}").fetchone()[0]


def _backfill_altitudes(db: DB, stats: dict, progress, checkpoint) -> None:
    """Older versions did not store the altitude, so files with a position are read once more."""
    from .metadata import read_image_meta, read_video_meta

    total = altitude_pending(db)
    last = done = 0
    while total:
        checkpoint()
        rows = db.conn.execute(f"SELECT id,path,kind {_ALT} AND id>? ORDER BY id LIMIT 100", (last,)).fetchall()
        if not rows:
            return
        updates = []
        try:
            for r in rows:
                checkpoint()
                path = Path(r["path"])
                last = r["id"]
                done += 1
                try:
                    path.stat()
                except OSError:
                    stats["missing"] += 1           # drive not connected: try again another time
                    continue
                try:
                    alt = (read_video_meta if r["kind"] == "video" else read_image_meta)(path).alt
                except Exception:  # noqa: BLE001 - unreadable metadata is not an error for the user
                    alt = None
                updates.append((alt, r["id"]))
                stats["altitudes"] += alt is not None
        finally:                                    # stopping keeps what was read
            with db.conn:
                db.conn.executemany("UPDATE media SET alt=?, alt_read=1 WHERE id=?", updates)
        if progress is not None:
            progress({"stage": "altitudes", "done": done, "total": max(total, done)})


_CANADA = ("FROM media WHERE place_source IN ('city','near','none') AND kind IN ('photo','video') "
           "AND lat BETWEEN ? AND ? AND lon BETWEEN ? AND ?")
CANADA_DONE = "places_canada"


def canada_pending(db: DB) -> int:
    """Files from before Canadian borders were included, labelled with the nearest town. Asked once."""
    from .places import CANADA_BOX

    if db.get_kv(CANADA_DONE):
        return 0
    return db.conn.execute(f"SELECT COUNT(*) {_CANADA}", CANADA_BOX).fetchone()[0]


def _upgrade_canada(db: DB, stats: dict, progress, checkpoint) -> None:
    """Works from the stored coordinates; photos are not opened and may be on an unplugged drive.
    A point the borders do not cover (the United States, open water) keeps the address it has."""
    from .places import CANADA_BOX, COLUMNS, get_places

    total = canada_pending(db)
    last = done = 0
    while total:
        checkpoint()
        rows = db.conn.execute(f"SELECT id,lat,lon {_CANADA} AND id>? ORDER BY id LIMIT 500", (*CANADA_BOX, last)).fetchall()
        if not rows:
            break
        last = rows[-1]["id"]
        done += len(rows)
        updates = []
        for r in rows:
            place = get_places().lookup(r["lat"], r["lon"])
            if place:
                updates.append([place[k] for k in COLUMNS] + [r["id"]])
        with db.conn:
            db.conn.executemany(f"UPDATE media SET {','.join(k + '=?' for k in COLUMNS)} WHERE id=?", updates)
        stats["processed"] += len(updates)
        stats["located"] += len(updates)
        if progress is not None:
            progress({"stage": "places", "done": done, "total": max(total, done)})
    db.set_kv(CANADA_DONE, "1")


def backfill(db_path: Path, progress=None, checkpoint=lambda: None) -> dict:
    """Addresses for media indexed by an older version. Coordinates are already stored, so photos
    are opened only when they have none, to look for an address saved inside the file."""
    from . import config
    from .geo import Gazetteer
    from .metadata import read_embedded_place
    from .places import COLUMNS, resolve

    db = DB(db_path)
    stats = {"processed": 0, "located": 0, "missing": 0, "altitudes": 0}
    try:
        total = pending_count(db)
        gaz = Gazetteer(config.DATA_DIR) if total else None
        last = done = 0
        while total:
            checkpoint()
            rows = db.conn.execute(
                "SELECT id,path,kind,lat,lon FROM media WHERE place_source IS NULL AND kind IN ('photo','video') "
                "AND id>? ORDER BY id LIMIT 200", (last,)).fetchall()
            if not rows:
                break
            updates = []
            for r in rows:
                last = r["id"]
                embedded = None
                if r["lat"] is None and r["kind"] == "photo":
                    checkpoint()
                    try:
                        embedded = read_embedded_place(Path(r["path"]))
                    except FileNotFoundError:
                        stats["missing"] += 1       # drive not connected: try again another time
                        continue
                    except Exception:  # noqa: BLE001 - unreadable metadata is not an error for the user
                        embedded = None
                place = resolve(r["lat"], r["lon"], embedded, gaz)
                updates.append([place[k] for k in COLUMNS] + [r["id"]])
                stats["located"] += place["city"] is not None
            with db.conn:
                db.conn.executemany(f"UPDATE media SET {','.join(k + '=?' for k in COLUMNS)} WHERE id=?", updates)
            stats["processed"] += len(updates)
            done += len(rows)
            if progress is not None:
                progress({"stage": "places", "done": done, "total": max(total, done)})
        _upgrade_canada(db, stats, progress, checkpoint)
        _backfill_altitudes(db, stats, progress, checkpoint)
        return stats
    finally:
        db.conn.close()
