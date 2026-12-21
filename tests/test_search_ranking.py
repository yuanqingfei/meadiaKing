"""Check best-frame ranking against a simple exhaustive reference."""
import numpy as np
import pytest

from mediaking import search
from mediaking.db import DB


@pytest.mark.parametrize("multiple", [False, True])
def test_vectorized_ranking_matches_reference(tmp_path, monkeypatch, multiple):
    monkeypatch.setattr(search, "Gazetteer", lambda *_: None)
    db = DB(tmp_path / "db")
    rng = np.random.default_rng(42)
    with db.conn:
        for mid in range(1, 38):
            db.conn.execute("INSERT INTO media(id,path,kind) VALUES(?,?,?)",
                            (mid, str(mid), "video" if multiple else "photo"))
        for i in range(3 if multiple else 1):
            rows = [(int(mid), i, np.array([rng.integers(-5, 5)], np.float32).tobytes())
                    for mid in rng.permutation(np.arange(1, 38))]
            db.conn.executemany("INSERT INTO vectors(media_id,t,vec) VALUES(?,?,?)", rows)
    lib = search.Library(db)
    db.conn.close()
    for ids in (None, {1, 4, 7, 8, 32}, set()):
        ref = {}
        for mid, t, vec in zip(lib.vec_ids, lib.vec_ts, lib.vecs):
            if ids is not None and mid not in ids:
                continue
            if mid not in ref or vec[0] > ref[mid][0]:
                ref[mid] = (float(vec[0]), float(t))
        expected = sorted(ref.items(), key=lambda item: -item[1][0])
        for k in (0, 1, 10, 100, None):
            actual = lib.media_scores(np.ones(1, np.float32), ids, k)
            assert list(actual.items()) == expected[:k]



def test_date_subset_keeps_disjoint_ranges_and_excludes_nulls(tmp_path, monkeypatch):
    from datetime import datetime

    monkeypatch.setattr(search, "Gazetteer", lambda *_: None)
    db = DB(tmp_path / "index.db")
    with db.conn:
        for year in (None, 2013, 2014, 2015, 2016, 2017):
            date = f"{year}-01-01T00:00:00" if year else None
            db.upsert_media(dict(path=str(year), kind="photo", taken_at=date),
                            [(0, np.array([year or 0], np.float32))])
    lib = search.Library(db)
    db.conn.close()
    ranges = [(datetime(y, 1, 1), datetime(y + 1, 1, 1)) for y in (2016, 2014)]
    q = search.Query(raw="dates", ranges=ranges)
    monkeypatch.setattr(search, "parse_query", lambda *a, **kw: q)
    monkeypatch.setattr(lib, "text_vector", lambda _: np.ones(1, np.float32))
    assert [h.rec["path"] for h in lib.search("dates")[1]] == ["2014", "2016"]
    q.semantic = "test"
    assert [h.rec["path"] for h in lib.search("dates")[1]] == ["2016", "2014"]
    assert not lib.search("dates", top_k=0)[1]
