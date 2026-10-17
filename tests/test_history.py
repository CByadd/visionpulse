import sqlite3

from yolocam.history import History


def test_sessions_events_and_clear(tmp_path):
    db = tmp_path / "h.sqlite"
    h = History(db)
    sid = h.start_session("Camera 0", "yolo26n.pt")
    h.record(sid, {"person": 2, "cup": 1})
    h.end_session(sid, 14.5)
    assert h.event_count() == 2
    h.close()

    h = History(db)  # persists across reopen
    assert h.event_count() == 2
    h.clear()
    assert h.event_count() == 0
    h.close()
    con = sqlite3.connect(db)
    assert con.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    con.close()


def test_no_frame_data_columns(tmp_path):
    h = History(tmp_path / "h.sqlite")
    cols = {r[1] for t in ("sessions", "events") for r in h._db.execute(f"PRAGMA table_info({t})")}
    h.close()
    assert not cols & {"frame", "image", "blob", "video"}
