import json

from yolocam import config


def test_roundtrip(tmp_path):
    p = tmp_path / "c.json"
    config.save(config.Settings(camera_index=2, confidence=0.3), p)
    assert config.load(p) == config.Settings(camera_index=2, confidence=0.3)


def test_missing_and_corrupt_fall_back_to_defaults(tmp_path):
    assert config.load(tmp_path / "nope.json") == config.Settings()
    for bad in ("{not json", "[1, 2]", '{"confidence": "high"}'):
        (tmp_path / "c.json").write_text(bad)
        assert config.load(tmp_path / "c.json") == config.Settings()


def test_values_are_clamped_and_sanitized(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"camera_index": -3, "confidence": 5, "imgsz": 999,
                             "model": r"..\..\evil.pt", "unknown": 1}))
    s = config.load(p)
    assert (s.camera_index, s.confidence, s.imgsz, s.model) == (0, 0.95, 640, "evil.pt")


def test_bool_fields_reject_non_bools(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"auto_announce": "false", "muted": 1}))
    s = config.load(p)
    assert s.auto_announce is True and s.muted is False
