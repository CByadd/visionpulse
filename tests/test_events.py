import pytest

from yolocam.events import AnnouncementTracker, phrase, plural, quantity

FPS = 20
DT = 1 / FPS


def feed(tracker, counts, start, seconds):
    """Feed constant counts at FPS; return (sentences spoken, end time)."""
    said, t = [], start
    for _ in range(round(seconds * FPS)):
        if s := tracker.update(counts, t):
            said.append(s)
        t += DT
    return said, t


@pytest.mark.parametrize("label,expected", [
    ("person", "people"), ("cup", "cups"), ("bus", "buses"), ("wine glass", "wine glasses"),
    ("couch", "couches"), ("toothbrush", "toothbrushes"), ("knife", "knives"), ("scissors", "scissors"),
])
def test_plural(label, expected):
    assert plural(label) == expected


def test_quantity_and_phrase():
    assert quantity("apple", 1) == "an apple"
    assert quantity("cup", 1) == "a cup"
    assert quantity("cup", 12) == "12 cups"
    assert phrase({"person": 1, "cup": 2}) == "two cups and a person"
    assert phrase({"a": 1, "b": 1, "c": 1}) == "an a, a b and a c"


def test_announces_once_for_persistent_object():
    tr = AnnouncementTracker()
    said, _ = feed(tr, {"person": 1}, 0, 30)
    assert said == ["A person."]


def test_flicker_is_never_announced():
    tr = AnnouncementTracker()
    said, t = [], 0.0
    for i in range(200):  # cup in 1 of every 4 frames
        if s := tr.update({"cup": 1} if i % 4 == 0 else {}, t):
            said.append(s)
        t += DT
    assert said == []


def test_needs_persist_time_before_announcing():
    tr = AnnouncementTracker(persist_s=0.7)
    said, t = feed(tr, {"dog": 1}, 0, 0.5)
    assert said == []
    said, _ = feed(tr, {"dog": 1}, t, 0.5)
    assert said == ["A dog."]


def test_more_instances_announced_after_cooldown():
    tr = AnnouncementTracker(cooldown_s=10)
    said, t = feed(tr, {"cup": 1}, 0, 2)
    assert said == ["A cup."]
    said, t = feed(tr, {"cup": 2}, t, 3)  # second cup inside cooldown: wait
    assert said == []
    said, t = feed(tr, {"cup": 2}, t, 8)
    assert said == ["Two cups."]


def test_new_labels_together_share_one_sentence():
    tr = AnnouncementTracker()
    said, _ = feed(tr, {"person": 1, "cup": 2}, 0, 3)
    assert said == ["Two cups and a person."]


def test_reannounced_after_absence_beyond_forget():
    tr = AnnouncementTracker(cooldown_s=3, forget_s=5)
    said, t = feed(tr, {"cat": 1}, 0, 2)
    said2, t = feed(tr, {}, t, 2)  # brief absence: shorter than forget_s
    said3, t = feed(tr, {"cat": 1}, t, 2)
    assert said == ["A cat."] and said2 == [] and said3 == []
    said4, t = feed(tr, {}, t, 6)  # long absence
    said5, _ = feed(tr, {"cat": 1}, t, 2)
    assert said4 == [] and said5 == ["A cat."]


def test_independent_of_fps():
    for fps in (2, 5, 30):
        tr, t, said = AnnouncementTracker(), 0.0, []
        for _ in range(fps * 20):
            if s := tr.update({"person": 1}, t):
                said.append(s)
            t += 1 / fps
        assert said == ["A person."], fps


def test_describe_scene_ignores_cooldown_and_suppresses_repeat():
    tr = AnnouncementTracker()
    assert tr.describe_scene(0) == "I don't see anything I recognize."
    said, t = feed(tr, {"person": 2, "laptop": 1}, 0, 2)
    assert said == ["Two people and a laptop."]
    assert tr.describe_scene(t) == "I see two people and a laptop."
    tr2 = AnnouncementTracker()
    feed(tr2, {"cup": 1}, 0, 0.5)  # not yet stable: nothing announced
    tr2.update({"cup": 1}, 0.75)
    assert tr2.describe_scene(0.75) == "I see a cup."
    said, _ = feed(tr2, {"cup": 1}, 0.8, 3)
    assert said == []  # already spoken by describe
