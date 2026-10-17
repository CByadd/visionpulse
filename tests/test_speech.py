from conftest import wait_until
from yolocam.speech import SpeechEngine


def make(qapp):
    s = SpeechEngine("mock")
    spoken = []
    s._tts.sayingWord.connect(lambda word, _id, _start, _len: spoken.append(word))
    return s, spoken


def test_say_is_async_and_keeps_only_latest_pending(qapp):
    s, spoken = make(qapp)
    s.say("alpha one")
    assert wait_until(s.is_speaking, 2, qapp)
    s.say("beta")
    s.say("gamma")  # replaces beta
    assert wait_until(lambda: "gamma" in spoken and not s.is_speaking(), 10, qapp)
    assert "alpha" in spoken and "beta" not in spoken


def test_mute_stops_and_blocks_speech(qapp):
    s, spoken = make(qapp)
    s.say("one two three four five six seven eight")
    assert wait_until(s.is_speaking, 2, qapp)
    s.set_muted(True)
    assert wait_until(lambda: not s.is_speaking(), 2, qapp)
    s.say("hidden")
    wait_until(lambda: False, 0.5, qapp)
    assert "hidden" not in spoken and "eight" not in spoken


def test_interrupt_replaces_current(qapp):
    s, spoken = make(qapp)
    s.say("one two three four five six seven eight nine ten")
    assert wait_until(s.is_speaking, 2, qapp)
    s.say("now", interrupt=True)
    assert wait_until(lambda: "now" in spoken, 5, qapp)
    assert "ten" not in spoken
