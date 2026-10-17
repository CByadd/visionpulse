"""Turns per-frame detections into rare, non-repeating announcements.

Time-based (not frame-based), so behavior doesn't change with FPS.
"""

import math
from collections import deque
from typing import Mapping

_NUMBERS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_IRREGULAR = {"person": "people", "mouse": "mice", "knife": "knives", "sheep": "sheep"}
_ALREADY_PLURAL = {"skis", "scissors"}


def plural(label: str) -> str:
    if label in _IRREGULAR:
        return _IRREGULAR[label]
    if label in _ALREADY_PLURAL:
        return label
    return label + ("es" if label.endswith(("s", "x", "ch", "sh")) else "s")


def quantity(label: str, n: int) -> str:
    if n == 1:
        if label in _ALREADY_PLURAL:
            return label
        return ("an " if label[0] in "aeiou" else "a ") + label
    return f"{_NUMBERS[n] if n < len(_NUMBERS) else n} {plural(label)}"


def phrase(counts: Mapping[str, int]) -> str:
    """{'cup': 2, 'person': 1} -> 'two cups and a person' (most numerous first)."""
    parts = [quantity(label, n) for label, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])) if n > 0]
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


class AnnouncementTracker:
    """A label is announced when its stable count rises above what was last announced,
    at most once per cooldown. It resets after being absent for forget_s, so it's
    announced again when it comes back.

    Stable count: the largest n present in at least `ratio` of the frames from the
    last persist_s, so one-frame flickers are never announced.
    """

    def __init__(self, persist_s: float = 0.7, cooldown_s: float = 10.0, forget_s: float = 5.0,
                 ratio: float = 0.6) -> None:
        self.persist_s, self.cooldown_s, self.forget_s, self.ratio = persist_s, cooldown_s, forget_s, ratio
        self.reset()

    def reset(self) -> None:
        self._history: deque[tuple[float, dict[str, int]]] = deque()
        self._announced: dict[str, int] = {}
        self._last_said: dict[str, float] = {}
        self._last_seen: dict[str, float] = {}
        self.stable: dict[str, int] = {}
        self.last_said: dict[str, int] = {}  # counts behind the most recent sentence

    def update(self, counts: Mapping[str, int], now: float) -> str | None:
        """Feed one frame's {label: count}. Returns a sentence to speak, or None."""
        self._history.append((now, dict(counts)))
        # Keep one frame at/behind the window edge so we can tell the window is full.
        while len(self._history) > 1 and self._history[1][0] <= now - self.persist_s:
            self._history.popleft()
        self.stable = self._stable_counts(now)
        for label in self.stable:
            self._last_seen[label] = now
        for label in [l for l in self._announced if now - self._last_seen.get(l, -math.inf) >= self.forget_s]:
            del self._announced[label]

        new = {l: n for l, n in self.stable.items()
               if n > self._announced.get(l, 0) and now - self._last_said.get(l, -math.inf) >= self.cooldown_s}
        if not new:
            return None
        self._mark_said(new, now)
        return phrase(new).capitalize() + "."

    def describe_scene(self, now: float) -> str:
        """Everything currently stable, ignoring cooldowns."""
        if not self.stable:
            self.last_said = {}
            return "I don't see anything I recognize."
        self._mark_said(self.stable, now)  # so auto-announce doesn't repeat it right after
        return f"I see {phrase(self.stable)}."

    def _mark_said(self, counts: Mapping[str, int], now: float) -> None:
        self.last_said = dict(counts)
        for label, n in counts.items():
            self._announced[label] = max(n, self._announced.get(label, 0))
            self._last_said[label] = now

    def _stable_counts(self, now: float) -> dict[str, int]:
        if now - self._history[0][0] < self.persist_s:
            return {}  # not enough history yet to call anything persistent
        frames = [c for _, c in self._history]
        need = math.ceil(self.ratio * len(frames))
        stable = {}
        for label in {l for c in frames for l in c}:
            n = sorted((c.get(label, 0) for c in frames), reverse=True)[need - 1]
            if n > 0:
                stable[label] = n
        return stable
