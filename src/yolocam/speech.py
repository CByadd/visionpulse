"""Offline text-to-speech via QtTextToSpeech (Windows SAPI/WinRT voices)."""

import logging

from PySide6.QtCore import QObject
from PySide6.QtTextToSpeech import QTextToSpeech

log = logging.getLogger(__name__)
_BUSY = (QTextToSpeech.State.Speaking, QTextToSpeech.State.Synthesizing)


class SpeechEngine(QObject):
    """say() returns immediately; the engine speaks asynchronously.

    At most one phrase waits while another is spoken. A newer one replaces it,
    so speech never falls behind what the camera sees.
    """

    def __init__(self, engine: str | None = None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tts = QTextToSpeech(engine, self) if engine else QTextToSpeech(self)
        self._pending: str | None = None
        self.muted = False
        self._tts.stateChanged.connect(self._on_state)
        self._tts.errorOccurred.connect(lambda _r, msg: log.error("speech error msg=%s", msg))
        log.info("speech engine=%s state=%s", self._tts.engine(), self._tts.state().name)

    @property
    def available(self) -> bool:
        return self._tts.state() != QTextToSpeech.State.Error

    def is_speaking(self) -> bool:
        return self._tts.state() in _BUSY

    def say(self, text: str, interrupt: bool = False) -> None:
        if self.muted or not text:
            return
        if not self.is_speaking():
            self._tts.say(text)
            return
        self._pending = text
        if interrupt:
            self._tts.stop()  # the Ready state change then speaks the pending text

    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        if muted:
            self._pending = None
            self._tts.stop()

    def set_volume(self, volume: float) -> None:
        self._tts.setVolume(min(max(volume, 0.0), 1.0))

    def set_rate(self, rate: float) -> None:
        self._tts.setRate(min(max(rate, -1.0), 1.0))

    def _on_state(self, state: QTextToSpeech.State) -> None:
        if state == QTextToSpeech.State.Ready and self._pending and not self.muted:
            text, self._pending = self._pending, None
            self._tts.say(text)
