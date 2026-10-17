import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


def wait_until(cond, timeout=5.0, qapp=None):
    """Poll cond (pumping Qt events if qapp given) until true or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if qapp:
            qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False
