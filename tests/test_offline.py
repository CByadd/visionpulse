import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import offline_guard

TESTS = Path(__file__).parent


def test_guard_blocks_internet_but_allows_local():
    offline_guard.install()
    try:
        with pytest.raises(socket.gaierror):
            socket.getaddrinfo("example.com", 443)
        with socket.socket() as s, pytest.raises(OSError, match="offline guard"):
            s.connect(("1.1.1.1", 443))
        assert socket.getaddrinfo("127.0.0.1", 80)
    finally:
        offline_guard.uninstall()
        offline_guard.blocked.clear()


def test_app_paths_make_no_internet_calls():
    """Fresh process, so ultralytics/aiortc are imported under the guard."""
    env = {**os.environ, "PYTHONPATH": str(TESTS)}
    files = [str(TESTS / f) for f in ("test_detector.py", "test_pipeline.py", "test_phone.py", "test_ui.py")]
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "offline_guard", "-p", "no:cacheprovider", *files],
                       capture_output=True, text=True, env=env, timeout=900)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-2000:]
    assert "OFFLINE GUARD" not in r.stdout
