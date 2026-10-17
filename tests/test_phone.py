"""Loopback tests: a Python aiortc client plays the phone."""

import asyncio
import time

import aiohttp
import numpy as np
import pytest
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

from yolocam.phone import PhoneServer, PhoneSource, fingerprint


class Gray(VideoStreamTrack):
    async def recv(self):
        pts, time_base = await self.next_timestamp()
        frame = VideoFrame.from_ndarray(np.full((240, 320, 3), 200, np.uint8), format="bgr24")
        frame.pts, frame.time_base = pts, time_base
        return frame


@pytest.fixture
def server(tmp_path):
    statuses = []
    s = PhoneServer(tmp_path, host="127.0.0.1", port=0, on_status=statuses.append)
    s.start()
    s.statuses = statuses
    yield s
    s.stop()


def base(server):
    return f"https://127.0.0.1:{server.port}"


def test_token_required_and_bad_offers_rejected(server):
    async def go():
        async with aiohttp.ClientSession() as c:
            statuses = [(await c.get(base(server) + "/?t=wrong", ssl=False)).status,
                        (await c.get(base(server) + "/", ssl=False)).status,
                        (await c.post(base(server) + "/offer?t=wrong", json={}, ssl=False)).status,
                        (await c.post(base(server) + f"/offer?t={server.token}", data="junk", ssl=False)).status,
                        (await c.post(base(server) + f"/offer?t={server.token}",
                                      json={"sdp": "x", "type": "answer"}, ssl=False)).status]
            page = await c.get(base(server) + f"/?t={server.token}", ssl=False)
            return statuses, page.status, await page.text()

    statuses, page_status, page = asyncio.run(go())
    assert statuses == [403, 403, 403, 400, 400]
    assert page_status == 200 and "RTCPeerConnection" in page


def test_cert_is_reused_and_tokens_differ(tmp_path):
    a = PhoneServer(tmp_path, host="127.0.0.1", port=0)
    b = PhoneServer(tmp_path, host="127.0.0.1", port=0)
    assert a.fingerprint == b.fingerprint == fingerprint(tmp_path / "phone-cert.pem")
    assert a.token != b.token and len(a.token) >= 22  # >= 128 bits
    a.stop(), b.stop()


def test_streams_frames_then_detects_disconnect(server):
    async def go():
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        pc.addTransceiver(Gray(), direction="sendonly")
        await pc.setLocalDescription(await pc.createOffer())
        async with aiohttp.ClientSession() as c:
            r = await c.post(base(server) + f"/offer?t={server.token}", ssl=False,
                             json={"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})
            assert r.status == 200
            answer = await r.json()
        assert "srflx" not in answer["sdp"] and "relay" not in answer["sdp"]  # no STUN/TURN
        await pc.setRemoteDescription(RTCSessionDescription(**answer))

        src = PhoneSource(server)
        deadline = time.monotonic() + 30
        frame = None
        while frame is None and time.monotonic() < deadline:
            frame = await asyncio.to_thread(src.read) if src.open() else await asyncio.sleep(0.1)
        await pc.close()
        return frame

    frame = asyncio.run(go())
    assert frame is not None and frame.shape == (240, 320, 3)
    assert abs(float(frame.mean()) - 200) < 20  # lossy codec, but clearly our gray
    assert "connected" in server.statuses

    deadline = time.monotonic() + 40
    while server.connected and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not server.connected and server.statuses[-1] == "disconnected"
    assert PhoneSource(server).open() is False
