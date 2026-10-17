"""Phone camera over the local network: HTTPS page + WebRTC receive (aiortc).

The phone opens https://<lan-ip>:<port>/?t=<token>, captures its camera and sends
it over WebRTC (DTLS-SRTP encrypted). Signaling is one POST /offer guarded by a
per-session random token. No STUN/TURN, so nothing leaves the LAN.
"""

import asyncio
import datetime as dt
import ipaddress
import json
import logging
import secrets
import socket
import ssl
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from aiohttp import web
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription
from aiortc.mediastreams import MediaStreamError
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from .camera import LatestFrame

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"
MAX_SDP = 64_000


def lan_ip() -> str:
    """IP of the interface with the default route. UDP connect sends no packets."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def ensure_cert(folder: Path, host: str) -> tuple[Path, Path]:
    """Self-signed cert, created once. The phone shows a warning the first time."""
    cert, key = folder / "phone-cert.pem", folder / "phone-key.pem"
    if cert.exists() and key.exists():
        return cert, key
    folder.mkdir(parents=True, exist_ok=True)
    private = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "YoloCam local")])
    now = dt.datetime.now(dt.timezone.utc)
    # shortcut: SAN pinned to the IP at creation; a new IP only changes the browser's warning text.
    sans = [x509.DNSName("localhost"), x509.IPAddress(ipaddress.ip_address(host))]
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(private.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=1)).not_valid_after(now + dt.timedelta(days=3650))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(private, hashes.SHA256())
    )
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    return cert, key


def fingerprint(cert: Path) -> str:
    """SHA-256 of the cert, as browsers show it (AA:BB:...)."""
    der = x509.load_pem_x509_certificate(cert.read_bytes()).fingerprint(hashes.SHA256())
    return ":".join(f"{b:02X}" for b in der)


class PhoneServer:
    """Runs aiohttp + aiortc on a private asyncio loop thread.

    Incoming frames land in self.frames. on_status gets 'waiting', 'connecting',
    'connected', 'disconnected', or 'error: ...' from the server thread.
    """

    def __init__(self, cert_dir: Path, host: str | None = None, port: int = 8443,
                 on_status: Callable[[str], None] = lambda s: None) -> None:
        self.host = host or lan_ip()
        self.port = port
        self.token = secrets.token_urlsafe(16)  # 128 bits, new every server start
        self.frames = LatestFrame()
        self.connected = False
        self._cert, self._key = ensure_cert(cert_dir, self.host)
        self.fingerprint = fingerprint(self._cert)
        self._on_status = on_status
        self._pc: RTCPeerConnection | None = None
        self._tasks: set[asyncio.Task] = set()  # asyncio only keeps weak refs to tasks
        self._loop = asyncio.new_event_loop()
        self._runner: web.AppRunner | None = None
        self._thread = threading.Thread(target=self._loop.run_forever, name="phone-server", daemon=True)

    @property
    def url(self) -> str:
        return f"https://{self.host}:{self.port}/?t={self.token}"

    def start(self, timeout: float = 10) -> None:
        """Blocks until listening. Raises OSError if the port can't be bound."""
        self._thread.start()
        asyncio.run_coroutine_threadsafe(self._start(), self._loop).result(timeout)
        self._status("waiting")

    def stop(self, timeout: float = 5) -> None:
        if self._thread.is_alive():
            try:
                asyncio.run_coroutine_threadsafe(self._stop(), self._loop).result(timeout)
            finally:
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(timeout)
        self._loop.close()

    def _status(self, status: str) -> None:
        log.info("phone status=%s", status)
        self._on_status(status)

    async def _start(self) -> None:
        app = web.Application(client_max_size=MAX_SDP)
        app.router.add_get("/", self._index)
        app.router.add_post("/offer", self._offer)
        ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ctx.load_cert_chain(self._cert, self._key)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, self.port, ssl_context=ctx)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]  # resolves port=0 in tests
        log.info("phone server listening host=%s port=%d", self.host, self.port)

    async def _stop(self) -> None:
        if self._pc:
            await self._pc.close()
        if self._runner:
            await self._runner.cleanup()

    def _authorized(self, request: web.Request) -> bool:
        return secrets.compare_digest(request.query.get("t", ""), self.token)

    async def _index(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.Response(status=403, text="Scan the QR code shown in YoloCam.")
        return web.FileResponse(STATIC / "phone.html", headers={
            "Cache-Control": "no-store", "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'",
        })

    async def _offer(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return web.Response(status=403)
        try:
            body = await request.json()
            offer = RTCSessionDescription(sdp=str(body["sdp"])[:MAX_SDP], type=body["type"])
            if offer.type != "offer":
                raise ValueError("not an offer")
        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            return web.Response(status=400)

        if self._pc:  # one phone at a time; a reload or new phone replaces the old peer
            await self._pc.close()
        pc = self._pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))  # [] not None: None means Google STUN

        @pc.on("track")
        def on_track(track) -> None:
            if track.kind == "video":
                task = asyncio.ensure_future(self._consume(track))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            if pc is not self._pc:
                return
            state = pc.connectionState
            self.connected = state == "connected"
            self._status({"new": "connecting", "connecting": "connecting", "connected": "connected"}
                         .get(state, "disconnected"))
            if state in ("failed", "closed"):
                await pc.close()

        try:
            await pc.setRemoteDescription(offer)
            await pc.setLocalDescription(await pc.createAnswer())
        except Exception as e:
            log.exception("bad offer")
            await pc.close()
            return web.Response(status=400, text=str(e))
        return web.json_response({"sdp": pc.localDescription.sdp, "type": pc.localDescription.type})

    async def _consume(self, track) -> None:
        try:
            while True:
                frame = await track.recv()
                self.frames.put(frame.to_ndarray(format="bgr24"))
        except MediaStreamError:
            pass


class PhoneSource:
    """FrameSource view of a running PhoneServer, for CaptureWorker.

    open() fails until a phone is connected, so CaptureWorker shows 'not found,
    retrying' while waiting and 'reconnecting' when the phone drops.
    """

    name = "Phone"

    def __init__(self, server: PhoneServer) -> None:
        self._server = server
        self._seq = 0

    def open(self) -> bool:
        return self._server.connected

    def read(self) -> np.ndarray | None:
        if not self._server.connected:
            return None
        seq, frame = self._server.frames.get(self._seq, timeout=0.1)
        self._seq = seq
        return frame

    def close(self) -> None:
        pass  # the server's lifetime is owned by the UI, not by capture retries
