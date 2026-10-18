# YoloCam Architecture

A local Windows desktop app. It takes video from a webcam, a USB camera or a phone (LAN WebRTC), runs YOLO object detection, draws boxes in a PySide6 window and announces new objects with offline speech. No frames or detection data leave the machine.

## Data flow

```
 ┌──────────── Capture threads (one per active source) ───────────┐
 │ OpenCVSource(index, CAP_DSHOW→MSMF)   PhoneSource(aiortc track)│
 │        └──────────► LatestFrame (1 slot, lock+cond, seq#) ◄────┘
 └──────────────────────────────┬─────────────────────────────────┘
                                ▼  (newest frame only; stale ones overwritten)
                InferenceWorker (QThread): Detector.detect → draw boxes → QImage
                                │  Qt queued signal: FrameResult(image, detections,
                                ▼                     fps, latency_ms)
 Main/GUI thread: MainWindow (preview, controls, status) ─► AnnouncementTracker
                     │                                       │ phrase
                     ├─► History (SQLite, optional)          ▼
                     └─────────────────────────────────► SpeechEngine (QTextToSpeech, async)
 Phone thread: asyncio loop → aiohttp HTTPS (page + /offer signaling) + aiortc peer
```

**Threading rules:**
- Only the GUI thread touches widgets.
- Workers talk to the GUI only through Qt queued signals.
- Frames move through a one-slot `LatestFrame`, never a queue, so latency can't grow.
- The model is loaded once per worker and reused for every frame.

## Modules (`src/yolocam/`)

| Module | Responsibility | Key interface |
|---|---|---|
| `camera.py` | Frame sources, camera probing, capture thread with reconnect | `FrameSource` (`open/read/close/name`), `OpenCVSource`, `LatestFrame`, `CaptureWorker`, `probe_cameras()` |
| `detector.py` | Model loading and inference, offline guards | `Detection(label, confidence, box)`, `Detector.detect(frame, conf)`, `UltralyticsDetector(path)`, `draw()` |
| `pipeline.py` | Inference loop off the GUI thread, FPS and latency | `InferenceWorker(QThread)` with `result` / `error` signals |
| `events.py` | Persistence, cooldown, multi-instance counting, phrases | `AnnouncementTracker.update(counts, now)`, `describe_scene()` |
| `speech.py` | Offline asynchronous TTS, mute, volume, rate | `SpeechEngine.say(text)` |
| `phone.py` + `static/phone.html` | HTTPS page, token pairing, WebRTC receive | `PhoneServer`, `PhoneSource` |
| `config.py` | Validated JSON settings in `%APPDATA%\YoloCam` | `Settings`, `load()`, `save()` |
| `history.py` | Optional SQLite announcement log (off by default) | `History.record()`, `clear()` |
| `ui.py` | Dark PySide6 main window | `MainWindow` |
| `app.py` / `__main__.py` | Wiring, logging, background model warm-up, ordered shutdown | `main()` |

### Design details
- **Detector:**
  - Before importing ultralytics it sets `YOLO_OFFLINE=1` and `YOLO_AUTOINSTALL=false`. Analytics are gated on `ONLINE`, so `YOLO_OFFLINE` also turns them off, and the user's global Ultralytics settings stay untouched.
  - Models are never downloaded at runtime. `YOLO(path)` accepts `.pt`, OpenVINO folders or `.onnx`, so swapping models is a file change.
- **Events:**
  - Driven by time (fake-clock testable) and independent of FPS.
  - A label's stable count is the largest n present in ≥60% of frames over `persist_s`.
  - The tracker announces when the stable count rises above what was last announced and the per-label cooldown has passed.
  - A label resets after `forget_s` of absence.
- **Preview:** runs at inference rate, so each box matches the frame it's drawn on.
- **Phone:**
  - aiohttp HTTPS server bound to the LAN IP, with a self-signed cert (`cryptography`).
  - A per-session 128-bit token is passed in the URL/QR. `/offer` returns 403 without it. One peer at a time.
  - No STUN/TURN: `iceServers=[]` is passed explicitly, because aiortc's default (None) uses Google STUN. Media is encrypted with DTLS‑SRTP. The server runs only while Phone is the selected source.
  - `PhoneSource` adapts the server to `FrameSource`, so `CaptureWorker`'s retry and status logic covers the phone too. `close()` leaves the server running; the UI owns its lifetime.
- **Privacy:** no video is ever stored. History stores announcement events only and is opt-in.

## Dependencies
Resolved for Python 3.13 / win_amd64 on 2026‑10‑17. Exact pins are in `uv.lock`.

| Package | Version | License | Why |
|---|---|---|---|
| ultralytics | 8.4.x | **AGPL‑3.0** | YOLO26n inference |
| torch / torchvision | 2.14 / 0.29 | BSD | Via ultralytics; Windows PyPI wheels are CPU-only |
| opencv-python | 5.0 | Apache‑2.0 | Capture and drawing |
| pyside6-essentials + pyside6-addons | 6.12 | LGPLv3 | GUI and QtTextToSpeech (WebEngine not needed) |
| aiortc / aiohttp | 1.15 / 3.14 | BSD / Apache‑2.0 | WebRTC and HTTPS signaling (pulls in PyAV/FFmpeg, LGPL) |
| segno | 1.6 | BSD | Pairing QR code |
| pytest (dev) | 9.1 | MIT | Tests |

**Model:**
- `yolo26n.pt` (AGPL‑3.0 weights), downloaded once to `models/` by the setup step in the README.
- OpenVINO is added only if measured FPS on the target CPU is under 10.

**Licensing:** Ultralytics code and weights are AGPL‑3.0. This project is for personal/internal use. Distributing it would bring AGPL obligations or need an Ultralytics enterprise license. The `Detector` protocol allows swapping in a permissively licensed model.

## Risks
| Area | Risk | Mitigation |
|---|---|---|
| Performance | CPU inference on the i5‑1335U is ~40–70 ms at 640, and WebRTC decoding uses CPU too | One-slot frame buffer, `BUFFERSIZE=1`, phone capped at 640×480@15, smaller imgsz option, OpenVINO if needed |
| Performance | GUI stalls | QImage conversion happens in the worker. The worker skips emitting while the UI is busy |
| Offline | Ultralytics analytics, auto-install, auto-download | Env vars, `sync=False`, explicit setup step, socket-guard test, airplane-mode run |
| Mobile | `getUserMedia` needs HTTPS; the self-signed cert shows a warning once | Cert fingerprint shown on the desktop; README steps |
| Mobile | mDNS ICE candidates, virtual adapters, WiFi client isolation, firewall | aioice mDNS support, peer-reflexive candidates, troubleshooting guide, allow on Private networks only |
| Security | Other LAN devices | Token, single peer, DTLS‑SRTP, LAN bind, server only runs on demand |
| Speech | COM thread affinity, overlap, backlog | Asynchronous QTextToSpeech (WinRT default) on the GUI thread, at most one pending phrase, cooldowns. Measured: worst GUI gap 21 ms while speaking |
| Camera | Slow MSMF open, no device names | DSHOW first with MSMF fallback, "Camera N" labels |
| Packaging | ~1 GB PyInstaller build | Onedir build. Supported path is `uv sync && uv run python -m yolocam` |
