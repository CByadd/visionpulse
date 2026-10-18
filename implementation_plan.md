# YoloCam Implementation Plan

Each phase ends with its tests run, regressions fixed, this file and `architecture.md` updated, and a check-in before the next phase.

## Layout
```
YoloCam/
  pyproject.toml  uv.lock  .python-version  .gitignore
  README.md  architecture.md  implementation_plan.md
  models/                      # weights (gitignored), filled by setup step
  src/yolocam/
    __main__.py  app.py  config.py  camera.py  detector.py
    events.py  speech.py  pipeline.py  history.py  phone.py  ui.py
    static/phone.html
  tests/
  scripts/bench.py  scripts/launch.py   # benchmark; PyInstaller entry
```

## Phases

| # | Phase | Build | Tests / validation | Status |
|---|---|---|---|---|
| 1 | Design | `architecture.md`, this file, `git init` | Review | Done |
| 2 | Detection prototype | uv env, model setup, `config.py`, `camera.py`, `detector.py`, `pipeline.py`, minimal `ui.py` (preview, Start/Stop, FPS, latency) | `test_camera` (fake source, reconnect, invalid frames, newest-frame), `test_detector` (bus.jpg), `test_pipeline` (offscreen Qt). Hardware: webcam, DSHOW vs MSMF, FPS | Code + tests done; webcam check blocked (see log) |
| 3 | Voice | `events.py`, `speech.py`, Mute, Describe Scene, auto-announce | `test_events` (fake clock). GUI frame interval measured while speaking | Done |
| 4 | Desktop app | Full control panel, settings persistence, camera/model switching, error states, `history.py`, dark theme | `test_config`, `test_history`, 20× start/stop leak test | Done (live webcam pending) |
| 5 | Mobile camera | `phone.py`, `phone.html`, certs, token, QR, status, reconnect | `test_phone` (loopback aiortc client: bad token rejected, frames arrive, disconnect detected). Manual phone latency test | Done (manual phone test pending) |
| 6 | Testing and packaging | `scripts/bench.py`, README (setup, troubleshooting, packaging, AGPL) | Socket-guard offline test, airplane-mode run, benchmarks recorded | Done (manual runs pending) |

## Testing strategy
- **Pure logic:** events (fake clock), config validation, history (temp DB), phrases.
- **Components with mock frames:** a `FakeSource` drives `CaptureWorker` and `InferenceWorker` under `QT_QPA_PLATFORM=offscreen`. Covers reconnect, stale-frame dropping and clean shutdown.
- **Model:** one real inference test on `bus.jpg` (bundled with ultralytics).
- **Network:** loopback aiortc test, plus the socket-guard offline test.
- **Manual on hardware:** webcam, USB camera, phone, speech, airplane mode.

## Acceptance criteria
- Detects common COCO classes live, with accurate boxes and confidence.
- Announces each object once rather than repeatedly. Video stays responsive during speech.
- Camera switching works, the mobile camera works over LAN, and missing cameras and inference errors are handled.
- FPS and latency are displayed. Runs fully locally. Automated tests pass and setup is reproducible.

## Change log
- 2026‑10‑17: Plan approved. Phone transport is WebRTC (aiortc). Ultralytics is used under AGPL for personal use.
- 2026‑10‑17, Phase 2:
  - 14 tests pass: config, camera, detector, pipeline.
  - CPU inference on a 720p frame with yolo26n: 48 ms (~21 FPS) at imgsz 640, 35 ms (~28 FPS) at 480. OpenVINO isn't needed.
  - Analytics: `YOLO_OFFLINE=1` alone disables them (they're gated on `ONLINE`), so the user's global Ultralytics `settings.sync` is left untouched.
  - Smoke test: offscreen window, 3× Start/Stop with no camera. Status shows "unavailable" and no threads leak.
  - **Blocked:** the built-in "720p HD Camera" is a phantom device (`CM_PROB_PHANTOM`). Windows can't see it, so the live webcam check and the DSHOW vs MSMF measurement are still pending.
- 2026‑10‑17, Phase 3:
  - Added `events.py` (AnnouncementTracker, phrases), `speech.py` (QtTextToSpeech) and the Describe Scene / Mute / "Announce new objects" controls. `auto_announce` and `muted` were added to Settings; saving them on exit comes in Phase 4.
  - 35 tests pass. New: events (fake clock, 2–30 FPS), speech (Qt `mock` engine), bool validation in config.
  - GUI stall check, offscreen, with a 10 ms timer: WinRT (Qt's default) `say()` returns in 8 ms and the worst event-loop gap while speaking is 21 ms (baseline 11 ms). SAPI blocks ~40–86 ms on its first `say()` only, then ~8 ms. The engine stays on the GUI thread; no QThread fallback needed.
  - Known limit: when the count of a label drops (2 cups → 1), the tracker doesn't announce it. A label resets only after it has been fully absent for `forget_s`.
- 2026‑10‑17, Phase 4:
  - The full control panel is in place:
    - Source: camera list from a background probe, plus Refresh. Refresh is disabled while running so the probe doesn't fight the open camera.
    - Detection: model list from `models/`, input size, live confidence.
    - Speech: Describe Scene, Mute, auto-announce, volume, rate.
    - History: opt-in toggle, event count, Clear (with confirmation).
    - Status bar: camera, model, FPS and latency.
  - Changing the camera, model or input size restarts the pipeline. Settings are saved to `config.json` on exit.
  - Error states: "not found, retrying" or "lost, reconnecting" on the preview and status bar; a missing model stops the run with a message; inference errors show in the status bar.
  - `history.py`: SQLite sessions/events, off by default, holds no frame data. Clear also runs VACUUM.
  - 43 tests pass. New: `test_history`, `test_ui` (20× Start/Stop with no leaked threads and every source closed, announcements recorded, camera switching, live confidence, missing model, history off by default).
  - Native-platform render on `bus.jpg` frames: dark theme OK, ~17 FPS with the UI running, 4 people and the bus detected.
- 2026‑10‑17, Phase 5:
  - `phone.py`: aiohttp HTTPS server plus an aiortc peer on its own asyncio thread.
    - EC P‑256 self-signed cert, created once in `%APPDATA%\YoloCam\cert`, with its SHA‑256 fingerprint shown in the UI.
    - New 128-bit token on every server start. The page and `/offer` both return 403 without it, and malformed offers get 400.
    - One peer at a time: a new offer replaces the old peer.
    - Found by reading the aiortc source: `iceServers=None` means Google STUN, so the server passes `[]`. A test asserts the answer has no srflx/relay candidates.
  - `PhoneSource.open()` fails until a phone is connected. The camera label shows "Phone: not found, retrying…" while waiting and "lost, reconnecting…" after a drop.
  - `static/phone.html`: back camera at 640×480, max 15 fps, sendonly; waits for ICE gathering; retries every 2s; wake lock; CSP plus no-referrer. It's included in the wheel.
  - UI: "Phone (Wi-Fi)" is a source. The server runs only while it's selected. The pairing panel shows the QR code (segno), URL, status and fingerprint.
  - 47 tests pass. New: `test_phone` (token/400s, cert reuse, real loopback WebRTC frames, disconnect detected) and a UI test for the phone source lifecycle.
  - Environment: this agent shell sets `PYTHONDONTWRITEBYTECODE=1`, so torch recompiled on every run. `uv sync --compile-bytecode` precompiles it (now in the README). Today's timings were skewed by an unrelated build holding the CPU at 100%; the Phase 2 numbers still stand.
  - **Manual, pending:** a real phone test. The Wi‑Fi profile is currently **Public**; it must be Private for the phone to connect.
- 2026‑10‑17, Phase 6:
  - `scripts/bench.py` benchmarks every model in `models/` at 320/480/640 on a 720p frame and prints the CPU load first. Today's run was at 100% load from an unrelated build (198/280/470 ms), so the README keeps the idle Phase 2 numbers (48 ms at 640).
  - Offline guard: `tests/offline_guard.py` is a pytest plugin that blocks DNS lookups of names and connections to non-local IPs. `test_offline` runs the detector, pipeline, phone and UI tests under it in a fresh process. It passes, so there were no internet attempts.
  - Model warm-up at launch (`detector.warm_up` in a background thread) moves torch's one-time first-predict cost off the first Start. `UltralyticsDetector.detect` and `load_detector` now take locks, since warm-up and Start can overlap.
  - Packaging: `MODELS_DIR` resolves next to `YoloCam.exe` when frozen. The console log handler is skipped when there's no stderr (windowed build). PyInstaller is pinned as a dev dependency, with `scripts/launch.py` as the entry point.
  - README: setup, usage, phone pairing, privacy, troubleshooting, benchmark, tests, packaging, AGPL notice.
  - 50 tests pass.
  - **Manual, pending (user):** live webcam, real phone, airplane-mode run.
  - Packaged build verified: the README's PyInstaller command builds `build/dist/YoloCam` (991 MB). Launched offscreen, the exe logs speech ready, the model loaded and the model warm, with no errors. The smoke test caught a real bug first: torchvision 0.29 loads `_C_stable.pyd` through `torch.ops.load_library`, which PyInstaller can't see (not even with `--collect-binaries`), so NMS was missing. Fixed with an explicit `--add-binary`.
