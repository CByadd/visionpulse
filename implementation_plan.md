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
  scripts/bench.py
```

## Phases

| # | Phase | Build | Tests / validation | Status |
|---|---|---|---|---|
| 1 | Design | `architecture.md`, this file, `git init` | Review | Done |
| 2 | Detection prototype | uv env, model setup, `config.py`, `camera.py`, `detector.py`, `pipeline.py`, minimal `ui.py` (preview, Start/Stop, FPS, latency) | `test_camera` (fake source, reconnect, invalid frames, newest-frame), `test_detector` (bus.jpg), `test_pipeline` (offscreen Qt). Hardware: webcam, DSHOW vs MSMF, FPS | Code + tests done; webcam check blocked (see log) |
| 3 | Voice | `events.py`, `speech.py`, Mute, Describe Scene, auto-announce | `test_events` (fake clock). GUI frame interval measured while speaking | Pending |
| 4 | Desktop app | Full control panel, settings persistence, camera/model switching, error states, `history.py`, dark theme | `test_config`, `test_history`, 20× start/stop leak test | Pending |
| 5 | Mobile camera | `phone.py`, `phone.html`, certs, token, QR, status, reconnect | `test_phone` (loopback aiortc client: bad token rejected, frames arrive, disconnect detected). Manual phone latency test | Pending |
| 6 | Testing and packaging | `scripts/bench.py`, README (setup, troubleshooting, packaging, AGPL) | Socket-guard offline test, airplane-mode run, benchmarks recorded | Pending |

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
