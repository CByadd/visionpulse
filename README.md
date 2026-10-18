# YoloCam

A Windows desktop app that finds objects in a camera feed and says what it sees. It uses Ultralytics YOLO26n for detection, OpenCV for capture, PySide6 for the UI and Windows' offline voices for speech. After the one-time model download, everything runs on this PC: frames and detections are never uploaded.

Sources: built-in webcam, USB webcam, or a phone camera over your local Wi‑Fi (WebRTC).

Design: [architecture.md](architecture.md). Progress and measurements: [implementation_plan.md](implementation_plan.md).

## Requirements
- Windows 10/11, x64. Any recent CPU works; no GPU is needed.
- [uv](https://docs.astral.sh/uv/) and Python 3.13 (uv can install it: `uv python install 3.13`).
- About 1.5 GB of disk for the environment (mostly PyTorch).

## Setup (the only step that needs internet)
```
uv sync --compile-bytecode
uv run python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt')"
```
The first command installs pinned dependencies from `uv.lock`. Precompiling makes the first launch much faster. The second command downloads the 5 MB model into `models/`. After this, the app runs fully offline: it never downloads models or installs packages at runtime.

## Run
```
uv run python -m yolocam
```
1. Pick a **Source** (Refresh re-scans cameras) and press **Start**.
2. Boxes and confidence show on the preview. FPS and inference latency are in the bottom-right corner.
3. New objects are announced once, after they've been visible for about 0.7 s. A label is announced again if its count goes up (after a 10 s cooldown), or if it's gone for 5 s and then comes back.
4. **Describe Scene** says everything visible right now. **Mute** silences speech immediately. Volume and rate apply right away.
5. **Model**, **Input size** and **Confidence** apply immediately. Changing the model or size restarts the pipeline. Any `.pt`, `.onnx` or `*_openvino_model` folder you put in `models/` shows up in the list.

Settings are saved to `%APPDATA%\YoloCam\config.json` on exit. Logs go to `%APPDATA%\YoloCam\logs\`.

## Phone camera
1. Phone and PC on the same Wi‑Fi. In Windows, set that Wi‑Fi network to **Private** (Settings → Network & internet → Wi‑Fi → your network). On Public networks, Windows Firewall blocks the phone.
2. Choose **Phone (Wi-Fi)** as the source. On first use, allow the Windows Firewall prompt for **Private networks only**.
3. Scan the QR code. The phone warns about the self-signed certificate, which is expected. You can check that its SHA‑256 matches the one shown in YoloCam, then continue (Chrome: Advanced → Proceed; Safari: Show Details → visit this website).
4. Tap **Start camera**, allow camera access, then press **Start** in YoloCam.

Video goes straight from the phone to the PC over the LAN, encrypted (DTLS‑SRTP), and is processed only on the PC. Each time you select the phone source, a new pairing token is created, so old links stop working. Only one phone can connect at a time.

## Privacy
- No cloud services. Ultralytics' online checks, analytics and auto-install are switched off (`YOLO_OFFLINE`, `YOLO_AUTOINSTALL`). The WebRTC peer uses no STUN/TURN servers.
- No video or images are ever saved.
- **History** (off by default) stores only announcement events (time, label, count) in `%APPDATA%\YoloCam\history.sqlite`. **Clear history** deletes them and compacts the file.
- The test `tests/test_offline.py` blocks all non-local DNS lookups and connections, then runs the detector, pipeline, phone and UI tests. It fails if anything tries to reach the internet.

## Troubleshooting
| Problem | Fix |
|---|---|
| "Camera N: not found, retrying…" / no cameras listed | Check the laptop's camera privacy key or shutter, then Settings → Privacy & security → Camera → allow **desktop apps**. Check that the camera isn't disabled in Device Manager. Close other apps that are using it, then press **Refresh**. |
| "Model not found" | Run the model download step in Setup. Check the file is in `models/`. |
| First Start is slow | The model is loaded and warmed up in the background at launch. Wait a few seconds after opening the app. |
| Low FPS | Set **Input size** to 480 or 320, and close CPU-heavy apps. Run `uv run python scripts/bench.py` to compare. |
| No speech | Check that Windows has a voice installed (Settings → Time & language → Speech) and that the app isn't muted. |
| Phone page won't load | Use the same Wi‑Fi, set the network to **Private**, allow python/YoloCam in Windows Firewall. Guest Wi‑Fi networks often block device-to-device traffic. |
| Phone says "Pairing code expired" | The source was re-selected or the app restarted. Scan the new QR code. |
| Phone connects, then drops | Keep the phone's screen on and the page in front. The page reconnects by itself. |

## Benchmark
```
uv run python scripts/bench.py --frames 50
```
yolo26n on a 720p frame, i5‑1335U, CPU only, PyTorch, machine otherwise idle (measured in Phase 2):

| imgsz | ms/frame | FPS |
|---|---|---|
| 640 | 48 | ~21 |
| 480 | 35 | ~28 |

The app's end-to-end preview with the UI running was about 17 FPS at 640. Numbers drop sharply when other processes use the CPU. The script prints the CPU load before it runs.

## Tests
```
uv run pytest -q
```
Hardware isn't needed: cameras, the phone and speech are replaced by fakes, a loopback WebRTC client and Qt's `mock` voice. One test runs the real model on the image bundled with Ultralytics.

## Packaging (optional)
A folder build with PyInstaller (a dev dependency):
```
uv run pyinstaller --noconfirm --windowed --name YoloCam --add-data "src/yolocam/static:yolocam/static" --collect-data ultralytics --add-binary ".venv/Lib/site-packages/torchvision/_C_stable.pyd:torchvision" --distpath build/dist --workpath build/work scripts/launch.py
```
Then copy `models/` to `build/dist/YoloCam/models/`, and ship or run `build/dist/YoloCam/YoloCam.exe`. The folder is about 1 GB (PyTorch). `--add-binary` is required: PyInstaller cannot detect the torchvision ops library on its own, and without it inference fails with "operator torchvision::nms does not exist". The supported way to run is still `uv run python -m yolocam`.

## License
Ultralytics YOLO (code and model weights) is licensed **AGPL‑3.0**, so this project is AGPL‑3.0 too and meant for personal/internal use. Distributing it, or offering it over a network, brings AGPL obligations or needs an Ultralytics Enterprise license. The `Detector` interface in `src/yolocam/detector.py` lets you swap in a permissively licensed model. Other dependencies: PySide6 (LGPLv3), OpenCV (Apache‑2.0), aiortc (BSD), PyAV/FFmpeg (LGPL).
