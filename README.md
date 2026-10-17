# YoloCam

Local camera object detection with offline speech. See `architecture.md` and `implementation_plan.md`.

## Setup (Windows, Python 3.13, uv)
```
uv sync --compile-bytecode
uv run python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt')"
```
The second command downloads the 5 MB model once. After that the app runs offline.

## Run / test
```
uv run python -m yolocam
uv run pytest -q
```

## Phone camera
1. Phone and PC on the same Wi‑Fi. In Windows, set that Wi‑Fi network to **Private**. On Public networks, Windows Firewall blocks the phone.
2. Choose **Phone (Wi-Fi)** as the source. On first use, allow the Windows Firewall prompt for **Private networks only**.
3. Scan the QR code. The phone warns about the self-signed certificate, which is expected. You can check that its SHA‑256 matches the one shown in YoloCam, then continue (Chrome: Advanced → Proceed; Safari: Show Details → visit this website).
4. Tap **Start camera**, allow camera access, then press **Start** in YoloCam.

Video goes straight from the phone to the PC over the LAN, encrypted (DTLS‑SRTP). Video processing happens on the PC. A new pairing token is created each time the phone source is selected.

## License
Ultralytics YOLO (code and weights) is AGPL‑3.0. This project is for personal/internal use.
Full setup, troubleshooting and packaging docs come in Phase 6.
