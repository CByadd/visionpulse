# YoloCam

Local camera object detection with offline speech. See `architecture.md` and `implementation_plan.md`.

## Setup (Windows, Python 3.13, uv)
```
uv sync
uv run python -c "from ultralytics import YOLO; YOLO('models/yolo26n.pt')"
```
The second command downloads the 5 MB model once. After that the app runs offline.

## Run / test
```
uv run python -m yolocam
uv run pytest -q
```

## License
Ultralytics YOLO (code and weights) is AGPL‑3.0. This project is for personal/internal use.
Full setup, troubleshooting and packaging docs come in Phase 6.
