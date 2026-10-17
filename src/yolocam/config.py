"""User settings, persisted as JSON in %APPDATA%\\YoloCam."""

import json
import logging
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

log = logging.getLogger(__name__)

APP_DIR = Path(os.getenv("APPDATA") or Path.home()) / "YoloCam"
CONFIG_PATH = APP_DIR / "config.json"
# shortcut: models/ next to the source tree; move under APP_DIR when packaging (Phase 6).
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
IMG_SIZES = (320, 480, 640)


@dataclass
class Settings:
    camera_index: int = 0
    model: str = "yolo26n.pt"  # file or folder name inside MODELS_DIR
    confidence: float = 0.5
    imgsz: int = 640
    auto_announce: bool = True
    muted: bool = False

    def validated(self) -> "Settings":
        self.camera_index = min(max(int(self.camera_index), 0), 9)
        self.confidence = min(max(float(self.confidence), 0.05), 0.95)
        for name in ("auto_announce", "muted"):
            if not isinstance(getattr(self, name), bool):
                setattr(self, name, getattr(Settings, name))
        if self.imgsz not in IMG_SIZES:
            self.imgsz = 640
        # Keep only the name so a config value can't point outside MODELS_DIR.
        self.model = Path(str(self.model)).name or Settings.model
        return self


def load(path: Path = CONFIG_PATH) -> Settings:
    try:
        data = json.loads(path.read_text("utf-8"))
        known = {f.name for f in fields(Settings)}
        return Settings(**{k: v for k, v in data.items() if k in known}).validated()
    except FileNotFoundError:
        return Settings()
    except (ValueError, TypeError, AttributeError) as e:
        log.warning("config unreadable, using defaults path=%s error=%s", path, e)
        return Settings()


def save(settings: Settings, path: Path = CONFIG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2), "utf-8")
    tmp.replace(path)  # atomic, so a crash mid-write can't corrupt the config
