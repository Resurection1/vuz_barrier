from dataclasses import dataclass, field
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent

@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("BARRIER_DATA_DIR", ROOT / "storage")).resolve())
    model_path: Path = field(default_factory=lambda: Path(os.environ.get("BARRIER_MODEL_PATH", ROOT / "runs/detect/shlagbaum_detector/weights/best.pt")).resolve())
    max_upload_bytes: int = 50 * 1024 * 1024
    max_image_pixels: int = 20_000_000
    max_video_seconds: float = 30
    max_video_frames: int = 900
    device: str = field(default_factory=lambda: os.environ.get("BARRIER_DEVICE", "cpu"))

    @property
    def database(self):
        return self.data_dir / "history.db"

    @property
    def results_dir(self):
        return self.data_dir / "results"

    @property
    def uploads_dir(self):
        return self.data_dir / "uploads"
