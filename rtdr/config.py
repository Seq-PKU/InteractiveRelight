from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = Path("models")
DEFAULT_HAND_LANDMARKER_PATH = Path("rtdr/assets/mediapipe/hand_landmarker.task")
DEFAULT_GESTURE_RECOGNIZER_PATH = Path("rtdr/assets/mediapipe/gesture_recognizer.task")

DINO_BACKBONE_ARCHS = {
    "small": "vits14",
    "base": "vitb14",
    "large": "vitl14",
    "giant": "vitg14",
}


def model_root() -> Path:
    return project_path(Path(os.environ.get("RTDR_MODEL_ROOT", str(DEFAULT_MODEL_ROOT))).expanduser())


def project_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


@dataclass(frozen=True)
class Dinov2DepthConfig:
    model_root: Path = model_root()
    backbone_size: str = os.environ.get("RTDR_DINOV2_BACKBONE", "small")
    head_dataset: str = os.environ.get("RTDR_DINOV2_HEAD_DATASET", "nyu")
    head_type: str = os.environ.get("RTDR_DINOV2_HEAD_TYPE", "dpt")
    width: int = int(os.environ.get("RTDR_WIDTH", "448"))
    height: int = int(os.environ.get("RTDR_HEIGHT", "336"))
    device: str = os.environ.get("RTDR_DEVICE", "auto")
    dtype: str = os.environ.get("RTDR_DTYPE", "auto")

    @property
    def repo_dir(self) -> Path:
        return self.model_root / "depths" / "dinov2"

    @property
    def checkpoint_dir(self) -> Path:
        return self.repo_dir / "checkpoints"

    @property
    def backbone_arch(self) -> str:
        try:
            return DINO_BACKBONE_ARCHS[self.backbone_size]
        except KeyError as exc:
            valid = ", ".join(DINO_BACKBONE_ARCHS)
            raise ValueError(f"Unsupported DINOv2 backbone_size={self.backbone_size!r}; valid: {valid}") from exc

    @property
    def model_name(self) -> str:
        return f"dinov2_{self.backbone_arch}"

    @property
    def backbone_checkpoint(self) -> Path:
        return self.checkpoint_dir / f"{self.model_name}_pretrain.pth"

    @property
    def head_checkpoint(self) -> Path:
        return self.checkpoint_dir / f"{self.model_name}_{self.head_dataset}_{self.head_type}_head.pth"

    def validate_paths(self) -> None:
        if not self.repo_dir.exists():
            raise FileNotFoundError(f"DINOv2 repo not found: {self.repo_dir}")
        if not self.backbone_checkpoint.exists():
            raise FileNotFoundError(f"Missing DINOv2 backbone checkpoint: {self.backbone_checkpoint}")
        if not self.head_checkpoint.exists():
            raise FileNotFoundError(f"Missing DINOv2 depth head checkpoint: {self.head_checkpoint}")


@dataclass(frozen=True)
class HandConfig:
    model_root: Path = model_root()
    use_gesture_recognizer: bool = False

    @property
    def hand_landmarker_path(self) -> Path:
        raw = os.environ.get("RTDR_HAND_LANDMARKER_PATH")
        if raw:
            return project_path(Path(raw).expanduser())
        packaged = project_path(DEFAULT_HAND_LANDMARKER_PATH)
        if packaged.exists():
            return packaged
        return self.model_root / "gestures" / "mediapipe-hand-landmarker" / "hand_landmarker.task"

    @property
    def gesture_recognizer_path(self) -> Path:
        raw = os.environ.get("RTDR_GESTURE_RECOGNIZER_PATH")
        if raw:
            return project_path(Path(raw).expanduser())
        packaged = project_path(DEFAULT_GESTURE_RECOGNIZER_PATH)
        if packaged.exists():
            return packaged
        return self.model_root / "gestures" / "mediapipe-gesture-recognizer" / "gesture_recognizer.task"
