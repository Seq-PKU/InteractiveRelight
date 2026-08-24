from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from rtdr.config import HandConfig


@dataclass
class HandState:
    detected: bool = False
    pinching: bool = False
    x: float = 0.5
    y: float = 0.5
    score: float = 0.0
    scale: float = 0.0
    message: str = "hand disabled"
    landmarks: list[tuple[float, float]] = field(default_factory=list)


class NoHandTracker:
    def __init__(self, reason: str):
        self.reason = reason

    def track(self, rgb: np.ndarray) -> HandState:
        return HandState(message=self.reason)


class MediaPipeHandTracker:
    """MediaPipe Tasks hand landmarker wrapper.

    Uses normalized landmarks and a simple thumb-index pinch rule. This avoids
    training a custom gesture model for the MVP.
    """

    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe hand model: {self.model_path}")

        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path=str(self.model_path))
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.45,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )
        self._mp = mp
        self._detector = vision.HandLandmarker.create_from_options(options)
        self._pinching = False
        self._missing_frames = 0
        self._pinch_start_ratio = 0.40
        self._pinch_stop_ratio = 0.56

    def close(self) -> None:
        detector = getattr(self, "_detector", None)
        if detector is None:
            return
        try:
            detector.close()
        except Exception:
            pass
        self._detector = None

    def __del__(self):
        self.close()

    def track(self, rgb: np.ndarray) -> HandState:
        if self._detector is None:
            return HandState(message="hand tracker closed")
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self._detector.detect(image)
        if not result.hand_landmarks:
            self._missing_frames += 1
            if self._missing_frames > 8:
                self._pinching = False
            return HandState(message="no hand")

        self._missing_frames = 0
        hand = result.hand_landmarks[0]
        points = [(float(lm.x), float(lm.y)) for lm in hand]
        thumb = points[4]
        index = points[8]
        wrist = points[0]
        middle_mcp = points[9]

        pinch_distance = _dist(thumb, index)
        palm_scale = max(_dist(wrist, middle_mcp), 1e-3)
        pinch_ratio = pinch_distance / palm_scale
        if self._pinching:
            pinching = pinch_ratio < self._pinch_stop_ratio
        else:
            pinching = pinch_ratio < self._pinch_start_ratio
        self._pinching = pinching

        x = 0.5 * (thumb[0] + index[0]) if pinching else index[0]
        y = 0.5 * (thumb[1] + index[1]) if pinching else index[1]
        x = float(np.clip(x, 0.0, 1.0))
        y = float(np.clip(y, 0.0, 1.0))

        return HandState(
            detected=True,
            pinching=pinching,
            x=x,
            y=y,
            score=float(np.clip(1.0 - pinch_ratio / self._pinch_stop_ratio, 0.0, 1.0)),
            scale=float(palm_scale),
            message=f"pinch ratio={pinch_ratio:.2f}" if pinching else f"hand ratio={pinch_ratio:.2f}",
            landmarks=points,
        )


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def create_hand_tracker(config: HandConfig | None = None) -> MediaPipeHandTracker | NoHandTracker:
    config = config or HandConfig()
    try:
        import mediapipe  # noqa: F401
    except Exception as exc:
        return NoHandTracker(f"mediapipe unavailable: {exc.__class__.__name__}")

    try:
        return MediaPipeHandTracker(config.hand_landmarker_path)
    except Exception as exc:
        return NoHandTracker(f"hand tracker unavailable: {exc}")
