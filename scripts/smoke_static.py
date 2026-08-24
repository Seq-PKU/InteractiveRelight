from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rtdr.config import Dinov2DepthConfig
from rtdr.depth import Dinov2DepthEstimator
from rtdr.light import LightState
from rtdr.render import depth_to_colormap, draw_overlay, ensure_rgb_uint8, relight


def load_rgb(path: Path | None, width: int, height: int) -> np.ndarray:
    if path is not None:
        return ensure_rgb_uint8(np.array(Image.open(path).convert("RGB")))

    xs = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    ys = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    xgrid = np.broadcast_to(xs, (height, width))
    ygrid = np.broadcast_to(ys, (height, width))
    rgb = np.dstack(
        (
            70 + 120 * xgrid,
            70 + 120 * ygrid,
            130 + 60 * (1.0 - xgrid),
        )
    )
    cv2.circle(rgb, (int(width * 0.35), int(height * 0.55)), 55, (230, 170, 120), -1, lineType=cv2.LINE_AA)
    cv2.rectangle(rgb, (int(width * 0.58), int(height * 0.25)), (int(width * 0.82), int(height * 0.75)), (80, 160, 230), -1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("outputs/smoke_relight.png"))
    parser.add_argument("--depth-output", type=Path, default=Path("outputs/smoke_depth.png"))
    args = parser.parse_args()

    config = Dinov2DepthConfig()
    rgb = load_rgb(args.input, config.width, config.height)
    estimator = Dinov2DepthEstimator(config)
    result = estimator.predict(rgb)

    light = LightState(
        x=0.72,
        y=0.52,
        z=1.18,
        radius=0.45,
        intensity=8.0,
        ambient=1.0,
        wrap=0.26,
        fill=0.06,
        falloff_range=1.21,
        exposure=0.92,
        highlight_rolloff=0.82,
        warmth=0.34,
    )
    relit = draw_overlay(relight(rgb, result.depth, light), light)
    depth = draw_overlay(depth_to_colormap(result.depth), light)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.depth_output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(relit).save(args.output)
    Image.fromarray(depth).save(args.depth_output)
    print(f"saved: {args.output}")
    print(f"saved: {args.depth_output}")
    print(f"depth backend={result.backend}, latency_ms={result.latency_ms:.1f}")


if __name__ == "__main__":
    main()
