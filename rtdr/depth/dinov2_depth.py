from __future__ import annotations

import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rtdr.config import Dinov2DepthConfig


@dataclass
class DepthResult:
    depth: np.ndarray
    rgb: np.ndarray
    latency_ms: float
    backend: str


class FallbackDepthEstimator:
    """Cheap pseudo-depth for UI/debug when the real model is unavailable."""

    backend = "fallback-opencv"

    def __init__(self, width: int = 448, height: int = 336):
        self.width = width
        self.height = height

    def predict(self, rgb: np.ndarray) -> DepthResult:
        start = time.perf_counter()
        resized = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        vertical = np.linspace(0.15, 1.0, self.height, dtype=np.float32)[:, None]
        blur = cv2.GaussianBlur(gray, (0, 0), 7)
        depth = 0.65 * vertical + 0.35 * (1.0 - blur)
        return DepthResult(
            depth=depth.astype(np.float32),
            rgb=resized,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            backend=self.backend,
        )


class Dinov2DepthEstimator:
    """DINOv2 official depth head wrapper.

    This follows the official depth notebook defaults:
    backbone_size=small, HEAD_DATASET=nyu, HEAD_TYPE=dpt.

    The implementation uses the official `dinov2.hub.depthers` module but loads
    checkpoints from the project model directory instead of torch hub cache.
    """

    backend = "dinov2-small-nyu-dpt"

    def __init__(self, config: Dinov2DepthConfig | None = None):
        self.config = config or Dinov2DepthConfig()
        self.config.validate_paths()

        self._torch = self._import_torch()
        self.device = self._resolve_device(self.config.device)
        self.torch_dtype = self._resolve_dtype(self.config.dtype)
        self.model = self._load_model()

        self.mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self.std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def _import_torch(self) -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torch

        return torch

    def _resolve_device(self, requested: str):
        torch = self._torch
        if requested == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested == "cuda" and not torch.cuda.is_available():
            return torch.device("cpu")
        return torch.device(requested)

    def _resolve_dtype(self, requested: str):
        torch = self._torch
        if requested == "auto":
            return torch.float16 if self.device.type == "cuda" else torch.float32
        if requested in ("float16", "fp16"):
            return torch.float16
        if requested in ("bfloat16", "bf16"):
            return torch.bfloat16
        return torch.float32

    def _load_model(self):
        torch = self._torch
        repo_dir = str(self.config.repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from dinov2.hub.depthers import dinov2_vitb14_dd, dinov2_vitg14_dd, dinov2_vitl14_dd, dinov2_vits14_dd

        factories = {
            "small": dinov2_vits14_dd,
            "base": dinov2_vitb14_dd,
            "large": dinov2_vitl14_dd,
            "giant": dinov2_vitg14_dd,
        }

        if self.config.head_type != "dpt":
            raise ValueError("This MVP currently supports the official DINOv2 DPT depth head only.")

        factory = factories[self.config.backbone_size]
        model = factory(pretrained=False, weights=self.config.head_dataset.upper())

        backbone_state = torch.load(self.config.backbone_checkpoint, map_location="cpu", weights_only=False)
        model.backbone.load_state_dict(backbone_state, strict=True)

        head_checkpoint = torch.load(self.config.head_checkpoint, map_location="cpu", weights_only=False)
        head_state = head_checkpoint.get("state_dict", head_checkpoint)
        missing, unexpected = model.load_state_dict(head_state, strict=False)
        missing_without_backbone = [key for key in missing if not key.startswith("backbone.")]
        if missing_without_backbone or unexpected:
            raise RuntimeError(
                "Unexpected DINOv2 depth checkpoint mismatch: "
                f"missing={missing_without_backbone[:8]}, unexpected={unexpected[:8]}"
            )

        model.eval()
        model.to(device=self.device)
        if self.torch_dtype in (torch.float16, torch.bfloat16):
            model.to(dtype=self.torch_dtype)
        return model

    def _preprocess(self, rgb: np.ndarray):
        torch = self._torch
        resized = cv2.resize(rgb, (self.config.width, self.config.height), interpolation=cv2.INTER_AREA)
        values = resized.astype(np.float32)
        values = (values - self.mean[None, None, :]) / self.std[None, None, :]
        tensor = torch.from_numpy(values).permute(2, 0, 1).unsqueeze(0).contiguous()
        tensor = tensor.to(device=self.device, dtype=self.torch_dtype)
        return resized, tensor

    def predict(self, rgb: np.ndarray) -> DepthResult:
        torch = self._torch
        start = time.perf_counter()
        resized, batch = self._preprocess(rgb)
        with torch.inference_mode():
            pred = self.model.whole_inference(batch, img_meta=None, rescale=True)
        depth = pred.squeeze().detach().float().cpu().numpy()
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return DepthResult(
            depth=depth,
            rgb=resized,
            latency_ms=(time.perf_counter() - start) * 1000.0,
            backend=self.backend,
        )
