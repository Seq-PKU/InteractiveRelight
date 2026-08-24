from __future__ import annotations

import time
import traceback
import atexit

import numpy as np

from rtdr.config import Dinov2DepthConfig
from rtdr.depth import Dinov2DepthEstimator, FallbackDepthEstimator
from rtdr.hand import NoHandTracker, create_hand_tracker
from rtdr.light import LightState
from rtdr.render import (
    depth_to_colormap,
    draw_overlay,
    ensure_rgb_uint8,
    estimate_hand_occlusion,
    relight,
    sample_surface_z,
)

CURATED_LIGHT_PRESET = {
    "ambient": 1.0,
    "light_depth": 1.18,
    "bulb_radius": 0.45,
    "diffuse_wrap": 0.26,
    "falloff_range": 1.05,
    "fill_strength": 0.06,
    "exposure": 0.92,
    "highlight_rolloff": 0.82,
    "warmth": 0.34,
    "touch_radius": 0.13,
    "hand_z_follow": True,
    "hand_z_front_offset": 0.18,
    "hand_hold_behind_offset": 0.14,
}


class RealtimePipeline:
    def __init__(self):
        self.depth_estimator = None
        self.depth_error = ""
        self.hand_tracker = None
        self.light = LightState()
        self.last_depth = None
        self.last_depth_rgb = None
        self.frame_index = 0
        atexit.register(self.close)

    def close(self) -> None:
        tracker = getattr(self, "hand_tracker", None)
        if hasattr(tracker, "close"):
            tracker.close()

    def _get_depth_estimator(self, enable_dinov2: bool):
        if self.depth_estimator is not None:
            return self.depth_estimator
        if not enable_dinov2:
            self.depth_estimator = FallbackDepthEstimator()
            return self.depth_estimator
        try:
            self.depth_estimator = Dinov2DepthEstimator(Dinov2DepthConfig())
        except Exception as exc:
            self.depth_error = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.depth_estimator = FallbackDepthEstimator()
        return self.depth_estimator

    def _get_hand_tracker(self, enable_hand: bool):
        if not enable_hand:
            return NoHandTracker("hand disabled")
        if self.hand_tracker is None:
            self.hand_tracker = create_hand_tracker()
        return self.hand_tracker

    def process_frame(
        self,
        frame: np.ndarray | None,
        manual_x: float,
        manual_y: float,
        intensity: float,
        ambient: float,
        light_depth: float,
        bulb_radius: float,
        diffuse_wrap: float,
        falloff_range: float,
        fill_strength: float,
        exposure: float,
        highlight_rolloff: float,
        warmth: float,
        touch_radius: float,
        hand_z_follow: bool,
        hand_z_front_offset: float,
        enable_dinov2: bool,
        enable_hand: bool,
        depth_every_n: int,
    ):
        relit, depth_vis, status = self._process_frame(
            frame=frame,
            manual_x=manual_x,
            manual_y=manual_y,
            intensity=intensity,
            ambient=ambient,
            light_depth=light_depth,
            bulb_radius=bulb_radius,
            diffuse_wrap=diffuse_wrap,
            falloff_range=falloff_range,
            fill_strength=fill_strength,
            exposure=exposure,
            highlight_rolloff=highlight_rolloff,
            warmth=warmth,
            touch_radius=touch_radius,
            hand_z_follow=hand_z_follow,
            hand_z_front_offset=hand_z_front_offset,
            enable_dinov2=enable_dinov2,
            enable_hand=enable_hand,
            depth_every_n=depth_every_n,
            make_depth_vis=True,
        )
        return relit, depth_vis, status

    def process_frame_preview(
        self,
        frame: np.ndarray | None,
        manual_x: float,
        manual_y: float,
        intensity: float,
        ambient: float,
        light_depth: float,
        bulb_radius: float,
        diffuse_wrap: float,
        falloff_range: float,
        fill_strength: float,
        exposure: float,
        highlight_rolloff: float,
        warmth: float,
        touch_radius: float,
        hand_z_follow: bool,
        hand_z_front_offset: float,
        enable_dinov2: bool,
        enable_hand: bool,
        depth_every_n: int,
    ):
        relit, _, status = self._process_frame(
            frame=frame,
            manual_x=manual_x,
            manual_y=manual_y,
            intensity=intensity,
            ambient=ambient,
            light_depth=light_depth,
            bulb_radius=bulb_radius,
            diffuse_wrap=diffuse_wrap,
            falloff_range=falloff_range,
            fill_strength=fill_strength,
            exposure=exposure,
            highlight_rolloff=highlight_rolloff,
            warmth=warmth,
            touch_radius=touch_radius,
            hand_z_follow=hand_z_follow,
            hand_z_front_offset=hand_z_front_offset,
            enable_dinov2=enable_dinov2,
            enable_hand=enable_hand,
            depth_every_n=depth_every_n,
            make_depth_vis=False,
        )
        return relit, status

    def process_frame_preview_curated(
        self,
        frame: np.ndarray | None,
        brightness: float,
        light_radius: float,
        manual_x: float,
        manual_y: float,
        enable_dinov2: bool,
        enable_hand: bool,
        depth_every_n: int,
    ):
        preset = CURATED_LIGHT_PRESET
        relit, _, status = self._process_frame(
            frame=frame,
            manual_x=manual_x,
            manual_y=manual_y,
            intensity=brightness,
            ambient=preset["ambient"],
            light_depth=preset["light_depth"],
            bulb_radius=light_radius,
            diffuse_wrap=preset["diffuse_wrap"],
            falloff_range=preset["falloff_range"] + 0.36 * float(light_radius),
            fill_strength=preset["fill_strength"],
            exposure=preset["exposure"],
            highlight_rolloff=preset["highlight_rolloff"],
            warmth=preset["warmth"],
            touch_radius=preset["touch_radius"],
            hand_z_follow=preset["hand_z_follow"],
            hand_z_front_offset=preset["hand_z_front_offset"],
            enable_dinov2=enable_dinov2,
            enable_hand=enable_hand,
            depth_every_n=depth_every_n,
            make_depth_vis=False,
        )
        return relit, status

    def debug_depth(
        self,
        frame: np.ndarray | None,
        enable_dinov2: bool,
    ):
        if frame is not None and self.last_depth is None:
            rgb = ensure_rgb_uint8(frame)
            depth_estimator = self._get_depth_estimator(enable_dinov2)
            depth_result = depth_estimator.predict(rgb)
            self.last_depth = depth_result.depth
            self.last_depth_rgb = depth_result.rgb

        if self.last_depth is None:
            blank = np.zeros((336, 448, 3), dtype=np.uint8)
            return blank, "no cached depth yet"

        depth_vis = depth_to_colormap(self.last_depth)
        depth_vis = draw_overlay(depth_vis, self.light, None)
        return depth_vis, "depth debug snapshot from cached/latest depth"

    def _process_frame(
        self,
        frame: np.ndarray | None,
        manual_x: float,
        manual_y: float,
        intensity: float,
        ambient: float,
        light_depth: float,
        bulb_radius: float,
        diffuse_wrap: float,
        falloff_range: float,
        fill_strength: float,
        exposure: float,
        highlight_rolloff: float,
        warmth: float,
        touch_radius: float,
        hand_z_follow: bool,
        hand_z_front_offset: float,
        enable_dinov2: bool,
        enable_hand: bool,
        depth_every_n: int,
        make_depth_vis: bool,
    ):
        if frame is None:
            blank = np.zeros((336, 448, 3), dtype=np.uint8)
            return blank, blank if make_depth_vis else None, "waiting for camera frame"

        start = time.perf_counter()
        rgb = ensure_rgb_uint8(frame)
        depth_every_n = max(1, int(depth_every_n))

        depth_estimator = self._get_depth_estimator(enable_dinov2)
        should_update_depth = self.last_depth is None or self.frame_index % depth_every_n == 0
        if should_update_depth:
            depth_result = depth_estimator.predict(rgb)
            self.last_depth = depth_result.depth
            self.last_depth_rgb = depth_result.rgb
        else:
            depth_result = type("DepthResultView", (), {})()
            depth_result.depth = self.last_depth
            # Reuse depth only. The RGB base must always be the current camera
            # frame; otherwise cached-depth frames render old RGB and create
            # visible ghosting/trailing when the person or camera moves.
            depth_result.rgb = rgb
            depth_result.latency_ms = 0.0
            depth_result.backend = f"{depth_estimator.backend} cached"

        hand = self._get_hand_tracker(enable_hand).track(rgb)
        self.light.intensity = float(intensity)
        self.light.ambient = float(ambient)
        self.light.radius = float(np.clip(bulb_radius, 0.03, 0.8))
        self.light.wrap = float(np.clip(diffuse_wrap, 0.0, 0.8))
        self.light.falloff_range = float(np.clip(falloff_range, 0.25, 3.0))
        self.light.fill = float(np.clip(fill_strength, 0.0, 0.6))
        self.light.exposure = float(np.clip(exposure, 0.2, 3.0))
        self.light.highlight_rolloff = float(np.clip(highlight_rolloff, 0.0, 1.0))
        self.light.warmth = float(np.clip(warmth, 0.0, 1.0))
        self.light.touch_radius = float(np.clip(touch_radius, 0.02, 0.35))
        self.light.update(hand, manual_x=manual_x, manual_y=manual_y, use_hand=enable_hand)
        if enable_hand and self.light.grabbed and hand.detected:
            surface_z = sample_surface_z(depth_result.depth, self.light.x, self.light.y)
            # Z follows the hand depth while the bulb is being held. Put it
            # slightly behind the sampled hand surface so fingers do not block
            # most of the lamp immediately at the source.
            behind_offset = CURATED_LIGHT_PRESET["hand_hold_behind_offset"]
            if hand_z_follow:
                behind_offset = max(0.04, float(behind_offset))
            self.light.update_depth_behind_surface(surface_z, behind_offset)
        elif not enable_hand:
            self.light.reset_depth(light_depth)
        elif not self.light.has_hand_depth:
            self.light.z = float(np.clip(light_depth, 0.0, 1.5))
        else:
            # Hand mode is enabled and the bulb has previously been grabbed:
            # keep the last hand-derived depth after release instead of snapping
            # back to the default z plane.
            pass

        if enable_hand:
            target_occlusion = estimate_hand_occlusion(depth_result.depth, self.light, hand)
            self.light.update_occlusion(target_occlusion)
        else:
            self.light.occlusion = 0.0

        relit = relight(rgb, depth_result.depth, self.light)
        relit = draw_overlay(relit, self.light, hand)
        depth_vis = None
        if make_depth_vis:
            depth_vis = depth_to_colormap(depth_result.depth)
            depth_vis = draw_overlay(depth_vis, self.light, hand)

        self.frame_index += 1
        total_ms = (time.perf_counter() - start) * 1000.0
        fps = 1000.0 / max(total_ms, 1e-6)

        status = (
            f"backend={depth_result.backend} | "
            f"depth_ms={depth_result.latency_ms:.1f} | total_ms={total_ms:.1f} | fps≈{fps:.1f} | "
            f"light=({self.light.x:.2f},{self.light.y:.2f},z={self.light.z:.2f},zsrc={'hand' if self.light.has_hand_depth else 'default'},brightness={self.light.intensity:.2f},occ={self.light.occlusion:.2f}) | "
            f"hand={hand.message} | grabbed={self.light.grabbed}"
        )
        if self.depth_error:
            status += f" | depth_error={self.depth_error}"
        return relit, depth_vis, status
