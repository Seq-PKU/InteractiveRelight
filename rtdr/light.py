from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rtdr.hand import HandState


@dataclass
class LightState:
    x: float = 0.72
    y: float = 0.52
    # Normalized z in camera/depth space. Near foreground surfaces are close to
    # z=1 after depth normalization. This is only the initial/default depth; once
    # the user grabs the bulb, z follows the hand depth and is kept after release.
    z: float = 1.18
    radius: float = 0.45
    intensity: float = 8.0
    ambient: float = 1.0
    wrap: float = 0.38
    fill: float = 0.22
    falloff_range: float = 1.15
    exposure: float = 0.92
    highlight_rolloff: float = 0.82
    warmth: float = 0.34
    grabbed: bool = False
    # The lamp is an always-on virtual source. These fields are kept for
    # compatibility/status, but hand contact must not fade the light in/out.
    active: bool = True
    active_level: float = 1.0
    # Separate from source brightness: this models the palm physically covering
    # the bulb in camera view.
    occlusion: float = 0.0
    smoothing: float = 0.45
    occlusion_smoothing: float = 0.65
    touch_radius: float = 0.13
    grab_grace_frames: int = 8
    missed_grab_frames: int = 0
    has_hand_position: bool = False
    has_hand_depth: bool = False

    def update(self, hand: HandState, manual_x: float, manual_y: float, use_hand: bool) -> None:
        manual_x = float(np.clip(manual_x, 0.0, 1.0))
        manual_y = float(np.clip(manual_y, 0.0, 1.0))
        self.active = True
        self.active_level = 1.0

        if not use_hand:
            self.grabbed = False
            self.missed_grab_frames = self.grab_grace_frames + 1
            self.x = manual_x
            self.y = manual_y
            return

        touching = self._hand_touches(hand)
        can_grab = hand.detected and hand.pinching and (touching or self.grabbed)

        if can_grab:
            self.grabbed = True
            self.has_hand_position = True
            self.missed_grab_frames = 0
            self.x = _ema(self.x, hand.x, self.smoothing)
            self.y = _ema(self.y, hand.y, self.smoothing)
            return

        if self.grabbed and self.missed_grab_frames < self.grab_grace_frames:
            self.missed_grab_frames += 1
            return

        self.grabbed = False
        if not self.has_hand_position:
            self.x = manual_x
            self.y = manual_y

    def update_occlusion(self, target: float) -> None:
        target = float(np.clip(target, 0.0, 1.0))
        self.occlusion = _ema(self.occlusion, target, self.occlusion_smoothing)

    def update_depth_from_surface(self, surface_z: float, front_offset: float) -> None:
        target_z = float(np.clip(surface_z + front_offset, 0.05, 1.5))
        self.z = _ema(self.z, target_z, 0.25)
        self.has_hand_depth = True

    def update_depth_behind_surface(self, surface_z: float, behind_offset: float) -> None:
        # When the hand is holding the bulb, putting the virtual source exactly
        # on the hand surface makes the hand block most of the added light. Place
        # it slightly behind the sampled hand depth instead, as if the bulb is
        # being held between/behind the fingers rather than pasted onto the palm.
        target_z = float(np.clip(surface_z - behind_offset, 0.05, 1.5))
        self.z = _ema(self.z, target_z, 0.35)
        self.has_hand_depth = True

    def reset_depth(self, default_z: float) -> None:
        self.z = float(np.clip(default_z, 0.0, 1.5))
        self.has_hand_depth = False

    def _hand_touches(self, hand: HandState) -> bool:
        if not hand.detected:
            return False

        radius2 = self.touch_radius * self.touch_radius
        points = hand.landmarks or [(hand.x, hand.y)]
        for px, py in points:
            dx = float(px) - self.x
            dy = float(py) - self.y
            if dx * dx + dy * dy <= radius2:
                return True
        return False


def _ema(old: float, new: float, alpha: float) -> float:
    return float((1.0 - alpha) * old + alpha * new)
