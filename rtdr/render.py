from __future__ import annotations

import cv2
import numpy as np

from rtdr.hand import HandState
from rtdr.light import LightState

_GRID_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, float]] = {}
_UV_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
_SURFACE_CACHE: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
_NORMAL_CACHE: dict[tuple[int, tuple[int, ...]], np.ndarray] = {}
_PALM_LANDMARK_INDICES = (0, 1, 2, 5, 9, 13, 17)


def ensure_rgb_uint8(frame: np.ndarray) -> np.ndarray:
    if frame is None:
        raise ValueError("frame is None")
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    values = np.asarray(depth, dtype=np.float32)
    sample = values[::4, ::4] if values.size > 4096 else values
    lo, hi = np.percentile(sample, [2.0, 98.0])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return np.clip((values - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    norm = normalize_depth(depth)
    near_bright = (255.0 * (1.0 - norm)).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(near_bright, cv2.COLORMAP_MAGMA)
    return cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, 1.0)
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.clip(rgb, 0.0, None)
    return np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_scalar(edge0: float, edge1: float, x: float) -> float:
    t = float(np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def surface_from_depth(depth: np.ndarray) -> np.ndarray:
    key = (id(depth), tuple(depth.shape))
    cached = _SURFACE_CACHE.get(key)
    if cached is not None:
        return cached

    depth_norm = normalize_depth(depth)
    surface_z = 1.0 - depth_norm
    # Use only a low-frequency depth surface for relighting. Per-pixel depth
    # normals produced visible stripes and a hazy silhouette around people with
    # monocular estimated depth, so the production path deliberately avoids
    # high-frequency depth derivatives.
    surface_z = cv2.GaussianBlur(surface_z.astype(np.float32), (0, 0), sigmaX=3.0, sigmaY=3.0)

    if len(_SURFACE_CACHE) > 3:
        _SURFACE_CACHE.clear()
    _SURFACE_CACHE[key] = surface_z
    return surface_z


def surface_normals_from_depth(depth: np.ndarray) -> np.ndarray:
    key = (id(depth), tuple(depth.shape))
    cached = _NORMAL_CACHE.get(key)
    if cached is not None:
        return cached

    surface_z = surface_from_depth(depth)
    h, w = surface_z.shape[:2]
    aspect = w / max(h, 1)

    # Low-frequency normals are enough to break the "flat Photoshop patch"
    # look. Heavy smoothing and clipping keep monocular-depth noise from turning
    # into flickering stripes during live webcam use.
    grad_y, grad_x = np.gradient(surface_z)
    grad_x = cv2.GaussianBlur((grad_x * w / max(aspect, 1e-6)).astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0)
    grad_y = cv2.GaussianBlur((grad_y * h).astype(np.float32), (0, 0), sigmaX=2.0, sigmaY=2.0)
    grad_x = np.clip(grad_x * 0.30, -1.35, 1.35)
    grad_y = np.clip(grad_y * 0.30, -1.35, 1.35)

    normal = np.dstack((-grad_x, -grad_y, np.ones_like(surface_z, dtype=np.float32))).astype(np.float32)
    normal /= np.maximum(np.linalg.norm(normal, axis=2, keepdims=True), 1e-6)

    if len(_NORMAL_CACHE) > 3:
        _NORMAL_CACHE.clear()
    _NORMAL_CACHE[key] = normal
    return normal


def depth_visibility_from_light(
    surface_z: np.ndarray,
    light_x: float,
    light_y: float,
    light_size: float,
    held_by_hand: bool,
) -> np.ndarray:
    """Approximate whether foreground depth blocks the added light.

    This is a deliberately cheap screen-space visibility term. It samples the
    low-frequency depth surface along the line from the bulb projection to each
    receiver. If a sampled point is clearly closer to camera than the receiver,
    the receiver gets less added light. The base RGB is never darkened.
    """
    h, w = surface_z.shape[:2]
    uv = _UV_CACHE.get((w, h))
    if uv is None:
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        uv = (np.broadcast_to(xs, (h, w)), np.broadcast_to(ys, (h, w)))
        if len(_UV_CACHE) > 4:
            _UV_CACHE.clear()
        _UV_CACHE[(w, h)] = uv

    ux, uy = uv
    target_z = surface_z.astype(np.float32)
    max_blocker = np.zeros_like(target_z, dtype=np.float32)
    lx = float(np.clip(light_x, 0.0, 1.0))
    ly = float(np.clip(light_y, 0.0, 1.0))

    # When the hand is holding the source, the area right next to the projected
    # bulb is expected to contain fingers. Do not let those first samples behave
    # like a large opaque wall in front of the lamp; still keep later samples so
    # foreground/background depth can affect the light naturally.
    sample_steps = (0.36, 0.54, 0.72, 0.88) if held_by_hand else (0.22, 0.38, 0.54, 0.70, 0.84)
    held_tolerance = 0.095 if held_by_hand else 0.0

    for t in sample_steps:
        sample_x = lx + (ux - lx) * t
        sample_y = ly + (uy - ly) * t
        map_x = (sample_x * (w - 1)).astype(np.float32)
        map_y = (sample_y * (h - 1)).astype(np.float32)
        sampled_z = cv2.remap(
            target_z,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        tolerance = 0.050 + 0.050 * float(light_size) + 0.030 * (1.0 - t) + held_tolerance
        max_blocker = np.maximum(max_blocker, sampled_z - target_z - tolerance)

    shadow = smoothstep(0.0, 0.22, max_blocker)
    shadow = cv2.GaussianBlur(shadow.astype(np.float32), (0, 0), sigmaX=1.3, sigmaY=1.3)
    max_shadow = 0.50 - 0.12 * float(light_size)
    if held_by_hand:
        max_shadow *= 0.45
    return np.clip(1.0 - max_shadow * shadow, 0.0, 1.0).astype(np.float32)


def _surface_grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray, float]:
    key = (width, height)
    cached = _GRID_CACHE.get(key)
    if cached is not None:
        return cached

    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    aspect = width / max(height, 1)
    surface_x = (xs - 0.5) * aspect
    surface_y = ys - 0.5
    cached = (surface_x, surface_y, aspect)
    _GRID_CACHE[key] = cached
    return cached


def sample_surface_z(depth: np.ndarray, x: float, y: float, radius: int = 10) -> float:
    surface_z = surface_from_depth(depth)
    h, w = surface_z.shape[:2]
    cx = int(np.clip(x, 0.0, 1.0) * (w - 1))
    cy = int(np.clip(y, 0.0, 1.0) * (h - 1))
    x0 = max(0, cx - radius)
    x1 = min(w, cx + radius + 1)
    y0 = max(0, cy - radius)
    y1 = min(h, cy + radius + 1)
    patch = surface_z[y0:y1, x0:x1]
    if patch.size == 0:
        return float(surface_z[cy, cx])
    return float(np.percentile(patch, 75.0))


def light_color_from_warmth(warmth: float) -> np.ndarray:
    # Artistic tungsten-to-neutral blend, not a strict CCT conversion.
    warm = np.array([1.0, 0.78, 0.52], dtype=np.float32)
    neutral = np.array([1.0, 0.96, 0.90], dtype=np.float32)
    t = float(np.clip(warmth, 0.0, 1.0))
    return (1.0 - t) * neutral + t * warm


def compress_added_highlights(base_linear: np.ndarray, lit_linear: np.ndarray, rolloff: float) -> np.ndarray:
    """Compress only the added light, keeping the original RGB as the anchor.

    Whole-frame tone mapping is too destructive for a webcam relighting demo: it
    changes the first frame even before the virtual light does anything useful.
    This shoulder leaves the base image intact and only rolls off extra light
    above the original pixel value.
    """
    strength = float(np.clip(rolloff, 0.0, 1.0))
    if strength <= 1e-4:
        return lit_linear

    delta = np.maximum(lit_linear - base_linear, 0.0)
    headroom = np.maximum(1.0 - base_linear, 0.04)
    soft_limit = headroom * (1.70 - 0.55 * strength) + 0.04
    compressed_delta = soft_limit * (1.0 - np.exp(-delta / np.maximum(soft_limit, 1e-6)))
    mixed_delta = (1.0 - strength) * delta + strength * compressed_delta
    return base_linear + mixed_delta


def estimate_hand_occlusion(depth: np.ndarray, light: LightState, hand: HandState | None) -> float:
    """Estimate whether the palm is physically covering the visible bulb.

    This is intentionally a lightweight screen-space approximation. It uses
    only the MediaPipe palm hull plus normalized DINO depth. The source
    brightness remains constant; this factor represents camera-view occlusion
    of the bulb/key light, not a hand-triggered on/off state.
    """
    if (
        hand is None
        or not hand.detected
        or hand.pinching
        or light.grabbed
        or len(hand.landmarks) <= max(_PALM_LANDMARK_INDICES)
    ):
        return 0.0

    h, w = depth.shape[:2]
    palm_points = []
    for index in _PALM_LANDMARK_INDICES:
        px, py = hand.landmarks[index]
        palm_points.append(
            [
                int(np.clip(px, 0.0, 1.0) * (w - 1)),
                int(np.clip(py, 0.0, 1.0) * (h - 1)),
            ]
        )
    palm_points_arr = np.asarray(palm_points, dtype=np.int32)
    if abs(cv2.contourArea(palm_points_arr)) < 12.0:
        return 0.0

    palm_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(palm_mask, cv2.convexHull(palm_points_arr), 255)

    cx = int(np.clip(light.x, 0.0, 1.0) * (w - 1))
    cy = int(np.clip(light.y, 0.0, 1.0) * (h - 1))
    bulb_radius_px = int(np.clip(8 + 44 * float(light.radius), 8, 44))
    bulb_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(bulb_mask, (cx, cy), bulb_radius_px, 255, -1, lineType=cv2.LINE_AA)

    bulb_area = max(cv2.countNonZero(bulb_mask), 1)
    overlap = cv2.countNonZero(cv2.bitwise_and(palm_mask, bulb_mask)) / float(bulb_area)
    if overlap < 0.03:
        return 0.0

    surface_z = surface_from_depth(depth)
    hand_values = surface_z[palm_mask > 0]
    if hand_values.size == 0:
        return 0.0

    # In this normalized camera space, larger z means closer to camera. The
    # light's z is artistic and can sit slightly beyond the normalized surface
    # range, so use a tolerance band instead of a brittle exact comparison.
    hand_z = float(np.percentile(hand_values, 85.0))
    light_z = float(np.clip(light.z, 0.0, 1.5))
    front_factor = _smoothstep_scalar(light_z - 0.42, light_z - 0.18, hand_z)
    coverage = _smoothstep_scalar(0.03, 0.40, float(overlap))
    return float(np.clip(coverage * front_factor, 0.0, 1.0))


def relight(rgb: np.ndarray, depth: np.ndarray, light: LightState) -> np.ndarray:
    rgb = ensure_rgb_uint8(rgb)
    rgb_h, rgb_w = rgb.shape[:2]
    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape[:2]
    image_srgb = rgb.astype(np.float32) / 255.0
    image = srgb_to_linear(image_srgb)
    surface_z = surface_from_depth(depth)
    normals = surface_normals_from_depth(depth)

    surface_x, surface_y, aspect = _surface_grid(w, h)

    light_x = (float(light.x) - 0.5) * aspect
    light_y = float(light.y) - 0.5
    light_z = float(np.clip(light.z, 0.0, 1.5))
    light_size = float(np.clip(light.radius, 0.12, 0.9))
    influence_range = float(np.clip(light.falloff_range, 0.25, 2.2))
    key_visibility = 1.0 - 0.70 * float(np.clip(light.occlusion, 0.0, 1.0))

    # Convert the normalized depth surface into a coarse pinhole-camera world.
    # Larger surface_z means closer to camera; view_depth grows away from camera.
    # This makes Z separation materially affect the lamp: moving the light in X/Y
    # no longer paints the same-sized blob on foreground and background.
    view_depth = np.clip(1.58 - surface_z, 0.22, 1.75)
    light_view_depth = float(np.clip(1.58 - light_z, 0.16, 1.45))
    world_x = surface_x * view_depth
    world_y = surface_y * view_depth
    light_world_x = light_x * light_view_depth
    light_world_y = light_y * light_view_depth

    dx = world_x - light_world_x
    dy = world_y - light_world_y
    dz_world = view_depth - light_view_depth
    ldx = -dx
    ldy = -dy
    ldz_surface = np.maximum(light_z - surface_z, 0.03)
    screen_dist = np.sqrt(dx * dx + dy * dy)
    dist3 = np.sqrt(dx * dx + dy * dy + (1.45 * dz_world) ** 2)

    # Finite local sphere-light approximation in pseudo-3D. There is no
    # explicit circular lighting mask here: the visible shape comes from 3D
    # distance, depth separation, coarse surface orientation and foreground
    # visibility. This is less controllable than a radial gradient, but it avoids
    # the "Photoshop circle pasted on top" look.
    radius_scale = 0.86 + 0.20 * influence_range
    falloff_radius = (0.105 + 0.340 * light_size) * radius_scale
    z_radius = (0.120 + 0.360 * light_size) * radius_scale
    falloff = 1.0 / (1.0 + (dist3 / max(falloff_radius, 1e-6)) ** 3.6)
    z_transport = 1.0 / (1.0 + (np.maximum(dz_world, 0.0) / max(z_radius, 1e-6)) ** 2.6)
    foreground_bonus = 0.74 + 0.18 * np.clip(surface_z, 0.0, 1.15)
    visibility = depth_visibility_from_light(surface_z, light.x, light.y, light_size, held_by_hand=light.grabbed)

    # Screen distance is used only for drawing the self-emissive lamp core, not
    # for defining the surface-lighting footprint.
    marker_dx = surface_x - light_x
    marker_dy = surface_y - light_y
    marker_dist = np.sqrt(marker_dx * marker_dx + marker_dy * marker_dy)
    emissive_core_radius = max(0.012 + 0.036 * light_size, 1e-6)
    emissive_bloom_radius = max(0.026 + 0.072 * light_size, 1e-6)
    emissive_core = np.exp(-0.5 * (marker_dist / emissive_core_radius) ** 2)
    emissive_bloom = np.exp(-0.5 * (marker_dist / emissive_bloom_radius) ** 2)

    light_len = np.maximum(np.sqrt(ldx * ldx + ldy * ldy + ldz_surface * ldz_surface), 1e-6)
    light_dir_x = ldx / light_len
    light_dir_y = ldy / light_len
    light_dir_z = ldz_surface / light_len
    ndotl = normals[:, :, 0] * light_dir_x + normals[:, :, 1] * light_dir_y + normals[:, :, 2] * light_dir_z
    wrap = float(np.clip(0.18 + 0.50 * float(light.wrap), 0.18, 0.72))
    diffuse = np.clip((ndotl + wrap) / (1.0 + wrap), 0.0, 1.0)
    diffuse = 0.10 + 0.90 * diffuse

    normal_variation = np.sqrt(normals[:, :, 0] ** 2 + normals[:, :, 1] ** 2)
    edge_breakup = 1.0 - 0.18 * np.clip(normal_variation / 0.75, 0.0, 1.0)

    key = falloff * z_transport * visibility * diffuse * foreground_bonus * edge_breakup
    blur_sigma = 0.55 + 1.25 * light_size
    key = cv2.GaussianBlur(key.astype(np.float32), (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    key = np.clip(key, 0.0, 1.0) * key_visibility

    # Fill is also local. It softens the sphere light, but cannot re-expose the
    # whole frame when the brightness slider is pushed high.
    fill_base = cv2.GaussianBlur(key.astype(np.float32), (0, 0), sigmaX=blur_sigma * 1.6, sigmaY=blur_sigma * 1.6)
    fill = (
        key_visibility
        * float(np.clip(light.fill, 0.0, 0.6))
        * np.clip(fill_base, 0.0, 1.0)
        * (0.92 + 0.08 * surface_z)
    )
    emission_core = np.clip(emissive_core * key_visibility, 0.0, 1.0).astype(np.float32)
    emission_bloom = np.clip(emissive_bloom * key_visibility, 0.0, 1.0).astype(np.float32)

    if (h, w) != (rgb_h, rgb_w):
        key = cv2.resize(key, (rgb_w, rgb_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        fill = cv2.resize(fill, (rgb_w, rgb_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        emission_core = cv2.resize(emission_core, (rgb_w, rgb_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        emission_bloom = cv2.resize(emission_bloom, (rgb_w, rgb_h), interpolation=cv2.INTER_LINEAR).astype(np.float32)

    intensity = float(np.clip(light.intensity, 0.0, 30.0))
    exposure = float(np.clip(light.exposure, 0.2, 3.0))
    # Slider is intentionally wide. Map it nonlinearly so 0-3 remains usable,
    # while 10-30 can visibly overpower normal webcam exposure like a real lamp.
    effect_strength = exposure * (0.75 * intensity + 0.045 * intensity * intensity)
    fill *= effect_strength
    local_ambient = float(np.clip(light.ambient, 0.0, 1.0))
    light_color = light_color_from_warmth(light.warmth)

    # Dark low-albedo regions should not turn into gray fog when the lamp gets
    # strong. This keeps black clothing/backgrounds closer to real reflectance
    # while still letting faces, wood, walls and other brighter materials respond.
    luma = 0.2126 * image[:, :, 0] + 0.7152 * image[:, :, 1] + 0.0722 * image[:, :, 2]
    material_response = 0.46 + 0.54 * smoothstep(0.018, 0.34, luma)

    key_strength = effect_strength * key * material_response
    fill *= material_response
    neutral_gain = 0.92 * key_strength + 0.16 * fill + 0.018 * local_ambient * fill
    relit = image * (1.0 + neutral_gain[:, :, None])

    # Visible source bloom: small white-hot core plus a warmer surrounding halo,
    # similar to a real lamp captured by a webcam. This is independent from the
    # surface illumination above and remains strictly local.
    white_hot = np.array([1.0, 0.96, 0.88], dtype=np.float32)
    relit += (
        effect_strength
        * (
            0.030 * emission_core[:, :, None] * white_hot[None, None, :]
            + 0.006 * emission_bloom[:, :, None] * light_color[None, None, :]
        )
    )

    # Warmth is carried by the added light, not by subtracting color from the
    # original image. This avoids orange/gray skin and preserves webcam color.
    warm_add = (
        key_strength[:, :, None]
        * light_color[None, None, :]
        * (0.026 + 0.026 * float(np.clip(light.warmth, 0.0, 1.0)))
    )
    relit += warm_add
    relit = np.maximum(relit, image)
    relit = compress_added_highlights(image, relit, light.highlight_rolloff)

    out = linear_to_srgb(relit)
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


def _add_soft_glow(
    image: np.ndarray,
    center: tuple[int, int],
    radius_px: int,
    color: tuple[int, int, int],
    strength: float,
    blur_scale: float,
) -> np.ndarray:
    h, w = image.shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    cv2.circle(mask, center, max(1, radius_px), 1.0, -1, lineType=cv2.LINE_AA)
    sigma = max(1.0, radius_px * blur_scale)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=sigma, sigmaY=sigma)
    max_value = float(mask.max())
    if max_value > 1e-6:
        mask /= max_value
    color_arr = np.asarray(color, dtype=np.float32)
    out = image.astype(np.float32) + mask[:, :, None] * color_arr[None, None, :] * float(strength)
    return np.clip(out, 0, 255).astype(np.uint8)


def _add_soft_bulb(
    image: np.ndarray,
    center: tuple[int, int],
    radius_px: int,
    color: tuple[int, int, int],
    visible: float,
) -> np.ndarray:
    h, w = image.shape[:2]
    cx, cy = center
    x0 = max(0, cx - radius_px - 2)
    x1 = min(w, cx + radius_px + 3)
    y0 = max(0, cy - radius_px - 2)
    y1 = min(h, cy + radius_px + 3)
    if x0 >= x1 or y0 >= y1:
        return image

    yy, xx = np.mgrid[y0:y1, x0:x1]
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / max(radius_px, 1)
    disk = np.clip(1.0 - rr, 0.0, 1.0).astype(np.float32)
    disk = disk * disk * (3.0 - 2.0 * disk)

    # Offset highlight makes the bulb read as a sphere rather than a flat icon.
    hx = cx - 0.28 * radius_px
    hy = cy - 0.34 * radius_px
    highlight = np.exp(-(((xx - hx) ** 2 + (yy - hy) ** 2) / max((0.38 * radius_px) ** 2, 1.0))).astype(np.float32)
    alpha = np.clip((0.18 * disk + 0.16 * highlight) * visible, 0.0, 0.42)

    patch = image[y0:y1, x0:x1].astype(np.float32)
    color_arr = np.asarray(color, dtype=np.float32)
    bulb = patch * (1.0 - alpha[:, :, None]) + color_arr[None, None, :] * alpha[:, :, None]
    image = image.copy()
    image[y0:y1, x0:x1] = np.clip(bulb, 0, 255).astype(np.uint8)
    return image


def draw_overlay(image: np.ndarray, light: LightState, hand: HandState | None = None) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    cx = int(np.clip(light.x, 0.0, 1.0) * (w - 1))
    cy = int(np.clip(light.y, 0.0, 1.0) * (h - 1))
    visible = 1.0 - 0.85 * float(np.clip(light.occlusion, 0.0, 1.0))
    color = (255, 230, 105) if light.grabbed else (255, 230, 150)
    radius_px = int(np.clip(5 + 24 * float(light.radius), 8, 28))

    if visible > 0.02:
        out = _add_soft_glow(
            out,
            (cx, cy),
            radius_px * 2,
            color,
            strength=(0.010 + 0.040 * visible),
            blur_scale=0.48,
        )
        out = _add_soft_bulb(out, (cx, cy), radius_px, color, visible)
        if light.grabbed:
            ring = out.copy()
            cv2.circle(ring, (cx, cy), radius_px, color, 1, lineType=cv2.LINE_AA)
            out = cv2.addWeighted(ring, 0.52, out, 0.48, 0.0)

    return out
