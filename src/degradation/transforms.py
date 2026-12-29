"""Reusable synthetic visual degradation transforms for robustness testing."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def apply_fog(
    image: np.ndarray,
    severity: float = 0.78,
    airlight: float = 215.0,
    blur_sigma: float = 1.6,
) -> np.ndarray:
    """Apply synthetic atmospheric fog (contrast-reducing veil + mild scatter blur)."""
    severity = float(np.clip(severity, 0.0, 0.98))
    img_f = image.astype(np.float32)
    if blur_sigma > 0.0:
        img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)

    h, _ = img_f.shape[:2]
    y_grad = np.linspace(0.92, 1.08, h, dtype=np.float32)[:, None]
    alpha = np.clip(severity * y_grad, 0.0, 0.98)
    if img_f.ndim == 3:
        alpha = alpha[:, :, None]

    fogged = img_f * (1.0 - alpha) + airlight * alpha
    return np.clip(fogged, 0.0, 255.0).astype(np.uint8)


def apply_low_light(
    image: np.ndarray,
    gain: float = 0.28,
    gamma: float = 2.6,
    noise_std: float = 11.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply synthetic low-light exposure drop, gamma darkening, and sensor noise."""
    if rng is None:
        rng = np.random.default_rng(42)

    img_norm = np.clip(image.astype(np.float32) / 255.0, 0.0, 1.0)
    dark = np.power(img_norm, gamma) * gain * 255.0
    if noise_std > 0.0:
        noise = rng.normal(0.0, noise_std, size=dark.shape).astype(np.float32)
        dark = dark + noise
    return np.clip(dark, 0.0, 255.0).astype(np.uint8)


def apply_fog_and_low_light(
    image: np.ndarray,
    fog_severity: float = 0.78,
    low_light_gain: float = 0.28,
    gamma: float = 2.6,
    noise_std: float = 12.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply combined fog + low-light degradation."""
    fogged = apply_fog(image, severity=fog_severity, airlight=210.0, blur_sigma=1.8)
    return apply_low_light(
        fogged,
        gain=low_light_gain,
        gamma=gamma,
        noise_std=noise_std,
        rng=rng,
    )


def apply_motion_blur(
    image: np.ndarray,
    kernel_size: int = 19,
    angle_deg: float = 15.0,
    intensity_scale: float = 0.80,
    noise_std: float = 6.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Apply directional linear motion blur + mild darkening and sensor noise."""
    if rng is None:
        rng = np.random.default_rng(42)
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1
    kernel = np.zeros((k, k), dtype=np.float32)
    kernel[k // 2, :] = 1.0
    center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
    rot = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    ksum = float(np.sum(kernel))
    if ksum > 1e-8:
        kernel /= ksum

    blurred = cv2.filter2D(image.astype(np.float32), -1, kernel) * float(intensity_scale)
    if noise_std > 0.0:
        blurred = blurred + rng.normal(0.0, noise_std, size=blurred.shape).astype(np.float32)
    return np.clip(blurred, 0.0, 255.0).astype(np.uint8)


def apply_camera_blackout(
    image: np.ndarray,
    intensity_scale: float = 0.03,
    noise_std: float = 2.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Simulate camera occlusion / blackout with low-level readout noise."""
    if rng is None:
        rng = np.random.default_rng(42)
    out = image.astype(np.float32) * float(intensity_scale)
    if noise_std > 0.0:
        out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def apply_depth_aware_fog_stereo(
    img_l: np.ndarray,
    img_r: np.ndarray,
    fx: float,
    baseline_m: float,
    beta: float = 0.45,
    airlight: float = 215.0,
    low_light_gain: float = 0.45,
    gamma: float = 1.8,
    noise_std: float = 8.0,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Physically motivated Koschmieder depth-aware fog using StereoBM disparity:
    I_fog = I * exp(-beta * d) + A * (1 - exp(-beta * d))."""
    if rng is None:
        rng = np.random.default_rng(42)
    stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)
    disp = stereo.compute(img_l, img_r).astype(np.float32) / 16.0
    valid = disp > 1.0
    depth = np.full(img_l.shape, 4.0, dtype=np.float32)
    depth[valid] = np.clip((fx * baseline_m) / disp[valid], 0.3, 10.0)
    depth = cv2.GaussianBlur(depth, (15, 15), 4.0)
    trans = np.exp(-float(beta) * depth)

    def _corrupt(im: np.ndarray, t_map: np.ndarray) -> np.ndarray:
        f = im.astype(np.float32) * t_map + float(airlight) * (1.0 - t_map)
        return apply_low_light(
            np.clip(f, 0.0, 255.0).astype(np.uint8),
            gain=low_light_gain, gamma=gamma, noise_std=noise_std, rng=rng,
        )

    # Shift transmission slightly for right camera consistency
    return _corrupt(img_l, trans), _corrupt(img_r, trans)
