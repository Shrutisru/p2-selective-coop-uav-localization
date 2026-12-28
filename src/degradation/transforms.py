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

    # Subtle spatial haze gradient to avoid uniform flat-field artifacts.
    h, w = img_f.shape[:2]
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
    """Apply combined heavy fog + low-light degradation."""
    fogged = apply_fog(image, severity=fog_severity, airlight=210.0, blur_sigma=1.8)
    return apply_low_light(
        fogged,
        gain=low_light_gain,
        gamma=gamma,
        noise_std=noise_std,
        rng=rng,
    )
