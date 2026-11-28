"""Phased-array receive coil sensitivity modeling and ACS calibration."""
from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from openmri.core.complex import ifft2c, validate_complex_array


def simulate_birdcage_coils(height: int, width: int, num_coils: int = 8) -> NDArray[np.complex128]:
    """Generate normalized complex phased-array coil sensitivity maps (C, H, W)."""
    if num_coils == 1:
        return np.ones((1, height, width), dtype=np.complex128)

    yc = np.linspace(-1.0 + 1.0 / height, 1.0 - 1.0 / height, height)
    xc = np.linspace(-1.0 + 1.0 / width, 1.0 - 1.0 / width, width)
    y, x = np.meshgrid(yc, xc, indexing="ij")

    coils = np.zeros((num_coils, height, width), dtype=np.complex128)
    radius = 1.18
    sigma2 = 0.72

    for c in range(num_coils):
        theta = 2.0 * np.pi * c / num_coils
        cx, cy = radius * np.cos(theta), radius * np.sin(theta)
        dist2 = (x - cx) ** 2 + (y - cy) ** 2
        amp = np.exp(-dist2 / (2.0 * sigma2)) + 0.04
        phase = np.arctan2(y - cy, x - cx) - theta
        coils[c] = amp * np.exp(1j * phase)

    rss = np.sqrt(np.maximum(1e-12, np.sum(np.abs(coils) ** 2, axis=0)))
    return coils / rss[None, :, :]


def estimate_sensitivities_from_acs(
    kspace_coils: NDArray[np.complex128],
    acs_lines: int = 16,
) -> NDArray[np.complex128]:
    """Estimate smooth complex coil sensitivity maps from central ACS k-space lines."""
    k = validate_complex_array(kspace_coils, name="kspace_coils", min_ndim=3)
    _, h, w = k.shape
    half = max(2, acs_lines // 2)
    cy, cx = h // 2, w // 2

    wy = np.zeros(h, dtype=np.float64)
    wx = np.zeros(w, dtype=np.float64)
    y_idx = np.arange(max(0, cy - half), min(h, cy + half + 1))
    x_idx = np.arange(max(0, cx - half), min(w, cx + half + 1))
    wy[y_idx] = 0.5 * (1.0 + np.cos(np.pi * np.abs(y_idx - cy) / max(1, half)))
    wx[x_idx] = 0.5 * (1.0 + np.cos(np.pi * np.abs(x_idx - cx) / max(1, half)))

    window = wy[:, None] * wx[None, :]
    low_res_imgs = ifft2c(k * window[None, :, :])
    rss = np.sqrt(np.sum(np.abs(low_res_imgs) ** 2, axis=0))
    floor = max(1e-8, 0.035 * float(np.max(rss)))
    denom = np.hypot(rss, floor)
    return low_res_imgs / denom[None, :, :]
