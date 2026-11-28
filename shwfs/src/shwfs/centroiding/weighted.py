"""Gaussian-weighted and iteratively weighted centre-of-gravity centroiding.

Both methods use the same window, background and threshold contract as
:mod:`shwfs.centroiding.cog`.  The Gaussian weight is centred on the current
centroid estimate; IWCoG updates that estimate until the sub-pixel movement is
below a tolerance.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from shwfs.centroiding.base import (
    CentroidResult,
    centroid_from_weights,
    extract_windows,
    finalize_result,
    max_adu_for_image,
    prepare_signal,
)

FloatArray = NDArray[np.float64]


def _gaussian_weight(
    signal: FloatArray, centre_x: FloatArray, centre_y: FloatArray, sigma: float
) -> FloatArray:
    size = signal.shape[-1]
    offsets = np.arange(size, dtype=np.float64)
    dx = offsets[None, None, None, :] - centre_x[..., None, None]
    dy = offsets[None, None, :, None] - centre_y[..., None, None]
    return signal * np.exp(-(dx**2 + dy**2) / (2.0 * sigma**2))


def _run_weighted(
    image: FloatArray,
    reference: FloatArray,
    *,
    window_radius: int,
    threshold_sigma: float,
    weight_sigma_px: float | None,
    background: FloatArray | None,
    max_adu: float | None,
    edge_margin_px: float,
    max_iter: int,
    tolerance_px: float,
    method: str,
) -> CentroidResult:
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if window_radius < 1:
        raise ValueError("window_radius must be >= 1")
    saturation = max_adu_for_image(image) if max_adu is None else max_adu
    if background is not None:
        if background.shape != image.shape:
            raise ValueError("background shape must match image shape")
        image = np.asarray(image, dtype=np.float64) - background
    sigma = window_radius / 2.0 if weight_sigma_px is None else weight_sigma_px
    if sigma <= 0:
        raise ValueError("weight_sigma_px must be positive")
    if max_iter < 1:
        raise ValueError("max_iter must be >= 1")
    if tolerance_px <= 0:
        raise ValueError("tolerance_px must be positive")

    window_set = extract_windows(np.asarray(image, dtype=np.float64), reference, window_radius)
    signal, bg, noise, peak, snr, raw_flux = prepare_signal(
        window_set.windows, threshold_sigma
    )
    rows, cols = reference.shape[:2]
    centre_x = np.full((rows, cols), float(window_radius))
    centre_y = np.full((rows, cols), float(window_radius))
    local = np.stack([centre_x, centre_y], axis=-1)
    total = np.zeros((rows, cols), dtype=np.float64)

    for _ in range(max_iter):
        weights = _gaussian_weight(signal, centre_x, centre_y, sigma)
        local, total = centroid_from_weights(weights)
        shift = np.max(np.abs(local - np.stack([centre_x, centre_y], axis=-1)))
        centre_x = local[..., 0]
        centre_y = local[..., 1]
        if shift < tolerance_px:
            break

    return finalize_result(
        local,
        total,
        window_set,
        reference,
        background=bg,
        noise=noise,
        peak=peak,
        snr=snr,
        raw_flux=raw_flux,
        threshold_sigma=threshold_sigma,
        max_adu=saturation,
        edge_margin_px=edge_margin_px,
        method=method,
    )


def weighted_cog_centroids(
    image: FloatArray,
    reference: FloatArray,
    *,
    window_radius: int,
    threshold_sigma: float,
    weight_sigma_px: float | None = None,
    background: FloatArray | None = None,
    max_adu: float | None = None,
    edge_margin_px: float = 0.5,
) -> CentroidResult:
    """Compute a single-pass Gaussian-weighted CoG.

    ``weight_sigma_px`` defaults to half the window radius.  The weight is
    centred on the geometric window centre, not on a previous frame.
    """
    return _run_weighted(
        image,
        reference,
        window_radius=window_radius,
        threshold_sigma=threshold_sigma,
        weight_sigma_px=weight_sigma_px,
        background=background,
        max_adu=max_adu,
        edge_margin_px=edge_margin_px,
        max_iter=1,
        tolerance_px=1e-12,
        method="weighted",
    )


def iterative_weighted_cog_centroids(
    image: FloatArray,
    reference: FloatArray,
    *,
    window_radius: int,
    threshold_sigma: float,
    weight_sigma_px: float | None = None,
    background: FloatArray | None = None,
    max_adu: float | None = None,
    edge_margin_px: float = 0.5,
    max_iter: int = 5,
    tolerance_px: float = 1.0e-3,
) -> CentroidResult:
    """Compute an iteratively re-centred Gaussian-weighted CoG."""
    return _run_weighted(
        image,
        reference,
        window_radius=window_radius,
        threshold_sigma=threshold_sigma,
        weight_sigma_px=weight_sigma_px,
        background=background,
        max_adu=max_adu,
        edge_margin_px=edge_margin_px,
        max_iter=max_iter,
        tolerance_px=tolerance_px,
        method="iwcog",
    )
