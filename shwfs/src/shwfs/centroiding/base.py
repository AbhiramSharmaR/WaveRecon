"""Shared window extraction, background/noise estimation and result types.

The centroiding methods all share the same contract:

* a reference centroid per subaperture defines a square search window;
* the window background is the median of its border ring;
* the border-ring MAD gives a robust noise estimate;
* pixels below ``threshold_sigma * noise`` are discarded;
* the final centroid is returned in absolute detector pixels.

Windows that fall partly outside the frame, saturate, or place their centroid
on the window edge are flagged rather than silently accepted.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class CentroidResult:
    """Centroids and per-subaperture quality flags for one frame."""

    centroids: FloatArray
    valid: BoolArray
    snr: FloatArray
    background: FloatArray
    flux: FloatArray
    saturated: BoolArray
    edge: BoolArray
    dark: BoolArray
    method: str


@dataclass(frozen=True)
class WindowSet:
    """Square windows cut around integer reference positions."""

    windows: FloatArray
    centers_int: IntArray
    clipped: BoolArray
    radius: int


def max_adu_for_image(image: NDArray[np.generic]) -> float:
    """Return the saturation level implied by an integer image dtype.

    Floating-point images have no intrinsic ceiling; callers should pass an
    explicit ``max_adu`` for those.
    """
    if np.issubdtype(image.dtype, np.integer):
        return float(np.iinfo(image.dtype).max)
    return float("inf")


def extract_windows(
    image: FloatArray, reference: FloatArray, radius: int
) -> WindowSet:
    """Cut ``(N, N, 2r+1, 2r+1)`` windows around ``reference``.

    The window centre is the rounded reference pixel.  The image is zero-padded
    so edge subapertures still return a full window; ``clipped`` records which
    windows needed padding.
    """
    if radius < 1:
        raise ValueError("radius must be >= 1")
    if reference.ndim != 3 or reference.shape[-1] != 2:
        raise ValueError("reference must have shape (rows, cols, 2)")
    rows, cols = reference.shape[:2]
    height, width = image.shape
    centers_int = np.rint(reference).astype(np.int64)
    clipped = (
        (centers_int[..., 0] - radius < 0)
        | (centers_int[..., 0] + radius >= width)
        | (centers_int[..., 1] - radius < 0)
        | (centers_int[..., 1] + radius >= height)
    )

    padded = np.pad(
        np.asarray(image, dtype=np.float64),
        radius,
        mode="constant",
        constant_values=0.0,
    )
    offsets = np.arange(-radius, radius + 1, dtype=np.int64)
    yy = centers_int[..., 1][:, :, None, None] + radius + offsets[None, None, :, None]
    xx = centers_int[..., 0][:, :, None, None] + radius + offsets[None, None, None, :]
    windows = padded[yy, xx]
    if windows.shape != (rows, cols, 2 * radius + 1, 2 * radius + 1):
        raise RuntimeError("internal window extraction produced an unexpected shape")
    return WindowSet(windows=windows, centers_int=centers_int, clipped=clipped, radius=radius)


def _border_mask(radius: int) -> BoolArray:
    size = 2 * radius + 1
    mask = np.zeros((size, size), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


def window_stats(windows: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(background, noise, peak)`` for a stack of windows.

    ``background`` is the border-ring median and ``noise`` is the robust
    standard deviation ``1.4826 * MAD`` of the same ring.
    """
    if windows.ndim != 4:
        raise ValueError("windows must have shape (rows, cols, height, width)")
    size = windows.shape[-1]
    if windows.shape[-2] != size or size % 2 == 0:
        raise ValueError("windows must be square with an odd side length")
    radius = size // 2
    border = windows[..., _border_mask(radius)]
    background = np.median(border, axis=-1)
    deviation = np.abs(border - background[..., None])
    mad = np.median(deviation, axis=-1)
    noise = 1.4826 * mad
    peak = np.max(windows, axis=(-2, -1))
    return background, noise, peak


def prepare_signal(
    windows: FloatArray, threshold_sigma: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Background-subtract and threshold a stack of windows.

    Returns ``(signal, background, noise, peak, snr, raw_flux)``.  The raw flux
    is measured after background subtraction but before gamma weighting.
    """
    if threshold_sigma < 0:
        raise ValueError("threshold_sigma must be non-negative")
    background, noise, peak = window_stats(windows)
    signal = np.clip(windows - background[..., None, None], 0.0, None)
    threshold = threshold_sigma * noise
    signal = np.where(signal > threshold[..., None, None], signal, 0.0)
    raw_flux = np.sum(signal, axis=(-2, -1))
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(noise > 0, (peak - background) / noise, np.inf)
    snr = np.where((noise <= 0) & (peak <= background), 0.0, snr)
    return signal, background, noise, peak, snr, raw_flux


def centroid_from_weights(weights: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return local centroids ``(rows, cols, 2)`` and total weights.

    Local coordinates are pixel indices in the window, from ``0`` to
    ``2 * radius``.  Empty windows return the window centre.
    """
    if weights.ndim != 4:
        raise ValueError("weights must have shape (rows, cols, height, width)")
    size = weights.shape[-1]
    radius = size // 2
    indices = np.arange(size, dtype=np.float64)
    total = np.sum(weights, axis=(-2, -1))
    safe_total = np.where(total > 0, total, 1.0)
    local_x = np.sum(np.sum(weights, axis=-2) * indices, axis=-1) / safe_total
    local_y = np.sum(np.sum(weights, axis=-1) * indices, axis=-1) / safe_total
    local = np.stack([local_x, local_y], axis=-1)
    local = np.where((total > 0)[..., None], local, float(radius))
    return local, total


def finalize_result(
    local: FloatArray,
    total: FloatArray,
    window_set: WindowSet,
    reference: FloatArray,
    *,
    background: FloatArray,
    noise: FloatArray,
    peak: FloatArray,
    snr: FloatArray,
    raw_flux: FloatArray,
    threshold_sigma: float,
    max_adu: float,
    edge_margin_px: float,
    method: str,
) -> CentroidResult:
    """Convert local window coordinates to absolute centroids and flags."""
    if local.shape != reference.shape:
        raise ValueError("local centroids must match the reference shape")
    radius = window_set.radius
    centroids = np.empty_like(reference, dtype=np.float64)
    centroids[..., 0] = window_set.centers_int[..., 0] + local[..., 0] - radius
    centroids[..., 1] = window_set.centers_int[..., 1] + local[..., 1] - radius

    edge = (
        window_set.clipped
        | (local[..., 0] < edge_margin_px)
        | (local[..., 0] > 2 * radius - edge_margin_px)
        | (local[..., 1] < edge_margin_px)
        | (local[..., 1] > 2 * radius - edge_margin_px)
    )
    saturated = peak >= max_adu - 0.5
    dark = (raw_flux <= 0.0) | (peak <= background + threshold_sigma * noise)
    valid = ~(edge | saturated | dark)

    centroids = np.where(valid[..., None], centroids, reference)
    flux = np.where(total > 0, raw_flux, 0.0)
    return CentroidResult(
        centroids=centroids,
        valid=valid,
        snr=snr,
        background=background,
        flux=flux,
        saturated=saturated,
        edge=edge,
        dark=dark,
        method=method,
    )
