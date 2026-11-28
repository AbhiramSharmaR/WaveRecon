"""Windowed, thresholded centre-of-gravity centroiding.

The default implementation is pure NumPy.  An optional Numba kernel is
provided for the per-window loop and is used only when ``use_numba=True`` and
Numba is installed; otherwise the NumPy path is taken.  Numba is deliberately
not a required dependency.
"""

from __future__ import annotations

import logging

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

logger = logging.getLogger(__name__)

try:  # pragma: no cover - exercised only when the optional extra is installed
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - the normal test environment
    njit = None  # type: ignore[assignment]
    NUMBA_AVAILABLE = False


if NUMBA_AVAILABLE:  # pragma: no cover - optional acceleration path

    @njit(cache=True)
    def _cog_windows_numba(
        signal: FloatArray, gamma: float
    ) -> tuple[FloatArray, FloatArray]:
        rows, cols, height, width = signal.shape
        local = np.zeros((rows, cols, 2), dtype=np.float64)
        total = np.zeros((rows, cols), dtype=np.float64)
        for row in range(rows):
            for col in range(cols):
                weighted_sum = 0.0
                sum_x = 0.0
                sum_y = 0.0
                for y in range(height):
                    for x in range(width):
                        value = signal[row, col, y, x]
                        if value > 0.0:
                            weight = value**gamma
                            weighted_sum += weight
                            sum_x += weight * x
                            sum_y += weight * y
                if weighted_sum > 0.0:
                    local[row, col, 0] = sum_x / weighted_sum
                    local[row, col, 1] = sum_y / weighted_sum
                else:
                    local[row, col, 0] = (width - 1) / 2.0
                    local[row, col, 1] = (height - 1) / 2.0
                total[row, col] = weighted_sum
        return local, total

else:  # pragma: no cover - the normal test environment
    _cog_windows_numba = None


def cog_centroids(
    image: FloatArray,
    reference: FloatArray,
    *,
    window_radius: int,
    threshold_sigma: float,
    gamma: float,
    background: FloatArray | None = None,
    max_adu: float | None = None,
    edge_margin_px: float = 0.5,
    use_numba: bool = False,
) -> CentroidResult:
    """Compute gamma-corrected centre-of-gravity centroids.

    Parameters
    ----------
    image:
        Detector frame in ADU (or any linear intensity unit).
    reference:
        Nominal spot centres ``(N, N, 2)`` in ``(x, y)`` pixels.  These define
        the search windows and the zero-slope reference.
    window_radius:
        Half-width of the square search window in pixels.
    threshold_sigma:
        Pixels below ``background + threshold_sigma * border_MAD`` are dropped.
    gamma:
        Intensity exponent.  ``gamma=4`` is the provisional fourth-order
        correction; ``gamma=1`` is plain CoG.
    background:
        Optional full-frame background/dark image to subtract first.
    max_adu:
        Saturation level.  Inferred from the dtype for integer images.
    edge_margin_px:
        A centroid this close to a window boundary is flagged as out-of-window.
    use_numba:
        Use the optional Numba kernel when available.
    """
    if image.ndim != 2:
        raise ValueError("image must be two-dimensional")
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    if window_radius < 1:
        raise ValueError("window_radius must be >= 1")
    saturation = max_adu_for_image(image) if max_adu is None else max_adu
    if background is not None:
        if background.shape != image.shape:
            raise ValueError("background shape must match image shape")
        image = np.asarray(image, dtype=np.float64) - background

    window_set = extract_windows(np.asarray(image, dtype=np.float64), reference, window_radius)
    signal, bg, noise, peak, snr, raw_flux = prepare_signal(
        window_set.windows, threshold_sigma
    )

    if use_numba and _cog_windows_numba is not None:  # pragma: no cover - optional
        local, total = _cog_windows_numba(signal, float(gamma))
    else:
        if use_numba:
            logger.debug("Numba requested but unavailable; using the NumPy CoG path")
        weights = signal**gamma
        local, total = centroid_from_weights(weights)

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
        method="cog",
    )
