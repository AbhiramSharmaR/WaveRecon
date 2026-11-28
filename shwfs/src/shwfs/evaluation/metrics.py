"""Evaluation metrics for reconstruction and turbulence estimates.

All functions are deliberately small and explicit.  They return ``nan`` for an
empty or fully masked comparison rather than inventing a value.  Wavefront
maps are in optical-phase radians; centroids are in detector pixels.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

__all__ = [
    "rms",
    "centroid_rms",
    "centroid_rms_components",
    "wavefront_rms",
    "zernike_coefficient_rms",
    "waffle_projection",
    "residual_wavefront_rms",
    "r0_relative_error",
    "tau0_relative_error",
    "prediction_rms",
]


def _selected(array: FloatArray, mask: BoolArray | None) -> FloatArray:
    values = np.asarray(array, dtype=np.float64)
    if mask is None:
        return values.ravel()
    if mask.shape != values.shape:
        raise ValueError("mask must match the array shape")
    return values[mask]


def rms(values: FloatArray, mask: BoolArray | None = None) -> float:
    """Return the root-mean-square of the selected finite values."""
    selected = _selected(values, mask)
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(selected * selected)))


def centroid_rms(
    estimated: FloatArray,
    truth: FloatArray,
    valid: BoolArray | None = None,
) -> float:
    """Return the two-axis centroid RMS in pixels."""
    estimate = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError("estimated and truth centroids must have the same shape")
    if estimate.shape[-1] != 2:
        raise ValueError("centroids must have a trailing size-2 axis")
    difference = estimate - reference
    if valid is not None:
        if valid.shape != estimate.shape[:-1]:
            raise ValueError("valid mask must match the centroid grid")
        difference = difference[valid]
    else:
        difference = difference.reshape(-1, 2)
    difference = difference[np.all(np.isfinite(difference), axis=1)]
    if difference.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(difference * difference)))


def centroid_rms_components(
    estimated: FloatArray,
    truth: FloatArray,
    valid: BoolArray | None = None,
) -> tuple[float, float]:
    """Return ``(x_rms, y_rms)`` centroid errors in pixels."""
    estimate = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError("estimated and truth centroids must have the same shape")
    difference = estimate - reference
    if valid is not None:
        if valid.shape != estimate.shape[:-1]:
            raise ValueError("valid mask must match the centroid grid")
        difference = difference[valid]
    else:
        difference = difference.reshape(-1, 2)
    difference = difference[np.all(np.isfinite(difference), axis=1)]
    if difference.size == 0:
        return (float("nan"), float("nan"))
    return (
        float(np.sqrt(np.mean(difference[:, 0] ** 2))),
        float(np.sqrt(np.mean(difference[:, 1] ** 2))),
    )


def wavefront_rms(
    estimated: FloatArray,
    truth: FloatArray,
    mask: BoolArray | None = None,
) -> float:
    """Return the RMS wavefront difference in radians."""
    estimate = np.asarray(estimated, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError("estimated and truth wavefronts must have the same shape")
    return rms(estimate - reference, mask)


def zernike_coefficient_rms(estimated: FloatArray, truth: FloatArray) -> float:
    """Return the RMS Zernike-coefficient difference in radians."""
    estimate = np.asarray(estimated, dtype=np.float64).ravel()
    reference = np.asarray(truth, dtype=np.float64).ravel()
    if estimate.shape != reference.shape:
        raise ValueError("coefficient vectors must have the same length")
    return rms(estimate - reference)


def waffle_projection(phase: FloatArray, basis: FloatArray) -> float:
    """Return the normalised absolute waffle content of a phase map."""
    from shwfs.reconstruction.waffle import waffle_content

    return waffle_content(np.asarray(phase, dtype=np.float64), basis)


def residual_wavefront_rms(
    phase: FloatArray,
    commands: FloatArray,
    influence: FloatArray,
    mask: BoolArray | None = None,
) -> float:
    """Return the RMS residual after applying ``influence @ commands``."""
    target = np.asarray(phase, dtype=np.float64)
    command = np.asarray(commands, dtype=np.float64)
    matrix = np.asarray(influence, dtype=np.float64)
    if target.size != matrix.shape[0]:
        raise ValueError("phase size does not match the influence matrix")
    if command.shape != (matrix.shape[1],):
        raise ValueError("commands do not match the influence matrix")
    correction = (matrix @ command).reshape(target.shape)
    return rms(target - correction, mask)


def r0_relative_error(estimated: float, truth: float) -> float:
    """Return ``|estimated - truth| / truth`` for a positive truth value."""
    if not np.isfinite(truth) or truth <= 0:
        raise ValueError("truth r0 must be finite and positive")
    if not np.isfinite(estimated):
        return float("nan")
    return float(abs(estimated - truth) / truth)


def tau0_relative_error(estimated: float, truth: float) -> float:
    """Return ``|estimated - truth| / truth`` for a positive truth value."""
    if not np.isfinite(truth) or truth <= 0:
        raise ValueError("truth tau0 must be finite and positive")
    if not np.isfinite(estimated):
        return float("nan")
    return float(abs(estimated - truth) / truth)


def prediction_rms(
    predicted: FloatArray,
    truth: FloatArray,
    mask: BoolArray | None = None,
) -> float:
    """Return the RMS prediction error in the same units as the inputs."""
    estimate = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(truth, dtype=np.float64)
    if estimate.shape != reference.shape:
        raise ValueError("predicted and truth arrays must have the same shape")
    return rms(estimate - reference, mask)
