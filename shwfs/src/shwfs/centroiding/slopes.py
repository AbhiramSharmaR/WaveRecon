"""Slope extraction, valid-subaperture masks and neighbour replacement.

Centroids are compared with reference spots, converted to wavefront slopes in
radians, and flagged when the corresponding window was dark, saturated or
out-of-window.  Flagged slopes can be replaced by the mean of their valid
8-neighbours; every replacement is counted for the per-frame diagnostics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shwfs.config import SensorConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class SlopeResult:
    """Slopes and validity diagnostics for one frame."""

    slopes: FloatArray
    displacement_px: FloatArray
    valid: BoolArray
    replaced: BoolArray
    n_invalid: int
    n_replaced: int
    n_unreplaced: int
    valid_fraction: float


def _neighbour_mean(
    slopes: FloatArray, valid: BoolArray, row: int, column: int
) -> tuple[FloatArray | None, int]:
    rows, cols = valid.shape
    row_start = max(0, row - 1)
    row_stop = min(rows, row + 2)
    col_start = max(0, column - 1)
    col_stop = min(cols, column + 2)
    neighbour_valid = valid[row_start:row_stop, col_start:col_stop].copy()
    neighbour_valid[row - row_start, column - col_start] = False
    count = int(neighbour_valid.sum())
    if count == 0:
        return None, 0
    block = slopes[:, row_start:row_stop, col_start:col_stop]
    return block[:, neighbour_valid].mean(axis=1), count


def compute_slopes(
    centroids: FloatArray,
    reference: FloatArray,
    sensor: SensorConfig,
    valid: BoolArray,
    *,
    neighbor_replacement: bool = True,
) -> SlopeResult:
    """Return slopes in radians from measured centroids.

    Parameters
    ----------
    centroids, reference:
        ``(N, N, 2)`` arrays in ``(x, y)`` pixels.
    sensor:
        Provides ``rad_per_px``.
    valid:
        ``(N, N)`` mask from the centroiding stage.
    neighbor_replacement:
        Replace invalid slopes with the mean of their valid 8-neighbours.
    """
    if centroids.shape != reference.shape or centroids.shape[-1] != 2:
        raise ValueError("centroids and reference must both have shape (N, N, 2)")
    if valid.shape != centroids.shape[:2]:
        raise ValueError("valid mask shape must match the centroid grid")
    if not np.any(valid):
        displacement = np.zeros_like(centroids)
    else:
        displacement = np.where(valid[..., None], centroids - reference, 0.0)
    slopes = np.moveaxis(displacement, -1, 0) * sensor.rad_per_px
    slopes = np.where(valid[None, :, :], slopes, 0.0)

    replaced = np.zeros_like(valid, dtype=bool)
    n_invalid = int(np.count_nonzero(~valid))
    n_replaced = 0
    if neighbor_replacement and n_invalid:
        rows, cols = valid.shape
        for row in range(rows):
            for column in range(cols):
                if valid[row, column]:
                    continue
                estimate, _ = _neighbour_mean(slopes, valid, row, column)
                if estimate is not None:
                    slopes[:, row, column] = estimate
                    replaced[row, column] = True
                    n_replaced += 1

    n_unreplaced = n_invalid - n_replaced
    return SlopeResult(
        slopes=slopes,
        displacement_px=displacement,
        valid=valid.copy(),
        replaced=replaced,
        n_invalid=n_invalid,
        n_replaced=n_replaced,
        n_unreplaced=n_unreplaced,
        valid_fraction=float(np.mean(valid)),
    )
