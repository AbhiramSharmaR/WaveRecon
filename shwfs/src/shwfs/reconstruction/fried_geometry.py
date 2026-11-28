"""Fried geometry: the Gamma matrix and pupil/subaperture masks.

For an ``N x N`` lenslet array the phase grid has ``(N + 1) x (N + 1)``
nodes.  With ``d`` the subaperture size and ``W`` the phase in radians,

    sx[i, j] = 0.5 * (W[i, j+1] + W[i+1, j+1] - W[i, j] - W[i+1, j]) / d
    sy[i, j] = 0.5 * (W[i+1, j] + W[i+1, j+1] - W[i, j] - W[i, j+1]) / d

The slope vector is ordered as all x slopes (row-major) followed by all y
slopes.  ``Gamma`` maps a flattened phase map to that vector.

The checkerboard phase pattern is in the null space of ``Gamma``; it is the
waffle mode.  Piston is also in the null space.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shwfs.config import SensorConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class FriedGeometry:
    """Precomputed Fried geometry for one sensor configuration."""

    gamma: FloatArray
    node_mask: BoolArray
    subaperture_mask: BoolArray
    node_x: FloatArray
    node_y: FloatArray
    subaperture_x: FloatArray
    subaperture_y: FloatArray
    lenslet_count: int

    @property
    def n_nodes(self) -> int:
        """Number of phase nodes per side."""
        return self.lenslet_count + 1

    @property
    def n_slopes(self) -> int:
        """Total number of scalar slopes (x and y)."""
        return 2 * self.lenslet_count * self.lenslet_count

    @property
    def phase_shape(self) -> tuple[int, int]:
        """Shape of a phase map on the Fried grid."""
        return (self.n_nodes, self.n_nodes)


def build_fried_geometry(sensor: SensorConfig) -> FriedGeometry:
    """Build ``Gamma`` and the circular pupil masks.

    The full square lenslet grid is retained in ``Gamma``.  The masks describe
    the physical circular pupil (including an optional central obstruction) and
    are used for metrics and optional node selection, not to change the
    precomputed operator.
    """
    n = sensor.lenslet_count
    nodes = n + 1
    d = sensor.subaperture_size_m
    radius = sensor.pupil_diameter_m / 2.0

    node_coordinates = np.linspace(-radius, radius, nodes)
    node_x, node_y = np.meshgrid(node_coordinates, node_coordinates, indexing="xy")
    node_radius = np.sqrt(node_x**2 + node_y**2)
    node_mask = node_radius <= radius
    if sensor.pupil_obstruction_ratio > 0:
        node_mask &= node_radius >= sensor.pupil_obstruction_ratio * radius

    sub_coordinates = -radius + (np.arange(n) + 0.5) * d
    sub_x, sub_y = np.meshgrid(sub_coordinates, sub_coordinates, indexing="xy")
    sub_radius = np.sqrt(sub_x**2 + sub_y**2)
    subaperture_mask = sub_radius <= radius
    if sensor.pupil_obstruction_ratio > 0:
        subaperture_mask &= sub_radius >= sensor.pupil_obstruction_ratio * radius

    gamma = np.zeros((2 * n * n, nodes * nodes), dtype=np.float64)
    scale = 0.5 / d
    for row in range(n):
        for column in range(n):
            k = row * n + column
            top_left = row * nodes + column
            top_right = row * nodes + column + 1
            bottom_left = (row + 1) * nodes + column
            bottom_right = (row + 1) * nodes + column + 1

            gamma[k, top_right] += scale
            gamma[k, bottom_right] += scale
            gamma[k, top_left] -= scale
            gamma[k, bottom_left] -= scale

            gamma[n * n + k, bottom_left] += scale
            gamma[n * n + k, bottom_right] += scale
            gamma[n * n + k, top_left] -= scale
            gamma[n * n + k, top_right] -= scale

    return FriedGeometry(
        gamma=gamma,
        node_mask=node_mask,
        subaperture_mask=subaperture_mask,
        node_x=node_x,
        node_y=node_y,
        subaperture_x=sub_x,
        subaperture_y=sub_y,
        lenslet_count=n,
    )


def flatten_phase(phase: FloatArray) -> FloatArray:
    """Flatten a ``(N+1, N+1)`` phase map in row-major order."""
    return np.asarray(phase, dtype=np.float64).ravel()


def unflatten_phase(flat: FloatArray, shape: tuple[int, int]) -> FloatArray:
    """Reshape a flattened phase map."""
    return np.asarray(flat, dtype=np.float64).reshape(shape)


def flatten_slopes(slopes: FloatArray) -> FloatArray:
    """Flatten ``(2, N, N)`` slopes to ``[all sx, all sy]``."""
    if slopes.shape[0] != 2 or slopes.ndim != 3:
        raise ValueError("slopes must have shape (2, N, N)")
    return np.concatenate([slopes[0].ravel(), slopes[1].ravel()])


def unflatten_slopes(flat: FloatArray, lenslet_count: int) -> FloatArray:
    """Inverse of :func:`flatten_slopes`."""
    n = lenslet_count
    if flat.shape != (2 * n * n,):
        raise ValueError(f"expected {2 * n * n} slopes, got {flat.shape}")
    return np.stack([flat[: n * n].reshape(n, n), flat[n * n :].reshape(n, n)])
