"""DM influence matrix and regularised command matrix.

The influence function is the documented **placeholder** Gaussian model:

    H[i, k] = exp(-||r_i - r_k||**2 / (2 sigma**2))
    coupling = exp(-pitch**2 / (2 sigma**2))

so ``coupling`` is the response at the nearest-neighbour actuator.  This is not
a measured interaction matrix.  The command matrix is the truncated,
regularised SVD inverse of ``H``.  Nothing here talks to hardware.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shwfs.config import DMConfig, SensorConfig

FloatArray = NDArray[np.float64]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InfluenceModel:
    """Precomputed influence matrix and its conditioning diagnostics."""

    matrix: FloatArray
    singular_values: FloatArray
    rank: int
    condition_number: float
    actuator_positions: FloatArray
    sigma_m: float

    @property
    def n_actuators(self) -> int:
        """Number of DM actuators."""
        return self.matrix.shape[1]

    @property
    def n_nodes(self) -> int:
        """Number of Fried phase nodes."""
        return self.matrix.shape[0]


def actuator_sigma(pitch_m: float, coupling: float) -> float:
    """Return the Gaussian width implied by the nearest-neighbour coupling."""
    if pitch_m <= 0:
        raise ValueError("pitch_m must be positive")
    if not 0.0 <= coupling < 1.0:
        raise ValueError("coupling must satisfy 0 <= coupling < 1")
    if coupling <= 1e-9:
        return pitch_m / 100.0
    return pitch_m / np.sqrt(-2.0 * np.log(coupling))


def actuator_positions(dm: DMConfig) -> FloatArray:
    """Return actuator positions ``(N_act, 2)`` in metres, row-major."""
    coordinates = (
        np.arange(dm.actuator_grid) - (dm.actuator_grid - 1) / 2.0
    ) * dm.actuator_pitch_m
    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="xy")
    return np.column_stack([grid_x.ravel(), grid_y.ravel()])


def build_influence_matrix(sensor: SensorConfig, dm: DMConfig) -> FloatArray:
    """Build the placeholder Gaussian influence matrix ``(N_nodes, N_act)``."""
    if dm.influence_model != "gaussian":
        raise NotImplementedError(
            f"influence_model={dm.influence_model!r} is not implemented; "
            "TODO: add a measured or alternative influence model"
        )
    n = sensor.pupil_grid_nodes
    coordinates = np.linspace(
        -sensor.pupil_diameter_m / 2.0,
        sensor.pupil_diameter_m / 2.0,
        n,
    )
    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="xy")
    nodes = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    actuators = actuator_positions(dm)
    sigma = actuator_sigma(dm.actuator_pitch_m, dm.coupling)
    distance_squared = (
        (nodes[:, 0, None] - actuators[None, :, 0]) ** 2
        + (nodes[:, 1, None] - actuators[None, :, 1]) ** 2
    )
    return np.exp(-distance_squared / (2.0 * sigma**2))


def build_influence_model(sensor: SensorConfig, dm: DMConfig) -> InfluenceModel:
    """Build ``H``, its SVD diagnostics, and log the condition number."""
    matrix = build_influence_matrix(sensor, dm)
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    largest = float(singular_values[0]) if singular_values.size else 0.0
    if largest <= 0:
        rank = 0
        condition_number = float("inf")
    else:
        rank = int(np.count_nonzero(singular_values > dm.svd_truncation * largest))
        condition_number = (
            float(largest / singular_values[rank - 1]) if rank > 0 else float("inf")
        )
    sigma = actuator_sigma(dm.actuator_pitch_m, dm.coupling)
    logger.info(
        "DM influence matrix: shape=%s rank=%d condition_number=%.3g sigma=%.6g m",
        matrix.shape,
        rank,
        condition_number,
        sigma,
    )
    return InfluenceModel(
        matrix=matrix,
        singular_values=singular_values,
        rank=rank,
        condition_number=condition_number,
        actuator_positions=actuator_positions(dm),
        sigma_m=sigma,
    )


def build_command_matrix(
    influence_matrix: FloatArray,
    regularization: float,
    svd_truncation: float,
) -> FloatArray:
    """Return the regularised, truncated SVD command matrix ``C``.

    ``C = V diag(s / (s**2 + alpha)) U^T`` for singular values above
    ``svd_truncation * s_max`` and zero otherwise.  ``alpha`` is the configured
    Tikhonov parameter.
    """
    if influence_matrix.ndim != 2:
        raise ValueError("influence_matrix must be two-dimensional")
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    if not 0.0 < svd_truncation < 1.0:
        raise ValueError("svd_truncation must satisfy 0 < value < 1")
    u, singular_values, vt = np.linalg.svd(influence_matrix, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] <= 0:
        raise ValueError("influence_matrix has no non-zero singular values")
    keep = singular_values > svd_truncation * singular_values[0]
    inverse = np.zeros_like(singular_values)
    inverse[keep] = singular_values[keep] / (
        singular_values[keep] ** 2 + regularization
    )
    return (vt.T * inverse) @ u.T
