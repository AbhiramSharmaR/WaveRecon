"""Provisional deformable-mirror model.

The influence function is a **placeholder** Gaussian:

    H[i, k] = exp(-||r_i - r_k||**2 / (2 sigma**2))
    coupling = exp(-pitch**2 / (2 sigma**2))

so the configured ``coupling`` is the response at the nearest neighbour.  This
is not a measured interaction matrix.  The model is used only to validate the
command-matrix algebra and the coupling-aware actuator map.

All commands are wavefront values in radians.  No hardware is accessed.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from shwfs.actuators.influence import (
    actuator_positions,
    actuator_sigma,
)
from shwfs.actuators.influence import (
    build_influence_matrix as influence_matrix,
)

FloatArray = NDArray[np.float64]

__all__ = [
    "actuator_positions",
    "actuator_sigma",
    "influence_matrix",
    "poke_phase",
    "fit_commands",
    "simulate_correction",
]


def poke_phase(H: FloatArray, actuator_index: int, amplitude: float) -> FloatArray:
    """Return the phase map produced by a single actuator poke."""
    if not 0 <= actuator_index < H.shape[1]:
        raise ValueError("actuator_index out of range")
    return amplitude * H[:, actuator_index]


def fit_commands(
    phase_nodes: FloatArray, H: FloatArray, regularization: float
) -> tuple[FloatArray, FloatArray]:
    """Fit actuator commands to a target phase map.

    Returns ``(commands, C)`` where ``C`` is the regularised command matrix
    ``(H^T H + alpha I)^-1 H^T``.  The caller is responsible for stroke
    limiting; see :mod:`shwfs.actuators.commands`.
    """
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    target = phase_nodes.ravel()
    if target.shape[0] != H.shape[0]:
        raise ValueError(
            f"phase has {target.shape[0]} nodes but influence matrix has {H.shape[0]}"
        )
    normal = H.T @ H + regularization * np.eye(H.shape[1])
    command_matrix = np.linalg.solve(normal, H.T)
    commands = command_matrix @ target
    return commands, command_matrix


def simulate_correction(
    phase_nodes: FloatArray, commands: FloatArray, H: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return ``(residual, dm_phase)`` for a commanded DM phase."""
    if commands.shape[0] != H.shape[1]:
        raise ValueError(
            f"expected {H.shape[1]} commands, got {commands.shape[0]}"
        )
    dm_phase = (H @ commands).reshape(phase_nodes.shape)
    return phase_nodes - dm_phase, dm_phase
