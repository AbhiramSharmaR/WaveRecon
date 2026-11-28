"""Waffle-mode projection, constraint basis and content metric.

The waffle mode is the checkerboard phase pattern on the Fried grid.  It lies
in the null space of ``Gamma``, so slopes alone cannot observe it.  The
functions here provide the basis used by the ``off``, ``project_out`` and
``constrain`` options.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from shwfs.config import SensorConfig

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def waffle_basis(
    sensor: SensorConfig,
    mask: BoolArray | None = None,
    *,
    normalize: bool = True,
) -> FloatArray:
    """Return the checkerboard waffle basis on the Fried grid.

    The basis is normalised to unit Euclidean norm by default so that the
    content metric is simply the absolute inner product divided by the phase
    norm.
    """
    side = sensor.pupil_grid_nodes
    rows, columns = np.indices((side, side))
    basis = (-1.0) ** (rows + columns)
    if mask is not None:
        if mask.shape != basis.shape:
            raise ValueError("mask must match the Fried grid")
        basis = basis * mask
    if normalize:
        norm = np.linalg.norm(basis)
        if norm > 0:
            basis = basis / norm
    return basis


def waffle_content(phase: FloatArray, basis: FloatArray) -> float:
    """Return the normalised absolute waffle content of a phase map.

    The value is ``|<phase, basis>| / ||phase||``.  With a unit-norm basis it
    is the magnitude of the waffle coefficient divided by the phase norm.
    """
    if phase.shape != basis.shape:
        raise ValueError("phase and basis must have the same shape")
    phase_norm = float(np.linalg.norm(phase))
    if phase_norm == 0.0:
        return 0.0
    return float(abs(np.vdot(phase, basis)) / phase_norm)


def project_out_waffle(phase: FloatArray, basis: FloatArray) -> FloatArray:
    """Remove the component of ``phase`` along ``basis``."""
    if phase.shape != basis.shape:
        raise ValueError("phase and basis must have the same shape")
    denominator = float(np.vdot(basis, basis))
    if denominator == 0.0:
        raise ValueError("waffle basis has zero norm")
    coefficient = np.vdot(basis, phase) / denominator
    return phase - coefficient * basis


def waffle_constraint(sensor: SensorConfig, *, weight: float = 1.0) -> FloatArray:
    """Return a one-row constraint matrix for the zonal normal equations.

    Pass the result to :func:`shwfs.reconstruction.zonal.build_zonal_reconstructor`
    with ``constraints=...``.  The constraint target is zero.
    """
    if weight <= 0:
        raise ValueError("weight must be positive")
    return np.sqrt(weight) * waffle_basis(sensor).ravel()[None, :]
