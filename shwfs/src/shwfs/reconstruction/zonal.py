"""Zonal reconstruction by regularised least squares.

The reconstructor is built once:

    R = (Gamma^T Gamma + alpha I + sum_k w_k c_k c_k^T)^-1 Gamma^T

where optional constraint rows ``c_k`` (for example a waffle basis vector)
carry zero target slope.  The per-frame path is a single matrix-vector product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ZonalReconstructor:
    """Precomputed zonal reconstructor and the operator it was built from."""

    matrix: FloatArray
    gamma: FloatArray
    regularization: float
    n_nodes: int

    @property
    def phase_shape(self) -> tuple[int, int]:
        """Shape of the reconstructed phase map."""
        side = int(round(np.sqrt(self.n_nodes)))
        return (side, side)


def build_zonal_reconstructor(
    gamma: FloatArray,
    regularization: float,
    *,
    constraints: FloatArray | None = None,
    constraint_weight: float = 1.0,
) -> ZonalReconstructor:
    """Build the regularised zonal reconstructor ``R``.

    Parameters
    ----------
    gamma:
        ``(2 N**2, N_nodes)`` Fried slope operator.
    regularization:
        Positive Tikhonov parameter in radians-squared units of the normal
        equations.  It suppresses the unobserved piston/waffle subspace.
    constraints:
        Optional ``(k, N_nodes)`` rows penalised toward zero, for example the
        waffle basis for ``waffle_handling = constrain``.
    constraint_weight:
        Weight applied to the constraint normal equations.
    """
    if regularization <= 0:
        raise ValueError("regularization must be positive")
    if gamma.ndim != 2:
        raise ValueError("gamma must be two-dimensional")
    if constraints is not None:
        if constraints.ndim != 2 or constraints.shape[1] != gamma.shape[1]:
            raise ValueError("constraints must have shape (k, N_nodes)")
        if constraint_weight <= 0:
            raise ValueError("constraint_weight must be positive")

    n_nodes = gamma.shape[1]
    normal = gamma.T @ gamma + regularization * np.eye(n_nodes)
    if constraints is not None:
        normal = normal + constraint_weight * (constraints.T @ constraints)
    matrix = np.linalg.solve(normal, gamma.T)
    return ZonalReconstructor(
        matrix=matrix,
        gamma=gamma,
        regularization=regularization,
        n_nodes=n_nodes,
    )


def reconstruct_zonal(
    slopes: FloatArray,
    reconstructor: ZonalReconstructor,
    *,
    out: FloatArray | None = None,
) -> FloatArray:
    """Reconstruct a phase map from a flattened slope vector.

    ``slopes`` is ordered as all x slopes followed by all y slopes.  The result
    is a ``(N+1, N+1)`` phase map in radians.
    """
    expected = reconstructor.gamma.shape[0]
    if slopes.shape != (expected,):
        raise ValueError(f"expected {expected} slopes, got {slopes.shape}")
    phase = reconstructor.matrix @ slopes
    phase = phase.reshape(reconstructor.phase_shape)
    if out is not None:
        if out.shape != phase.shape:
            raise ValueError("out buffer has the wrong shape")
        out[...] = phase
        return out
    return phase
