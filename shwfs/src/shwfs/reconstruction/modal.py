"""Noll-indexed Zernike basis and Kolmogorov/Noll modal variances.

Conventions
-----------
* Noll single-index ordering, piston at ``j = 1``.
* Unit RMS over the unit disk: ``(1/pi) * integral(Z_j**2) dA = 1``.
* ``m > 0`` uses ``cos(m*theta)``; ``m < 0`` uses ``sin(|m|*theta)``.

The Kolmogorov coefficient variances are computed numerically from the phase
structure function

    D_phi(r) = 6.88 * (r / r0)**(5/3)

rather than hard-coded from memory.  The quadrature is validated in the test
suite against Noll's published values (0.4486, 0.0232 and 0.0062 for
``D/r0 = 1``).  The result is exact for Kolmogorov turbulence and is the
baseline used by :mod:`shwfs.turbulence.r0_estimation`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


# ---------------------------------------------------------------------------
# Noll indexing
# ---------------------------------------------------------------------------


def noll_index(n: int, m: int) -> int:
    """Return the Noll single index for radial order ``n`` and azimuth ``m``.

    Implements the rule from Noll (1976), also tabulated on Wikipedia:
    ``j = n(n+1)/2 + |m| + correction``.
    """
    if n < 0:
        raise ValueError(f"radial order must be >= 0, got {n}")
    if abs(m) > n or (n - abs(m)) % 2:
        raise ValueError(f"invalid Zernike indices n={n}, m={m}")
    if n % 4 in (0, 1):
        extra = 0 if m > 0 else 1
    else:
        extra = 0 if m < 0 else 1
    if m == 0:
        extra = 1
    return n * (n + 1) // 2 + abs(m) + extra


@cache
def noll_to_nm(j: int) -> tuple[int, int]:
    """Inverse of :func:`noll_index` for ``j >= 1``."""
    if j < 1:
        raise ValueError(f"Noll index must be >= 1, got {j}")
    for n in range(0, 256):
        for m in range(-n, n + 1, 2):
            if noll_index(n, m) == j:
                return n, m
    raise ValueError(f"Noll index {j} is out of the supported range")


def nm_to_noll(n: int, m: int) -> int:
    """Alias of :func:`noll_index` for readability."""
    return noll_index(n, m)


# ---------------------------------------------------------------------------
# Zernike polynomials
# ---------------------------------------------------------------------------


def radial_polynomial(n: int, m: int, rho: FloatArray) -> FloatArray:
    """Return the radial Zernike polynomial ``R_n^|m|(rho)``."""
    m = abs(int(m))
    n = int(n)
    if (n - m) % 2:
        return np.zeros_like(rho, dtype=np.float64)
    result = np.zeros_like(rho, dtype=np.float64)
    for s in range((n - m) // 2 + 1):
        coefficient = (-1) ** s * math.factorial(n - s) / (
            math.factorial(s)
            * math.factorial((n + m) // 2 - s)
            * math.factorial((n - m) // 2 - s)
        )
        result += coefficient * rho ** (n - 2 * s)
    return result


def zernike_mode(
    n: int, m: int, rho: FloatArray, theta: FloatArray
) -> FloatArray:
    """Evaluate a Noll-normalised Zernike mode on polar coordinates."""
    if m == 0:
        normalisation = math.sqrt(n + 1.0)
        angular = np.ones_like(theta, dtype=np.float64)
    elif m > 0:
        normalisation = math.sqrt(2.0 * (n + 1.0))
        angular = np.cos(m * theta)
    else:
        normalisation = math.sqrt(2.0 * (n + 1.0))
        angular = np.sin(-m * theta)
    return normalisation * radial_polynomial(n, m, rho) * angular


def zernike_mode_by_index(j: int, rho: FloatArray, theta: FloatArray) -> FloatArray:
    """Evaluate the Noll mode ``j``."""
    n, m = noll_to_nm(j)
    return zernike_mode(n, m, rho, theta)


# ---------------------------------------------------------------------------
# Numerical Kolmogorov/Noll variances
# ---------------------------------------------------------------------------

#: Kolmogorov phase structure-function coefficient for phase in radians.
PHASE_STRUCTURE_COEFF = 6.88


@cache
def noll_variance_unit(j_max: int) -> tuple[float, ...]:
    """Return ``var(a_j) / (D/r0)**(5/3)`` for ``j = 0..j_max``.

    The coefficient covariance is

        <a_j**2> = -(1/pi**2) * integral integral Z_j(u) Z_j(u')
                   * 3.44 * |u-u'|**(5/3) * (R/r0)**(5/3) dA dA'

    with ``R = D/2``.  A 24 x 48 Gauss-Legendre/uniform-theta quadrature is
    sufficient for the first few dozen modes and is checked against Noll's
    published table in the tests.  Piston (``j = 1``) is set to zero.
    """
    if j_max < 1:
        raise ValueError("j_max must be >= 1")

    nr, nt = 24, 48
    nodes, weights_r = np.polynomial.legendre.leggauss(nr)
    rho_nodes = 0.5 * (nodes + 1.0)
    weights_r = 0.5 * weights_r
    theta_nodes = (np.arange(nt) + 0.5) * 2.0 * np.pi / nt
    weights_t = 2.0 * np.pi / nt

    rho_grid, theta_grid = np.meshgrid(rho_nodes, theta_nodes, indexing="ij")
    area_weights = np.outer(weights_r, np.ones(nt)) * weights_t * rho_grid
    rho = rho_grid.ravel()
    theta = theta_grid.ravel()
    weights = area_weights.ravel()

    x = rho * np.cos(theta)
    y = rho * np.sin(theta)
    separation = np.sqrt((x[:, None] - x[None, :]) ** 2 + (y[:, None] - y[None, :]) ** 2)
    kernel = (weights[:, None] * weights[None, :]) * separation ** (5.0 / 3.0)

    variances = np.zeros(j_max + 1, dtype=np.float64)
    prefactor = -(0.5 * PHASE_STRUCTURE_COEFF / np.pi**2) * 0.5 ** (5.0 / 3.0)
    for j in range(2, j_max + 1):
        z = zernike_mode_by_index(j, rho, theta)
        variances[j] = prefactor * float(z @ kernel @ z)
    return tuple(float(value) for value in variances)


def noll_variance(
    j_max: int, r0_m: float, pupil_diameter_m: float
) -> FloatArray:
    """Return Kolmogorov Zernike coefficient variances for a given r0 and D."""
    if r0_m <= 0 or pupil_diameter_m <= 0:
        raise ValueError("r0_m and pupil_diameter_m must be positive")
    unit = np.asarray(noll_variance_unit(j_max), dtype=np.float64)
    return unit * (pupil_diameter_m / r0_m) ** (5.0 / 3.0)


# ---------------------------------------------------------------------------
# Projection helpers
# ---------------------------------------------------------------------------


def zernike_basis(
    x: FloatArray, y: FloatArray, mask: BoolArray, n_modes: int
) -> FloatArray:
    """Return the ``(n_points, n_modes)`` Noll basis on a masked grid.

    ``x`` and ``y`` are normalised pupil coordinates (unit disk), and
    ``n_modes`` counts modes ``j = 2 .. n_modes + 1`` (piston excluded).
    """
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")
    rho = np.sqrt(x[mask] ** 2 + y[mask] ** 2)
    theta = np.arctan2(y[mask], x[mask])
    columns = [
        zernike_mode_by_index(j, rho, theta) for j in range(2, n_modes + 2)
    ]
    return np.column_stack(columns)


def zernike_design_matrix(
    x: FloatArray,
    y: FloatArray,
    pupil_diameter_m: float,
    n_modes: int,
    mask: BoolArray | None = None,
) -> FloatArray:
    """Return the Zernike design matrix on a grid.

    ``x`` and ``y`` are in metres and normalised internally by ``D/2``.  Rows
    correspond to the ``True`` entries of ``mask`` in C order (all grid points
    when ``mask`` is ``None``).
    """
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if pupil_diameter_m <= 0:
        raise ValueError("pupil_diameter_m must be positive")
    if mask is None:
        mask = np.ones(x.shape, dtype=bool)
    if mask.shape != x.shape:
        raise ValueError("mask must match the grid shape")
    return zernike_basis(
        x / (pupil_diameter_m / 2.0),
        y / (pupil_diameter_m / 2.0),
        mask,
        n_modes,
    )


@dataclass(frozen=True)
class ZernikeProjector:
    """Least-squares Zernike projector with a precomputed pseudoinverse.

    The basis and pseudoinverse depend only on the pupil grid and the mode
    count, so they are built once at setup.  The per-frame operation is a
    single ``(n_modes, n_points) @ (n_points,)`` matrix-vector product.
    """

    mask: BoolArray
    basis: FloatArray
    pinv: FloatArray

    @classmethod
    def from_grid(
        cls,
        x: FloatArray,
        y: FloatArray,
        pupil_diameter_m: float,
        n_modes: int,
    ) -> ZernikeProjector:
        if pupil_diameter_m <= 0:
            raise ValueError("pupil_diameter_m must be positive")
        x_norm = x / (pupil_diameter_m / 2.0)
        y_norm = y / (pupil_diameter_m / 2.0)
        mask = x_norm**2 + y_norm**2 <= 1.0
        basis = zernike_basis(x_norm, y_norm, mask, n_modes)
        pinv = np.linalg.pinv(basis, rcond=1e-10)
        return cls(mask=mask, basis=basis, pinv=pinv)

    def coefficients(self, phase: FloatArray) -> FloatArray:
        """Project a phase map (same shape as the grid) onto the basis."""
        if phase.shape != self.mask.shape:
            raise ValueError(
                f"phase shape {phase.shape} does not match mask shape {self.mask.shape}"
            )
        return self.pinv @ phase[self.mask]

    def synthesize(self, coefficients: FloatArray) -> FloatArray:
        """Return the phase map represented by ``coefficients`` (outside mask 0)."""
        if coefficients.shape != (self.basis.shape[1],):
            raise ValueError(
                f"expected {self.basis.shape[1]} coefficients, got {coefficients.shape}"
            )
        result = np.zeros(self.mask.shape, dtype=np.float64)
        result[self.mask] = self.basis @ coefficients
        return result


# ---------------------------------------------------------------------------
# Modal slope reconstructor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModalReconstructor:
    """Precomputed modal slope reconstructor ``Z+``.

    ``basis`` is ``(N_nodes, n_modes)`` with rows in the same row-major order
    as the flattened phase map.  ``zplus`` is ``(n_modes, 2 N**2)``.
    """

    basis: FloatArray
    zplus: FloatArray
    n_modes: int
    mask: BoolArray

    @property
    def phase_shape(self) -> tuple[int, int]:
        """Shape of a phase map on the Fried grid."""
        side = int(round(np.sqrt(self.basis.shape[0])))
        return (side, side)

    def coefficients(self, slopes: FloatArray) -> FloatArray:
        """Return Zernike coefficients from a flattened slope vector."""
        expected = self.zplus.shape[1]
        if slopes.shape != (expected,):
            raise ValueError(f"expected {expected} slopes, got {slopes.shape}")
        return self.zplus @ slopes

    def phase(self, coefficients: FloatArray) -> FloatArray:
        """Return the phase map represented by ``coefficients``."""
        if coefficients.shape != (self.n_modes,):
            raise ValueError(f"expected {self.n_modes} coefficients, got {coefficients.shape}")
        return (self.basis @ coefficients).reshape(self.phase_shape)


def build_modal_reconstructor(
    gamma: FloatArray,
    x: FloatArray,
    y: FloatArray,
    pupil_diameter_m: float,
    n_modes: int,
    *,
    mask: BoolArray | None = None,
    rcond: float = 1e-10,
    slope_crosstalk: FloatArray | None = None,
) -> ModalReconstructor:
    """Build ``Z+`` by least-squares fitting the Zernike slopes to ``Gamma``.

    The design matrix is evaluated on the Fried nodes, mapped through
    ``Gamma``, and pseudoinverted once.  ``mask`` can restrict the fitted nodes
    to the physical pupil; by default every node is used.

    ``slope_crosstalk`` is an optional ``(n_slopes, n_slopes)`` matrix that maps
    true slope vectors to measured slope vectors, ``s_meas = M s_true``.  When
    supplied, the design matrix becomes ``M @ Gamma @ basis``, so the
    pseudoinverse corrects the fit for the known crosstalk rather than
    attributing it to the Zernike modes.  Identity reproduces the standard fit.
    """
    if gamma.ndim != 2:
        raise ValueError("gamma must be two-dimensional")
    n_nodes = gamma.shape[1]
    side = int(round(np.sqrt(n_nodes)))
    if side * side != n_nodes:
        raise ValueError("gamma columns must form a square Fried grid")
    if x.shape != (side, side) or y.shape != (side, side):
        raise ValueError(f"x and y must have shape {(side, side)}")
    if mask is None:
        mask = np.ones((side, side), dtype=bool)
    if mask.shape != (side, side):
        raise ValueError("mask must match the Fried grid")
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1")

    basis = np.zeros((n_nodes, n_modes), dtype=np.float64)
    basis[mask.ravel()] = zernike_design_matrix(
        x, y, pupil_diameter_m, n_modes, mask
    )
    slope_basis = gamma @ basis
    if slope_crosstalk is not None:
        coupling = np.asarray(slope_crosstalk, dtype=np.float64)
        if coupling.shape != (gamma.shape[0], gamma.shape[0]):
            raise ValueError(
                "slope_crosstalk must have shape "
                f"{(gamma.shape[0], gamma.shape[0])}, got {coupling.shape}"
            )
        if not np.all(np.isfinite(coupling)):
            raise ValueError("slope_crosstalk must be finite")
        slope_basis = coupling @ slope_basis

    zplus = np.linalg.pinv(slope_basis, rcond=rcond)
    return ModalReconstructor(
        basis=basis,
        zplus=zplus,
        n_modes=n_modes,
        mask=mask,
    )


def build_crosstalk_aware_modal_reconstructor(
    gamma: FloatArray,
    x: FloatArray,
    y: FloatArray,
    pupil_diameter_m: float,
    n_modes: int,
    slope_crosstalk: FloatArray,
    *,
    mask: BoolArray | None = None,
    rcond: float = 1e-10,
) -> ModalReconstructor:
    """Explicit wrapper for the crosstalk-aware modal fit.

    The crosstalk matrix is required because silently assuming an unknown
    coupling would produce a misleading reconstruction.
    """
    if slope_crosstalk is None:
        raise ValueError("slope_crosstalk is required")
    return build_modal_reconstructor(
        gamma,
        x,
        y,
        pupil_diameter_m,
        n_modes,
        mask=mask,
        rcond=rcond,
        slope_crosstalk=slope_crosstalk,
    )
