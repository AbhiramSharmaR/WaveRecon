"""Fried-parameter estimation from Zernike coefficient variances.

The baseline fit is the naive Kolmogorov/Noll fit:

    var(a_j) = c_j * (D / r0)**(5/3)

where ``c_j`` is the unit-``D/r0`` Noll variance computed in
:mod:`shwfs.reconstruction.modal`.  In log space this is a constant offset
between the measured and theoretical variance curves, so the fit reduces to
the mean log ratio.  The reported uncertainty is the standard error of that
offset propagated to ``r0``.

Cross-coupling between Zernike modes is not corrected in this baseline.  The
corrected variant, :func:`cross_coupling_corrected_r0`, fits a full modal
covariance with a known coupling matrix by maximum likelihood.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from shwfs.reconstruction.modal import noll_variance_unit

FloatArray = NDArray[np.float64]

__all__ = [
    "R0Result",
    "r0_from_variances",
    "r0_from_coefficients",
    "cross_coupling_corrected_r0",
]


@dataclass(frozen=True)
class R0Result:
    """Result of a Fried-parameter fit."""

    r0_m: float
    uncertainty_m: float
    n_modes: int
    n_used_modes: int
    n_frames: int
    valid: bool
    log_offset: float
    residual_scatter: float
    mode_indices: tuple[int, ...]
    message: str


def _invalid_result(
    mode_indices: tuple[int, ...], n_modes: int, n_frames: int, message: str
) -> R0Result:
    return R0Result(
        r0_m=float("nan"),
        uncertainty_m=float("nan"),
        n_modes=n_modes,
        n_used_modes=0,
        n_frames=n_frames,
        valid=False,
        log_offset=float("nan"),
        residual_scatter=float("nan"),
        mode_indices=mode_indices,
        message=message,
    )


def _unit_variances(mode_indices: NDArray[np.int_]) -> FloatArray:
    if mode_indices.size == 0:
        raise ValueError("at least one mode index is required")
    if np.any(mode_indices < 2):
        raise ValueError("Noll piston (j=1) cannot be used in the variance fit")
    table = noll_variance_unit(int(np.max(mode_indices)))
    return np.asarray([table[int(j)] for j in mode_indices], dtype=np.float64)


def r0_from_variances(
    variances: FloatArray,
    pupil_diameter_m: float,
    mode_indices: NDArray[np.int_] | None = None,
    *,
    min_modes: int = 2,
) -> R0Result:
    """Fit ``r0`` to measured Zernike coefficient variances.

    Parameters
    ----------
    variances:
        Measured coefficient variances in radians squared, one per mode.
    pupil_diameter_m:
        Telescope pupil diameter in metres.
    mode_indices:
        Noll indices corresponding to ``variances``.  Defaults to
        ``2, 3, ..., n_modes + 1`` (piston excluded).
    min_modes:
        Minimum number of positive, finite modes required for a valid fit.
    """
    values = np.asarray(variances, dtype=np.float64).ravel()
    if values.size == 0:
        return _invalid_result((), 0, 0, "no modes supplied")
    if pupil_diameter_m <= 0:
        raise ValueError("pupil_diameter_m must be positive")
    if min_modes < 2:
        raise ValueError("min_modes must be >= 2")

    if mode_indices is None:
        indices = np.arange(2, 2 + values.size, dtype=np.int_)
    else:
        indices = np.asarray(mode_indices, dtype=np.int_).ravel()
        if indices.size != values.size:
            raise ValueError("mode_indices and variances must have the same length")
    index_tuple = tuple(int(j) for j in indices)

    unit = _unit_variances(indices)
    usable = np.isfinite(values) & (values > 0) & np.isfinite(unit) & (unit > 0)
    count = int(np.count_nonzero(usable))
    if count < min_modes:
        return _invalid_result(
            index_tuple,
            int(values.size),
            0,
            f"only {count} usable mode(s); need at least {min_modes}",
        )

    log_ratio = np.log(values[usable] / unit[usable])
    log_offset = float(np.mean(log_ratio))
    residual = log_ratio - log_offset
    scatter = float(np.std(residual, ddof=1)) if count > 1 else float("nan")
    sigma_offset = scatter / np.sqrt(count) if np.isfinite(scatter) else float("nan")

    scale = float(np.exp(log_offset))
    r0 = float(pupil_diameter_m * scale ** (-3.0 / 5.0))
    uncertainty = (
        float(r0 * (3.0 / 5.0) * sigma_offset)
        if np.isfinite(sigma_offset)
        else float("nan")
    )
    valid = bool(np.isfinite(r0) and r0 > 0)
    return R0Result(
        r0_m=r0,
        uncertainty_m=uncertainty,
        n_modes=int(values.size),
        n_used_modes=count,
        n_frames=0,
        valid=valid,
        log_offset=log_offset,
        residual_scatter=scatter,
        mode_indices=index_tuple,
        message=f"fit {count} modes",
    )


def r0_from_coefficients(
    coefficients: FloatArray,
    pupil_diameter_m: float,
    mode_indices: NDArray[np.int_] | None = None,
    *,
    ddof: int = 1,
    min_modes: int = 2,
) -> R0Result:
    """Estimate ``r0`` from a Zernike coefficient time series.

    ``coefficients`` has shape ``(n_frames, n_modes)``.  A single frame cannot
    provide a variance, so it returns an invalid result rather than a spurious
    number.
    """
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_modes)")
    if ddof < 0:
        raise ValueError("ddof must be non-negative")
    n_frames = int(values.shape[0])
    if n_frames <= ddof:
        return _invalid_result(
            tuple(range(2, 2 + values.shape[1])),
            int(values.shape[1]),
            n_frames,
            f"need more than {ddof} frame(s) for a variance",
        )
    variances = np.var(values, axis=0, ddof=ddof)
    result = r0_from_variances(
        variances, pupil_diameter_m, mode_indices, min_modes=min_modes
    )
    return replace(result, n_frames=n_frames)


def cross_coupling_corrected_r0(
    coefficients: FloatArray,
    pupil_diameter_m: float,
    mode_indices: NDArray[np.int_] | None = None,
    coupling_matrix: FloatArray | None = None,
    *,
    ddof: int = 1,
    min_modes: int = 2,
) -> R0Result:
    """Fit ``r0`` with a known modal cross-coupling matrix.

    The model is

        ``a_meas = M a_true``
        ``Cov(a_true) = diag(c_j * (D/r0)**(5/3))``
        ``Cov(a_meas) = M diag(...) M.T``

    where ``c_j`` are the Noll unit variances and ``M`` is
    ``coupling_matrix``.  The sample covariance is fitted by Gaussian
    maximum likelihood.  This is the corrected counterpart of the naive
    diagonal log-ratio fit in :func:`r0_from_coefficients`.  If ``M`` is
    omitted, the identity is used and the result is a covariance-based
    baseline rather than a claim that crosstalk was measured.
    """
    from scipy.optimize import minimize_scalar

    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_modes)")
    if pupil_diameter_m <= 0:
        raise ValueError("pupil_diameter_m must be positive")
    if ddof < 0:
        raise ValueError("ddof must be non-negative")
    if min_modes < 2:
        raise ValueError("min_modes must be >= 2")
    n_frames, n_modes = values.shape
    if mode_indices is None:
        indices = np.arange(2, 2 + n_modes, dtype=np.int_)
    else:
        indices = np.asarray(mode_indices, dtype=np.int_).ravel()
        if indices.size != n_modes:
            raise ValueError("mode_indices and coefficients must have matching widths")
    index_tuple = tuple(int(j) for j in indices)
    if n_frames <= ddof + 1:
        return _invalid_result(
            index_tuple,
            n_modes,
            n_frames,
            f"need more than {ddof + 1} frames for a covariance",
        )
    if n_modes < min_modes:
        return _invalid_result(
            index_tuple,
            n_modes,
            n_frames,
            f"only {n_modes} mode(s); need at least {min_modes}",
        )
    unit = _unit_variances(indices)
    coupling = (
        np.eye(n_modes, dtype=np.float64)
        if coupling_matrix is None
        else np.asarray(coupling_matrix, dtype=np.float64)
    )
    if coupling.shape != (n_modes, n_modes):
        raise ValueError(
            f"coupling_matrix must have shape {(n_modes, n_modes)}, got {coupling.shape}"
        )
    if not np.all(np.isfinite(coupling)):
        raise ValueError("coupling_matrix must be finite")
    sample = np.cov(values, rowvar=False, ddof=ddof)
    sample = np.atleast_2d(np.asarray(sample, dtype=np.float64))
    if sample.shape != (n_modes, n_modes):
        raise ValueError("could not form a square sample covariance")

    def model_covariance(log_scale: float) -> FloatArray:
        scale = float(np.exp(log_scale))
        variances = unit * scale
        return (coupling * variances[None, :]) @ coupling.T

    def negative_log_likelihood(log_scale: float) -> float:
        covariance = model_covariance(log_scale)
        sign, logdet = np.linalg.slogdet(covariance)
        if sign <= 0 or not np.isfinite(logdet):
            return float("inf")
        try:
            inverse = np.linalg.inv(covariance)
        except np.linalg.LinAlgError:
            return float("inf")
        value = 0.5 * (n_frames * logdet + n_frames * float(np.trace(sample @ inverse)))
        return value if np.isfinite(value) else float("inf")

    # Optimise the log of the (D/r0)**(5/3) scale.  A wide bounded interval
    # keeps the numerical search well-conditioned; it is not an optical prior.
    optimum = minimize_scalar(
        negative_log_likelihood,
        method="bounded",
        bounds=(-50.0, 50.0),
        options={"xatol": 1.0e-10},
    )
    if not optimum.success or not np.isfinite(optimum.fun):
        return _invalid_result(
            index_tuple, n_modes, n_frames, "covariance maximum-likelihood fit failed"
        )
    log_scale = float(optimum.x)
    scale = float(np.exp(log_scale))
    r0 = float(pupil_diameter_m * scale ** (-3.0 / 5.0))
    if not np.isfinite(r0) or r0 <= 0:
        return _invalid_result(
            index_tuple, n_modes, n_frames, "non-finite r0 from covariance fit"
        )

    step = 1.0e-3
    upper = negative_log_likelihood(log_scale + step)
    lower = negative_log_likelihood(log_scale - step)
    center = negative_log_likelihood(log_scale)
    curvature = (upper - 2.0 * center + lower) / (step * step)
    if np.isfinite(curvature) and curvature > 0:
        sigma_log_scale = float(1.0 / np.sqrt(curvature))
        uncertainty = float(r0 * (3.0 / 5.0) * sigma_log_scale)
    else:
        uncertainty = float("nan")

    model = model_covariance(log_scale)
    denominator = float(np.linalg.norm(sample))
    residual = (
        float(np.linalg.norm(sample - model) / denominator)
        if denominator > 0
        else float("nan")
    )
    return R0Result(
        r0_m=r0,
        uncertainty_m=uncertainty,
        n_modes=n_modes,
        n_used_modes=n_modes,
        n_frames=n_frames,
        valid=bool(np.isfinite(r0) and r0 > 0 and np.isfinite(uncertainty)),
        log_offset=log_scale,
        residual_scatter=residual,
        mode_indices=index_tuple,
        message=(
            "covariance maximum-likelihood fit"
            if coupling_matrix is not None
            else "covariance maximum-likelihood fit with identity coupling"
        ),
    )
