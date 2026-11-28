"""Temporal coherence time (tau0) and Greenwood-frequency estimation.

The estimator uses the temporal phase structure function

    D_tau(tau) = <(phi(t + tau) - phi(t))**2>

and fits the Kolmogorov short-lag law

    D_tau(tau) = C_t * (tau / tau0)**(5/3)

over the first few lags.  The fit is deliberately restricted to short lags:
at larger lags the structure function saturates because the phase covariance
is bounded.  ``C_t`` follows from the documented Greenwood relations rather
than being an independent hard-coded number:

    D_phi(r) = 6.88 * (r / r0)**(5/3)
    fG = 0.427 * v / r0
    tau0 = 0.134 / fG = 0.3138 * r0 / v
    D_tau(tau) = 6.88 * (v * tau / r0)**(5/3)
               = 6.88 * (0.134 / 0.427)**(5/3) * (tau / tau0)**(5/3)

so ``C_t ~= 0.997``.  The fit amplitude ``a`` in
``D_tau = a * tau**(5/3)`` gives ``tau0 = (C_t / a)**(3/5)``, and the
Greenwood frequency follows ``fG = 0.134 / tau0``.

The phase series can come from reconstructed phase maps or from Zernike
coefficients projected onto a modal basis.  A slope-based variant,
:func:`estimate_tau0_from_slopes`, integrates each slope map with the FFT
reconstructor and then applies the validated phase structure-function
calibration.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shwfs.config import SensorConfig

FloatArray = NDArray[np.float64]

__all__ = [
    "Tau0Result",
    "temporal_structure_function",
    "fit_tau0_from_structure_function",
    "estimate_tau0",
    "estimate_tau0_from_coefficients",
    "estimate_tau0_from_slopes",
]

#: Kolmogorov phase structure-function coefficient at r = r0.
PHASE_STRUCTURE_COEFF = 6.88
#: Greenwood frequency relation fixed by the requirements: fG = 0.427 v / r0.
GREENWOOD_COEFF = 0.427
#: Greenwood-to-tau0 relation fixed by the requirements: tau0 = 0.134 / fG.
GREENWOOD_TAU0_PRODUCT = 0.134
KOLMOGOROV_EXPONENT = 5.0 / 3.0
#: Coefficient of the temporal structure function when tau is in tau0 units.
TEMPORAL_STRUCTURE_COEFF = PHASE_STRUCTURE_COEFF * (
    GREENWOOD_TAU0_PRODUCT / GREENWOOD_COEFF
) ** KOLMOGOROV_EXPONENT


@dataclass(frozen=True)
class Tau0Result:
    """Result of a temporal structure-function fit."""

    tau0_s: float
    uncertainty_s: float
    greenwood_frequency_hz: float
    valid: bool
    n_fit_lags: int
    n_lags_below_tau0: int
    fitted_slope: float
    message: str
    lags_s: FloatArray
    structure_function: FloatArray


def _invalid_result(
    lags_s: FloatArray,
    structure_function: FloatArray,
    message: str,
    *,
    n_fit_lags: int = 0,
    n_lags_below_tau0: int = 0,
) -> Tau0Result:
    return Tau0Result(
        tau0_s=float("nan"),
        uncertainty_s=float("nan"),
        greenwood_frequency_hz=float("nan"),
        valid=False,
        n_fit_lags=n_fit_lags,
        n_lags_below_tau0=n_lags_below_tau0,
        fitted_slope=float("nan"),
        message=message,
        lags_s=lags_s,
        structure_function=structure_function,
    )


def temporal_structure_function(
    series: FloatArray,
    max_lag: int | None = None,
    *,
    mask: NDArray[np.bool_] | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return lag indices and the temporal structure function.

    Parameters
    ----------
    series:
        Array whose first axis is time.  Trailing dimensions are treated as
        independent spatial samples and averaged over.
    max_lag:
        Largest lag in frames.  Defaults to ``n_frames // 2``.
    mask:
        Optional boolean mask matching the trailing dimensions of ``series``.
        Only masked samples contribute.
    """
    values = np.asarray(series, dtype=np.float64)
    if values.ndim == 0 or values.shape[0] < 2:
        raise ValueError("series must have at least two time samples")
    if mask is not None:
        if values.ndim == 1:
            raise ValueError("mask requires spatial dimensions")
        if mask.shape != values.shape[1:]:
            raise ValueError("mask must match the trailing dimensions of series")
        values = values[:, mask]
    flat = values.reshape(values.shape[0], -1)
    n_frames = flat.shape[0]
    if max_lag is None:
        max_lag = max(1, n_frames // 2)
    if max_lag < 1 or max_lag >= n_frames:
        raise ValueError(f"max_lag must be in [1, {n_frames - 1}]")

    lags = np.arange(1, max_lag + 1, dtype=np.float64)
    structure = np.empty(max_lag, dtype=np.float64)
    for lag in range(1, max_lag + 1):
        difference = flat[lag:] - flat[:-lag]
        structure[lag - 1] = float(np.mean(difference * difference))
    return lags, structure


def fit_tau0_from_structure_function(
    lags_s: FloatArray,
    structure_function: FloatArray,
    *,
    reference_coefficient: float = TEMPORAL_STRUCTURE_COEFF,
    fit_lag_count: int = 3,
    min_fit_lags: int = 2,
    min_lags_below_tau0: int = 2,
) -> Tau0Result:
    """Fit ``tau0`` to a measured temporal structure function.

    Only the first ``fit_lag_count`` positive lags are used for the amplitude
    fit.  This avoids the saturated part of the curve.  The validity flag
    requires at least ``min_lags_below_tau0`` observed lags to lie strictly
    below the fitted ``tau0``.
    """
    lags = np.asarray(lags_s, dtype=np.float64).ravel()
    structure = np.asarray(structure_function, dtype=np.float64).ravel()
    if lags.shape != structure.shape:
        raise ValueError("lags_s and structure_function must have the same shape")
    if lags.size == 0:
        return _invalid_result(lags, structure, "empty structure function")
    if np.any(~np.isfinite(lags)) or np.any(lags <= 0):
        raise ValueError("lags_s must be finite and positive")
    if np.any(~np.isfinite(structure)) or np.any(structure < 0):
        raise ValueError("structure_function must be finite and non-negative")
    if reference_coefficient <= 0:
        raise ValueError("reference_coefficient must be positive")
    if fit_lag_count < 1:
        raise ValueError("fit_lag_count must be >= 1")
    if min_fit_lags < 2:
        raise ValueError("min_fit_lags must be >= 2")
    if min_lags_below_tau0 < 2:
        raise ValueError("min_lags_below_tau0 must be >= 2")

    positive = np.flatnonzero(structure > 0)
    if positive.size < min_fit_lags:
        return _invalid_result(
            lags,
            structure,
            f"only {positive.size} positive lag(s); need at least {min_fit_lags}",
        )

    selected = positive[: min(fit_lag_count, positive.size)]
    log_amplitude = np.log(structure[selected]) - KOLMOGOROV_EXPONENT * np.log(
        lags[selected]
    )
    mean_log_amplitude = float(np.mean(log_amplitude))
    amplitude = float(np.exp(mean_log_amplitude))
    tau0 = float((reference_coefficient / amplitude) ** (3.0 / 5.0))
    if not np.isfinite(tau0) or tau0 <= 0:
        return _invalid_result(lags, structure, "non-finite tau0 from fit")

    if selected.size > 1:
        sigma_log_amplitude = float(
            np.std(log_amplitude, ddof=1) / np.sqrt(selected.size)
        )
        uncertainty = float(tau0 * (3.0 / 5.0) * sigma_log_amplitude)
        fitted_slope = float(
            np.polyfit(np.log(lags[selected]), np.log(structure[selected]), 1)[0]
        )
    else:
        uncertainty = float("nan")
        fitted_slope = float("nan")

    # Count every observed lag strictly below tau0, including lags whose
    # structure value happens to be zero.
    n_below = int(np.count_nonzero(lags < tau0))
    valid = bool(
        selected.size >= min_fit_lags
        and n_below >= min_lags_below_tau0
        and np.isfinite(uncertainty)
    )
    if selected.size < min_fit_lags:
        message = f"only {selected.size} fit lag(s); need at least {min_fit_lags}"
    elif n_below < min_lags_below_tau0:
        message = (
            f"only {n_below} lag(s) below tau0; need at least {min_lags_below_tau0}"
        )
    elif not np.isfinite(uncertainty):
        message = "uncertainty is undefined for a single fit lag"
    else:
        message = "ok"

    return Tau0Result(
        tau0_s=tau0,
        uncertainty_s=uncertainty,
        greenwood_frequency_hz=(
            float(GREENWOOD_TAU0_PRODUCT / tau0) if valid else float("nan")
        ),
        valid=valid,
        n_fit_lags=int(selected.size),
        n_lags_below_tau0=n_below,
        fitted_slope=fitted_slope,
        message=message,
        lags_s=lags,
        structure_function=structure,
    )


def estimate_tau0(
    series: FloatArray,
    frame_interval_s: float,
    *,
    max_lag: int | None = None,
    mask: NDArray[np.bool_] | None = None,
    fit_lag_count: int = 3,
) -> Tau0Result:
    """Estimate ``tau0`` from a phase time series in radians.

    The first axis of ``series`` is time.  Any trailing dimensions are spatial
    samples; the structure function is averaged over all of them.
    """
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")
    values = np.asarray(series, dtype=np.float64)
    if values.ndim == 0 or values.shape[0] < 2:
        empty = np.array([], dtype=np.float64)
        return _invalid_result(empty, empty, "need at least two frames")
    try:
        lags, structure = temporal_structure_function(values, max_lag, mask=mask)
    except ValueError as error:
        empty = np.array([], dtype=np.float64)
        return _invalid_result(empty, empty, str(error))
    lags_s = lags * frame_interval_s
    return fit_tau0_from_structure_function(
        lags_s, structure, fit_lag_count=fit_lag_count
    )


def estimate_tau0_from_coefficients(
    coefficients: FloatArray,
    basis: FloatArray,
    frame_interval_s: float,
    *,
    max_lag: int | None = None,
    mask: NDArray[np.bool_] | None = None,
    fit_lag_count: int = 3,
) -> Tau0Result:
    """Estimate ``tau0`` from Zernike coefficient time series.

    ``coefficients`` is ``(n_frames, n_modes)`` and ``basis`` is
    ``(n_nodes, n_modes)``.  The coefficients are projected back onto phase
    maps before the temporal structure function is evaluated, so the temporal
    Kolmogorov calibration applies to phase in radians.
    """
    coeff = np.asarray(coefficients, dtype=np.float64)
    modes = np.asarray(basis, dtype=np.float64)
    if coeff.ndim != 2 or modes.ndim != 2:
        raise ValueError("coefficients and basis must be two-dimensional")
    if coeff.shape[1] != modes.shape[1]:
        raise ValueError("coefficient count must match basis columns")
    phase_series = coeff @ modes.T
    return estimate_tau0(
        phase_series,
        frame_interval_s,
        max_lag=max_lag,
        mask=mask,
        fit_lag_count=fit_lag_count,
    )


def estimate_tau0_from_slopes(
    slopes: FloatArray,
    sensor: SensorConfig,
    frame_interval_s: float,
    *,
    max_lag: int | None = None,
    mask: NDArray[np.bool_] | None = None,
    fit_lag_count: int = 3,
) -> Tau0Result:
    """Estimate ``tau0`` from a slope time series.

    The direct temporal structure function of a phase gradient has a
    short-lag ``tau**2`` behaviour (it is a spatial derivative of the phase
    structure function), so it cannot use the phase ``5/3`` calibration
    directly.  This implementation first integrates each ``(2, N, N)`` slope
    map with the FFT reconstructor and then applies the validated phase
    structure-function calibration.  It is therefore a slope-input path, not
    a claim that the raw slope structure function has the phase power law.

    ``slopes`` are in wavefront-angle radians, as returned by
    :func:`shwfs.centroiding.slopes.compute_slopes` and
    :func:`shwfs.synthetic.sensor_sim.slopes_from_phase` after its angle
    conversion.  ``sensor`` supplies ``subaperture_size_m`` and
    ``phase_to_angle``.  The result is in optical-phase units.
    """
    from shwfs.reconstruction.fft_recon import reconstruct_fft

    values = np.asarray(slopes, dtype=np.float64)
    if values.ndim == 3:
        values = values[None, ...]
    if values.ndim != 4 or values.shape[1] != 2:
        raise ValueError("slopes must have shape (n_frames, 2, N, N)")
    if values.shape[2] != values.shape[3] or values.shape[2] < 2:
        raise ValueError("slopes must form a square grid")
    if not np.all(np.isfinite(values)):
        raise ValueError("slopes must be finite")
    spacing = float(sensor.subaperture_size_m)
    phase_to_angle = float(sensor.phase_to_angle)
    if spacing <= 0 or phase_to_angle <= 0:
        raise ValueError("sensor geometry and wavelength must be positive")
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")

    phase_series = np.empty(
        (values.shape[0], values.shape[2], values.shape[3]), dtype=np.float64
    )
    for index in range(values.shape[0]):
        angle_phase = reconstruct_fft(values[index], spacing)
        phase_series[index] = angle_phase / phase_to_angle
    return estimate_tau0(
        phase_series,
        frame_interval_s,
        max_lag=max_lag,
        mask=mask,
        fit_lag_count=fit_lag_count,
    )
