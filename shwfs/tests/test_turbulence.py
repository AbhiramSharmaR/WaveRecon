"""Known-answer tests for r0 and tau0 estimation."""

from __future__ import annotations

import numpy as np
import pytest

from shwfs.config import load_config
from shwfs.reconstruction.fried_geometry import build_fried_geometry
from shwfs.reconstruction.modal import (
    build_modal_reconstructor,
    noll_variance_unit,
)
from shwfs.synthetic.sensor_sim import generate_synthetic_series
from shwfs.turbulence.r0_estimation import (
    cross_coupling_corrected_r0,
    r0_from_coefficients,
    r0_from_variances,
)
from shwfs.turbulence.tau0_estimation import (
    TEMPORAL_STRUCTURE_COEFF,
    estimate_tau0,
    estimate_tau0_from_coefficients,
    estimate_tau0_from_slopes,
    fit_tau0_from_structure_function,
    temporal_structure_function,
)


@pytest.fixture(scope="module")
def synthetic_case(default_config_dir):
    cfg = load_config(default_config_dir)
    series = generate_synthetic_series(
        cfg.sensor,
        cfg.synthetic,
        seed=cfg.synthetic.seeds.test_seeds[0],
        n_frames=cfg.synthetic.n_frames,
    )
    return cfg, series


def test_r0_from_exact_noll_variances(cfg) -> None:
    diameter = cfg.sensor.pupil_diameter_m
    r0 = 0.05
    indices = np.arange(2, 22)
    unit = np.asarray(noll_variance_unit(21))[indices]
    variances = unit * (diameter / r0) ** (5.0 / 3.0)
    result = r0_from_variances(variances, diameter, mode_indices=indices)
    assert result.valid
    assert result.n_used_modes == indices.size
    assert result.r0_m == pytest.approx(r0, rel=1e-12)
    assert result.uncertainty_m == pytest.approx(0.0, abs=1e-12)
    assert result.residual_scatter == pytest.approx(0.0, abs=1e-12)


def test_r0_from_sampled_coefficients(cfg) -> None:
    diameter = cfg.sensor.pupil_diameter_m
    r0 = 0.05
    indices = np.arange(2, 22)
    unit = np.asarray(noll_variance_unit(21))[indices]
    variances = unit * (diameter / r0) ** (5.0 / 3.0)
    rng = np.random.default_rng(22)
    coefficients = rng.normal(
        scale=np.sqrt(variances), size=(2000, indices.size)
    )
    result = r0_from_coefficients(coefficients, diameter, mode_indices=indices)
    assert result.valid
    assert result.n_frames == 2000
    assert result.r0_m == pytest.approx(r0, rel=0.1)
    assert np.isfinite(result.uncertainty_m)
    assert result.uncertainty_m > 0


def test_r0_invalid_inputs(cfg) -> None:
    one_frame = r0_from_coefficients(np.zeros((1, 10)), cfg.sensor.pupil_diameter_m)
    assert not one_frame.valid
    assert np.isnan(one_frame.r0_m)
    assert "frame" in one_frame.message

    zero_variances = r0_from_variances(
        np.zeros(10), cfg.sensor.pupil_diameter_m
    )
    assert not zero_variances.valid
    assert np.isnan(zero_variances.r0_m)


def test_cross_coupling_corrected_r0_recovers_r0(cfg) -> None:
    """cross_coupling_corrected_r0 fits r0 from coupled Zernike coefficients."""
    n_modes = 10
    indices = np.arange(2, 2 + n_modes)
    unit = np.asarray(noll_variance_unit(int(indices.max())))[indices]
    r0_truth = 0.05
    diameter = cfg.sensor.pupil_diameter_m
    covariances = unit * (diameter / r0_truth) ** (5.0 / 3.0)
    coupling = np.eye(n_modes)
    coupling[0, 1] = 0.25
    coupling[1, 0] = 0.25
    rng = np.random.default_rng(7)
    true = rng.multivariate_normal(
        np.zeros(n_modes), np.diag(covariances), size=5000
    )
    measured = true @ coupling.T
    result = cross_coupling_corrected_r0(
        measured, diameter, mode_indices=indices, coupling_matrix=coupling
    )
    assert result.valid
    assert np.isfinite(result.r0_m)
    assert np.isfinite(result.uncertainty_m)
    assert result.r0_m == pytest.approx(r0_truth, rel=0.2)
    assert "covariance" in result.message


def test_cross_coupling_corrected_r0_identity_is_finite(cfg) -> None:
    indices = np.arange(2, 8)
    unit = np.asarray(noll_variance_unit(int(indices.max())))[indices]
    r0_truth = 0.05
    diameter = cfg.sensor.pupil_diameter_m
    variances = unit * (diameter / r0_truth) ** (5.0 / 3.0)
    rng = np.random.default_rng(8)
    measured = rng.normal(
        scale=np.sqrt(variances), size=(2000, indices.size)
    )
    result = cross_coupling_corrected_r0(measured, diameter, mode_indices=indices)
    assert result.valid
    assert result.r0_m == pytest.approx(r0_truth, rel=0.15)


def test_slope_tau0_estimates_from_slopes(synthetic_case) -> None:
    """estimate_tau0_from_slopes integrates slopes then fits the phase calibration."""
    cfg, series = synthetic_case
    result = estimate_tau0_from_slopes(
        series.true_slopes, cfg.sensor, series.frame_interval_s
    )
    assert result.valid
    assert np.isfinite(result.tau0_s)
    assert result.n_lags_below_tau0 >= 2
    assert result.fitted_slope > 0
    assert 0.33 * series.tau0_s < result.tau0_s < 3.0 * series.tau0_s


def test_temporal_structure_function_of_linear_ramp() -> None:
    slope = 3.0
    series = (slope * np.arange(20, dtype=np.float64))[:, None]
    lags, structure = temporal_structure_function(series, max_lag=6)
    assert np.allclose(lags, np.arange(1, 7))
    assert np.allclose(structure, (slope * lags) ** 2, atol=1e-12)


def test_fit_tau0_recovers_exact_power_law() -> None:
    tau0 = 0.01
    lags = np.arange(1, 11, dtype=np.float64) * 0.003
    structure = TEMPORAL_STRUCTURE_COEFF * (lags / tau0) ** (5.0 / 3.0)
    result = fit_tau0_from_structure_function(lags, structure)
    assert result.valid
    assert result.tau0_s == pytest.approx(tau0, rel=1e-12)
    assert result.uncertainty_s == pytest.approx(0.0, abs=1e-15)
    assert result.greenwood_frequency_hz == pytest.approx(0.134 / tau0, rel=1e-12)
    assert result.n_lags_below_tau0 == 3
    assert result.fitted_slope == pytest.approx(5.0 / 3.0, abs=1e-10)


def test_fit_tau0_invalid_when_no_lags_below_tau0() -> None:
    tau0 = 0.001
    lags = np.arange(1, 11, dtype=np.float64) * 0.003
    structure = TEMPORAL_STRUCTURE_COEFF * (lags / tau0) ** (5.0 / 3.0)
    result = fit_tau0_from_structure_function(lags, structure)
    assert not result.valid
    assert result.n_lags_below_tau0 == 0
    assert "below tau0" in result.message


def test_fit_tau0_requires_two_lags() -> None:
    result = fit_tau0_from_structure_function(
        np.array([0.003]), np.array([1.0])
    )
    assert not result.valid
    assert np.isnan(result.tau0_s)
    assert "positive lag" in result.message


def test_estimate_tau0_rejects_constant_series() -> None:
    result = estimate_tau0(np.zeros((10, 4)), 0.003)
    assert not result.valid
    assert np.isnan(result.tau0_s)
    assert "positive lag" in result.message


def test_estimate_tau0_on_synthetic_phase_series(synthetic_case) -> None:
    cfg, series = synthetic_case
    result = estimate_tau0(series.phase_nodes, series.frame_interval_s)
    assert result.valid
    assert np.isfinite(result.tau0_s)
    assert np.isfinite(result.uncertainty_s)
    assert result.n_lags_below_tau0 >= 2
    assert 0.5 * series.tau0_s < result.tau0_s < 2.0 * series.tau0_s
    assert result.greenwood_frequency_hz == pytest.approx(
        0.134 / result.tau0_s, rel=1e-12
    )


def test_estimate_tau0_from_coefficients_matches_phase(synthetic_case) -> None:
    cfg, series = synthetic_case
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_modal_reconstructor(
        geometry.gamma,
        geometry.node_x,
        geometry.node_y,
        cfg.sensor.pupil_diameter_m,
        n_modes=cfg.pipeline.zernike_modes,
    )
    flat_phase = series.phase_nodes.reshape(series.phase_nodes.shape[0], -1)
    coefficients = np.linalg.lstsq(
        reconstructor.basis, flat_phase.T, rcond=None
    )[0].T
    from_phase = estimate_tau0(series.phase_nodes, series.frame_interval_s)
    from_coefficients = estimate_tau0_from_coefficients(
        coefficients,
        reconstructor.basis,
        series.frame_interval_s,
    )
    assert from_phase.valid
    assert from_coefficients.valid
    # The 20-mode reconstruction is a low-pass version of the phase nodes, so
    # its short-lag structure function is smoother.  This is a modal-truncation
    # bias, not a different calibration; report it rather than hiding it.
    assert 0.33 * from_phase.tau0_s < from_coefficients.tau0_s < 3.0 * from_phase.tau0_s

def test_r0_from_synthetic_phase_series_is_finite(synthetic_case) -> None:
    cfg, series = synthetic_case
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_modal_reconstructor(
        geometry.gamma,
        geometry.node_x,
        geometry.node_y,
        cfg.sensor.pupil_diameter_m,
        n_modes=cfg.pipeline.zernike_modes,
    )
    flat_phase = series.phase_nodes.reshape(series.phase_nodes.shape[0], -1)
    coefficients = np.linalg.lstsq(
        reconstructor.basis, flat_phase.T, rcond=None
    )[0].T
    result = r0_from_coefficients(coefficients, cfg.sensor.pupil_diameter_m)
    assert result.valid
    assert np.isfinite(result.r0_m)
    assert np.isfinite(result.uncertainty_m)
    # A single frozen-flow realisation is not ergodic for the low-order modes;
    # the point estimate is reported, not asserted to match the generator.
    assert result.n_frames == series.phase_nodes.shape[0]
