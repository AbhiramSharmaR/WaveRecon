"""Known-answer tests for Fried geometry, zonal, modal and waffle handling."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from shwfs.reconstruction.fft_recon import reconstruct_fft
from shwfs.reconstruction.fried_geometry import (
    build_fried_geometry,
    flatten_phase,
    flatten_slopes,
    unflatten_phase,
    unflatten_slopes,
)
from shwfs.reconstruction.modal import build_modal_reconstructor
from shwfs.reconstruction.waffle import (
    project_out_waffle,
    waffle_basis,
    waffle_constraint,
    waffle_content,
)
from shwfs.reconstruction.zonal import (
    build_zonal_reconstructor,
    reconstruct_zonal,
)


def _project_out_null(phase: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Remove piston and waffle components from a phase map."""
    columns = np.column_stack([np.ones(phase.size), basis.ravel()])
    coefficients, *_ = np.linalg.lstsq(columns, phase.ravel(), rcond=None)
    return (phase.ravel() - columns @ coefficients).reshape(phase.shape)


def test_gamma_maps_linear_phase_to_uniform_slopes(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    n = cfg.sensor.lenslet_count
    assert geometry.gamma.shape == (2 * n * n, (n + 1) * (n + 1))
    assert np.allclose(geometry.gamma.sum(axis=1), 0.0, atol=1e-12)

    a, b, c = 3.0e-5, -2.0e-5, 0.7
    phase = a * geometry.node_x + b * geometry.node_y + c
    slopes = geometry.gamma @ flatten_phase(phase)
    x_slopes = slopes[: n * n]
    y_slopes = slopes[n * n :]
    assert np.allclose(x_slopes, a, atol=1e-12)
    assert np.allclose(y_slopes, b, atol=1e-12)


def test_pupil_masks(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    assert geometry.node_mask.shape == (cfg.sensor.pupil_grid_nodes,) * 2
    assert geometry.node_mask[5, 5]
    assert not geometry.node_mask[0, 0]
    assert geometry.subaperture_mask.shape == (cfg.sensor.lenslet_count,) * 2
    assert geometry.subaperture_mask[5, 5]
    assert not geometry.subaperture_mask[0, 0]

    obstructed = replace(cfg.sensor, pupil_obstruction_ratio=0.5)
    obstructed_geometry = build_fried_geometry(obstructed)
    assert not obstructed_geometry.node_mask[5, 5]


def test_waffle_is_in_gamma_null_space(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    basis = waffle_basis(cfg.sensor)
    assert np.linalg.norm(basis) == pytest.approx(1.0)
    assert np.allclose(geometry.gamma @ basis.ravel(), 0.0, atol=1e-12)
    assert waffle_content(basis, basis) == pytest.approx(1.0)


def test_flatten_roundtrips(cfg) -> None:
    rng = np.random.default_rng(4)
    slopes = rng.normal(size=(2, cfg.sensor.lenslet_count, cfg.sensor.lenslet_count))
    flat = flatten_slopes(slopes)
    assert np.array_equal(unflatten_slopes(flat, cfg.sensor.lenslet_count), slopes)

    phase = rng.normal(size=(cfg.sensor.pupil_grid_nodes,) * 2)
    assert np.array_equal(unflatten_phase(flatten_phase(phase), phase.shape), phase)


def test_zonal_reconstructs_tilt_and_defocus(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_zonal_reconstructor(
        geometry.gamma, cfg.pipeline.zonal_regularization
    )
    basis = waffle_basis(cfg.sensor)
    for phase in (
        5.0e-5 * geometry.node_x - 3.0e-5 * geometry.node_y,
        2.0e-4 * (geometry.node_x**2 + geometry.node_y**2),
    ):
        slopes = geometry.gamma @ flatten_phase(phase)
        recovered = reconstruct_zonal(slopes, reconstructor)
        expected = _project_out_null(phase, basis)
        actual = _project_out_null(recovered, basis)
        assert np.allclose(actual, expected, atol=1e-7)


def test_zonal_ignores_waffle(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_zonal_reconstructor(geometry.gamma, 1.0e-3)
    basis = waffle_basis(cfg.sensor)
    slopes = geometry.gamma @ basis.ravel()
    assert np.allclose(slopes, 0.0, atol=1e-12)
    recovered = reconstruct_zonal(slopes, reconstructor)
    assert np.allclose(recovered, 0.0, atol=1e-12)
    assert waffle_content(recovered, basis) == pytest.approx(0.0, abs=1e-10)


def test_zonal_out_buffer(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_zonal_reconstructor(geometry.gamma, 1.0e-3)
    slopes = geometry.gamma @ flatten_phase(1.0e-5 * geometry.node_x)
    out = np.empty(reconstructor.phase_shape)
    returned = reconstruct_zonal(slopes, reconstructor, out=out)
    assert returned is out
    assert np.allclose(returned, reconstruct_zonal(slopes, reconstructor))


def test_zonal_rejects_bad_inputs(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    with pytest.raises(ValueError):
        build_zonal_reconstructor(geometry.gamma, 0.0)
    reconstructor = build_zonal_reconstructor(geometry.gamma, 1.0e-3)
    with pytest.raises(ValueError):
        reconstruct_zonal(np.zeros(3), reconstructor)
    with pytest.raises(ValueError):
        reconstruct_zonal(np.zeros(reconstructor.gamma.shape[0]), reconstructor, out=np.zeros((2, 2)))


def test_modal_reconstructor_recovers_pure_modes(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_modal_reconstructor(
        geometry.gamma,
        geometry.node_x,
        geometry.node_y,
        cfg.sensor.pupil_diameter_m,
        n_modes=10,
    )
    assert reconstructor.zplus.shape == (10, geometry.n_slopes)
    for column in range(10):
        phase = reconstructor.basis[:, column]
        coefficients = reconstructor.coefficients(geometry.gamma @ phase)
        expected = np.zeros(10)
        expected[column] = 1.0
        assert np.allclose(coefficients, expected, atol=1e-9)
        assert np.allclose(reconstructor.phase(coefficients).ravel(), phase, atol=1e-9)


def test_modal_reconstructor_recovers_tilt_coefficient(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_modal_reconstructor(
        geometry.gamma,
        geometry.node_x,
        geometry.node_y,
        cfg.sensor.pupil_diameter_m,
        n_modes=10,
    )
    amplitude = 1.0e-5
    phase = amplitude * geometry.node_x
    coefficients = reconstructor.coefficients(geometry.gamma @ phase.ravel())
    # Noll j=2 is 2*rho*cos(theta) = 2*x/(D/2).
    expected = amplitude * cfg.sensor.pupil_diameter_m / 4.0
    assert coefficients[0] == pytest.approx(expected, rel=1e-10)
    assert np.max(np.abs(coefficients[1:])) < 1e-12


def test_waffle_projection_and_content(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    basis = waffle_basis(cfg.sensor)
    tilt = 5.0e-5 * geometry.node_x
    phase = tilt + 0.5 * basis
    before = waffle_content(phase, basis)
    cleaned = project_out_waffle(phase, basis)
    after = waffle_content(cleaned, basis)
    assert before > 0.1
    assert after == pytest.approx(0.0, abs=1e-11)
    assert np.allclose(project_out_waffle(cleaned, basis), cleaned)


def test_waffle_constraint_reconstructor(cfg) -> None:
    geometry = build_fried_geometry(cfg.sensor)
    constraint = waffle_constraint(cfg.sensor, weight=1.0)
    reconstructor = build_zonal_reconstructor(
        geometry.gamma,
        1.0e-3,
        constraints=constraint,
        constraint_weight=1.0,
    )
    phase = 5.0e-5 * geometry.node_x - 2.0e-5 * geometry.node_y
    recovered = reconstruct_zonal(geometry.gamma @ phase.ravel(), reconstructor)
    basis = waffle_basis(cfg.sensor)
    assert waffle_content(recovered, basis) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(
        _project_out_null(recovered, basis),
        _project_out_null(phase, basis),
        atol=1e-7,
    )


def test_fft_reconstructor_recovers_known_phase() -> None:
    """reconstruct_fft integrates a known sinusoidal phase from its slopes."""
    n = 32
    spacing = 0.02
    fx, fy = 2, 3
    x = np.arange(n) * spacing
    xx, yy = np.meshgrid(x, x, indexing="xy")
    arg = 2.0 * np.pi * (fx * xx + fy * yy) / (n * spacing)
    phase = np.cos(arg) - np.mean(np.cos(arg))
    sx = -2.0 * np.pi * fx / (n * spacing) * np.sin(arg)
    sy = -2.0 * np.pi * fy / (n * spacing) * np.sin(arg)
    recovered = reconstruct_fft(np.stack([sx, sy]), spacing)
    recovered -= recovered.mean()
    assert np.allclose(recovered, phase, atol=1e-10)
    assert np.corrcoef(recovered.ravel(), phase.ravel())[0, 1] > 0.999


def test_fft_reconstructor_regularizes_low_frequencies() -> None:
    n = 16
    spacing = 0.02
    slopes = np.zeros((2, n, n))
    recovered = reconstruct_fft(slopes, spacing, regularization=1.0e-6)
    assert np.allclose(recovered, 0.0, atol=1e-12)
