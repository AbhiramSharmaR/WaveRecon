"""Known-answer tests for the synthetic ground-truth generators."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from shwfs.reconstruction.modal import (
    ZernikeProjector,
    noll_to_nm,
    noll_variance_unit,
    zernike_mode_by_index,
)
from shwfs.synthetic.dm_sim import (
    actuator_positions,
    actuator_sigma,
    fit_commands,
    influence_matrix,
    poke_phase,
    simulate_correction,
)
from shwfs.synthetic.phase_screen import (
    PhaseScreenSpec,
    frozen_flow_series,
    generate_phase_screen,
    shift_screen,
    structure_function,
    structure_function_slope,
    tau0_from_r0_wind,
)
from shwfs.synthetic.sensor_sim import (
    SensorSimulator,
    generate_synthetic_series,
    nominal_centroids,
    slopes_from_phase,
)


def _polar_quadrature(nr: int = 32, nt: int = 64):
    nodes, weights_r = np.polynomial.legendre.leggauss(nr)
    rho = 0.5 * (nodes + 1.0)
    weights_r = 0.5 * weights_r
    theta = (np.arange(nt) + 0.5) * 2.0 * np.pi / nt
    weights_t = 2.0 * np.pi / nt
    rho_grid, theta_grid = np.meshgrid(rho, theta, indexing="ij")
    weights = (np.outer(weights_r, np.ones(nt)) * weights_t * rho_grid).ravel()
    return rho_grid.ravel(), theta_grid.ravel(), weights


def test_noll_index_mapping() -> None:
    expected = {
        1: (0, 0),
        2: (1, 1),
        3: (1, -1),
        4: (2, 0),
        5: (2, -2),
        6: (2, 2),
        7: (3, -1),
        8: (3, 1),
        9: (3, -3),
        10: (3, 3),
        11: (4, 0),
        12: (4, 2),
        13: (4, -2),
        14: (4, 4),
        15: (4, -4),
    }
    for j, (n, m) in expected.items():
        assert noll_to_nm(j) == (n, m)


def test_noll_variances_match_published_values() -> None:
    # Noll (1976) for D/r0 = 1.  These are literature values, not fitted here.
    unit = noll_variance_unit(15)
    assert unit[2] == pytest.approx(0.4486, rel=0.01)
    assert unit[3] == pytest.approx(0.4486, rel=0.01)
    assert unit[4] == pytest.approx(0.0232, rel=0.02)
    assert unit[7] == pytest.approx(0.00619, rel=0.02)
    assert unit[11] == pytest.approx(0.00245, rel=0.03)
    assert unit[1] == 0.0


def test_zernike_basis_is_orthonormal() -> None:
    rho, theta, weights = _polar_quadrature()
    modes = np.column_stack(
        [zernike_mode_by_index(j, rho, theta) for j in range(2, 11)]
    )
    gram = (modes.T * weights) @ modes / np.pi
    assert np.allclose(np.diag(gram), 1.0, atol=1e-10)
    off_diagonal = gram - np.diag(np.diag(gram))
    assert np.max(np.abs(off_diagonal)) < 1e-10


def test_zernike_projector_roundtrip() -> None:
    n = 64
    coordinates = np.linspace(-1.0, 1.0, n)
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    projector = ZernikeProjector.from_grid(x, y, pupil_diameter_m=2.0, n_modes=10)
    rng = np.random.default_rng(7)
    coefficients = rng.normal(size=10)
    phase = projector.synthesize(coefficients)
    recovered = projector.coefficients(phase)
    assert np.allclose(recovered, coefficients, atol=1e-10)


def test_phase_screen_structure_function_slope() -> None:
    spec = PhaseScreenSpec(
        grid_size=256, size_m=0.4, r0_m=0.05, l0_m=25.0, subharmonics=True
    )
    screen = generate_phase_screen(np.random.default_rng(11), spec)
    separations, values = structure_function(screen, spec.dx_m, max_separation_px=12)
    slope = structure_function_slope(separations, values, min_px=2, max_px=8)
    # Finite screen size and finite Nyquist bias the absolute level; the slope
    # is the robust check.  5/3 is the Kolmogorov value.
    assert slope == pytest.approx(5.0 / 3.0, abs=0.35)


@pytest.mark.slow
def test_phase_screen_zernike_variance_recovers_r0() -> None:
    """Many screens should reproduce the Noll variance shape and input r0."""
    diameter = 0.2
    r0 = 0.05
    spec = PhaseScreenSpec(
        grid_size=256, size_m=2.0 * diameter, r0_m=r0, l0_m=25.0, subharmonics=True
    )
    n = spec.grid_size
    coordinates = (np.arange(n) - n // 2) * spec.dx_m
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    projector = ZernikeProjector.from_grid(x, y, diameter, n_modes=14)

    rng = np.random.default_rng(1234)
    coefficients = []
    for _ in range(60):
        screen = generate_phase_screen(rng, spec)
        coefficients.append(projector.coefficients(screen))
    coefficients_array = np.asarray(coefficients)
    variances = coefficients_array.var(axis=0, ddof=1)
    unit = np.asarray(noll_variance_unit(15))[2:16]

    ratio = variances / unit
    scale = float(np.exp(np.mean(np.log(ratio))))
    r0_fit = diameter * scale ** (-3.0 / 5.0)
    assert r0_fit == pytest.approx(r0, rel=0.25)

    correlation = np.corrcoef(np.log(variances[:9]), np.log(unit[:9]))[0, 1]
    assert correlation > 0.85


def test_frozen_flow_with_subharmonics_is_not_wrapped() -> None:
    # Subharmonics are not periodic over the finite screen, so a periodic FFT
    # shift would inject an artificial edge discontinuity.  The interior
    # frame-to-frame change must stay small compared with the screen variance.
    spec = PhaseScreenSpec(
        grid_size=128, size_m=1.0, r0_m=0.05, l0_m=25.0, subharmonics=True
    )
    screen = generate_phase_screen(np.random.default_rng(17), spec)
    series = frozen_flow_series(
        screen,
        spec.dx_m,
        n_frames=8,
        frame_interval_s=0.003,
        wind_speed_m_s=1.6,
    )
    interior = series[:, 20:-20, 20:-20]
    temporal_change = float(np.mean(np.diff(interior, axis=0) ** 2))
    variance = float(np.var(interior))
    assert temporal_change < 0.5 * variance


def test_frozen_flow_and_tau0() -> None:
    spec = PhaseScreenSpec(
        grid_size=64, size_m=0.4, r0_m=0.05, l0_m=25.0, subharmonics=False
    )
    screen = generate_phase_screen(np.random.default_rng(3), spec)
    integer_shift = shift_screen(screen, 3.0, 0.0)
    assert np.allclose(integer_shift, np.roll(screen, 3, axis=1), atol=1e-9)

    stationary = frozen_flow_series(
        screen,
        spec.dx_m,
        n_frames=4,
        frame_interval_s=0.003,
        wind_speed_m_s=0.0,
    )
    assert np.allclose(stationary, screen[None, :, :])

    tau0 = tau0_from_r0_wind(0.05, 1.6)
    assert tau0 == pytest.approx(0.134 / (0.427 * 1.6 / 0.05), rel=1e-12)
    assert tau0 == pytest.approx(0.314 * 0.05 / 1.6, rel=1e-3)


def test_nominal_centroids_layout(cfg) -> None:
    centroids = nominal_centroids(cfg.sensor)
    assert centroids.shape == (10, 10, 2)
    assert centroids[0, 0, 0] == pytest.approx(70.0)
    assert centroids[0, 0, 1] == pytest.approx(70.0)
    assert centroids[-1, -1, 0] == pytest.approx(250.0)
    assert np.diff(centroids[0, :, 0]) == pytest.approx(20.0)


def test_pure_tilt_gives_uniform_slopes(cfg) -> None:
    n = cfg.sensor.pupil_grid_nodes
    coordinates = np.linspace(
        -cfg.sensor.pupil_diameter_m / 2.0,
        cfg.sensor.pupil_diameter_m / 2.0,
        n,
    )
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    amplitude = 1.0e-5
    phase = amplitude * x
    slopes = slopes_from_phase(phase, cfg.sensor)
    assert np.allclose(slopes[0], amplitude, atol=1e-12)
    assert np.allclose(slopes[1], 0.0, atol=1e-12)

    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    positions = simulator.spot_positions(slopes)
    displacement = amplitude * cfg.sensor.phase_to_angle * cfg.sensor.px_per_rad
    assert np.allclose(positions[..., 0], simulator.reference_centroids[..., 0] + displacement)
    assert np.allclose(positions[..., 1], simulator.reference_centroids[..., 1])


def _window_centroid(image: np.ndarray, x: float, y: float, half: int = 8) -> tuple[float, float]:
    x0 = int(np.floor(x)) - half
    x1 = int(np.ceil(x)) + half + 1
    y0 = int(np.floor(y)) - half
    y1 = int(np.ceil(y)) + half + 1
    window = image[y0:y1, x0:x1].astype(np.float64)
    window = np.clip(window - np.median(window), 0.0, None)
    yy, xx = np.indices(window.shape)
    total = window.sum()
    return (
        float((window * (xx + x0)).sum() / total),
        float((window * (yy + y0)).sum() / total),
    )


def test_single_spot_centroid_recovers_subpixel_position(cfg) -> None:
    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    rng = np.random.default_rng(5)
    position = np.array([[simulator.reference_centroids[4, 4, 0] + 0.37,
                          simulator.reference_centroids[4, 4, 1] - 0.21]])
    # Render only the one spot by temporarily placing all others far away is
    # unnecessary: use a one-spot helper through the public Gaussian model.
    sigma = cfg.sensor.spot_sigma_px
    half = int(np.ceil(4.0 * sigma))
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    x_centre, y_centre = position[0]
    xs = np.arange(int(np.floor(x_centre)) - half, int(np.ceil(x_centre)) + half + 1)
    ys = np.arange(int(np.floor(y_centre)) - half, int(np.ceil(y_centre)) + half + 1)
    gaussian = np.exp(
        -((xs[None, :] - x_centre) ** 2 + (ys[:, None] - y_centre) ** 2) / (2 * sigma**2)
    )
    gaussian /= gaussian.sum()
    image[np.ix_(ys, xs)] = 100000.0 * gaussian
    image = rng.poisson(image).astype(np.float64) / cfg.sensor.gain_e_per_adu
    recovered = _window_centroid(image, x_centre, y_centre)
    assert recovered[0] == pytest.approx(x_centre, abs=0.05)
    assert recovered[1] == pytest.approx(y_centre, abs=0.05)


def test_sensor_series_shapes_and_determinism(cfg) -> None:
    first = generate_synthetic_series(cfg.sensor, cfg.synthetic, seed=42, n_frames=3)
    second = generate_synthetic_series(cfg.sensor, cfg.synthetic, seed=42, n_frames=3)
    assert first.images.shape == (3, 320, 320)
    assert first.images.dtype == np.uint16
    assert first.phase_nodes.shape == (3, 11, 11)
    assert first.true_centroids.shape == (3, 10, 10, 2)
    assert first.true_slopes.shape == (3, 2, 10, 10)
    assert first.r0_m == cfg.synthetic.r0_m
    assert first.tau0_s > 0
    assert np.array_equal(first.images, second.images)
    assert np.allclose(first.true_centroids, second.true_centroids)
    assert np.any(np.abs(first.true_centroids - first.reference_centroids) > 0)


def test_sensor_saturation_and_all_dark(cfg) -> None:
    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    rng = np.random.default_rng(9)
    positions = simulator.reference_centroids.copy()

    bright_noise = replace(
        cfg.synthetic.noise,
        photons_per_spot=1.0e9,
        read_noise_e=0.0,
        dark_current_e_per_s=0.0,
    )
    bright = replace(cfg.synthetic, noise=bright_noise)
    bright_image = SensorSimulator(cfg.sensor, bright).render(positions, rng)
    assert bright_image.max() == 2**cfg.sensor.bit_depth - 1

    dark_noise = replace(
        cfg.synthetic.noise,
        photons_per_spot=0.0,
        read_noise_e=0.0,
        dark_current_e_per_s=0.0,
        crosstalk_fraction=0.0,
    )
    dark = replace(cfg.synthetic, noise=dark_noise)
    dark_image = SensorSimulator(cfg.sensor, dark).render(positions, rng)
    assert dark_image.max() == 0


def test_sensor_crosstalk_moves_flux_to_neighbours(cfg) -> None:
    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    rng = np.random.default_rng(13)
    positions = simulator.reference_centroids.copy()
    noiseless = replace(
        cfg.synthetic.noise,
        photons_per_spot=100000.0,
        read_noise_e=0.0,
        dark_current_e_per_s=0.0,
    )
    clean = replace(cfg.synthetic, noise=noiseless)
    clean_sim = SensorSimulator(cfg.sensor, clean)
    without = clean_sim.render(positions, rng, crosstalk_fraction=0.0)
    with_crosstalk = clean_sim.render(positions, rng, crosstalk_fraction=0.2)

    x, y = positions[5, 5]
    half = 8
    x0, x1 = int(x) - half, int(x) + half + 1
    y0, y1 = int(y) - half, int(y) + half + 1
    centre_without = without[y0:y1, x0:x1].sum()
    centre_with = with_crosstalk[y0:y1, x0:x1].sum()
    assert centre_with < centre_without
    assert with_crosstalk.sum() == pytest.approx(without.sum(), rel=0.01)


def test_dm_influence_matrix_matches_gaussian_pattern(cfg) -> None:
    H = influence_matrix(cfg.sensor, cfg.dm)
    assert H.shape == (cfg.sensor.pupil_grid_nodes**2, cfg.dm.actuator_grid**2)
    sigma = actuator_sigma(cfg.dm.actuator_pitch_m, cfg.dm.coupling)
    assert np.exp(-cfg.dm.actuator_pitch_m**2 / (2.0 * sigma**2)) == pytest.approx(
        cfg.dm.coupling
    )

    n = cfg.sensor.pupil_grid_nodes
    coordinates = np.linspace(
        -cfg.sensor.pupil_diameter_m / 2.0,
        cfg.sensor.pupil_diameter_m / 2.0,
        n,
    )
    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="xy")
    nodes = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    actuator = actuator_positions(cfg.dm)[17]
    expected = np.exp(
        -((nodes[:, 0] - actuator[0]) ** 2 + (nodes[:, 1] - actuator[1]) ** 2)
        / (2.0 * sigma**2)
    )
    assert np.allclose(H[:, 17], expected, atol=1e-12)
    assert H[:, 17].max() > 0.95


def test_single_actuator_poke_fit_and_correction(cfg) -> None:
    H = influence_matrix(cfg.sensor, cfg.dm)
    amplitude = 0.5
    target = poke_phase(H, 17, amplitude).reshape(
        cfg.sensor.pupil_grid_nodes, cfg.sensor.pupil_grid_nodes
    )
    commands, command_matrix = fit_commands(target, H, regularization=1e-6)
    residual, dm_phase = simulate_correction(target, commands, H)
    target_rms = float(np.sqrt(np.mean(target**2)))
    residual_rms = float(np.sqrt(np.mean(residual**2)))
    assert residual_rms < 0.02 * target_rms
    assert np.argmax(np.abs(commands)) == 17
    assert command_matrix.shape == (cfg.dm.actuator_grid**2, H.shape[0])
    assert np.allclose(dm_phase, target, atol=0.02 * np.max(np.abs(target)))
