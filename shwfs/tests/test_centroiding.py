"""Known-answer tests for centroiding and slope extraction."""

from __future__ import annotations

import numpy as np
import pytest

from shwfs.centroiding.cog import NUMBA_AVAILABLE, cog_centroids
from shwfs.centroiding.slopes import compute_slopes
from shwfs.centroiding.weighted import (
    iterative_weighted_cog_centroids,
    weighted_cog_centroids,
)
from shwfs.synthetic.sensor_sim import (
    SensorSimulator,
    nominal_centroids,
    slopes_from_phase,
)


def _add_gaussian(
    image: np.ndarray, x: float, y: float, sigma: float, flux: float
) -> None:
    half = int(np.ceil(4.0 * sigma))
    height, width = image.shape
    x0 = max(0, int(np.floor(x)) - half)
    x1 = min(width, int(np.ceil(x)) + half + 1)
    y0 = max(0, int(np.floor(y)) - half)
    y1 = min(height, int(np.ceil(y)) + half + 1)
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    gaussian = np.exp(
        -((xs[None, :] - x) ** 2 + (ys[:, None] - y) ** 2) / (2.0 * sigma**2)
    )
    total = gaussian.sum()
    if total > 0:
        image[y0:y1, x0:x1] += flux * gaussian / total


def _render_positions(
    sensor, positions: np.ndarray, flux_adu: float = 20000.0
) -> np.ndarray:
    image = np.zeros(sensor.frame_shape, dtype=np.float64)
    sigma = sensor.spot_sigma_px
    for x, y in positions.reshape(-1, 2):
        _add_gaussian(image, float(x), float(y), sigma, flux_adu)
    return image


def _phase_grid(cfg, amplitude: float, quadratic: bool = False):
    n = cfg.sensor.pupil_grid_nodes
    coordinates = np.linspace(
        -cfg.sensor.pupil_diameter_m / 2.0,
        cfg.sensor.pupil_diameter_m / 2.0,
        n,
    )
    x, y = np.meshgrid(coordinates, coordinates, indexing="xy")
    phase = amplitude * (x**2 + y**2) if quadratic else amplitude * x
    return phase


def test_cog_recovers_known_subpixel_position(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    true_position = reference[4, 4] + np.array([0.37, -0.21])
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    _add_gaussian(image, true_position[0], true_position[1], cfg.sensor.spot_sigma_px, 20000.0)

    result = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert result.valid[4, 4]
    assert result.centroids[4, 4, 0] == pytest.approx(true_position[0], abs=0.01)
    assert result.centroids[4, 4, 1] == pytest.approx(true_position[1], abs=0.01)
    assert np.count_nonzero(result.dark) == result.dark.size - 1
    assert not result.saturated.any()
    assert not result.edge.any()


def test_cog_background_subtraction_and_gamma(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    true_position = reference[2, 7] + np.array([-0.43, 0.28])
    background = np.full(cfg.sensor.frame_shape, 100.0, dtype=np.float64)
    image = background.copy()
    _add_gaussian(image, true_position[0], true_position[1], cfg.sensor.spot_sigma_px, 20000.0)

    plain = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=1.0,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    corrected = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=4.0,
        background=background,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    for result in (plain, corrected):
        assert result.valid[2, 7]
        assert result.centroids[2, 7, 0] == pytest.approx(true_position[0], abs=0.01)
        assert result.centroids[2, 7, 1] == pytest.approx(true_position[1], abs=0.01)


def test_weighted_and_iwcog_recover_known_position(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    true_position = reference[6, 3] + np.array([0.31, 0.44])
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    _add_gaussian(image, true_position[0], true_position[1], cfg.sensor.spot_sigma_px, 20000.0)

    weighted = weighted_cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert weighted.valid[6, 3]
    # A single fixed Gaussian weight centred on the window is deliberately
    # biased toward that centre; it is a coarse first estimate.
    assert weighted.centroids[6, 3, 0] == pytest.approx(true_position[0], abs=0.1)
    assert weighted.centroids[6, 3, 1] == pytest.approx(true_position[1], abs=0.1)

    iwcog = iterative_weighted_cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert iwcog.valid[6, 3]
    assert iwcog.centroids[6, 3, 0] == pytest.approx(true_position[0], abs=0.01)
    assert iwcog.centroids[6, 3, 1] == pytest.approx(true_position[1], abs=0.01)


def test_numba_request_falls_back_to_numpy(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    true_position = reference[5, 5] + np.array([0.25, -0.35])
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    _add_gaussian(image, true_position[0], true_position[1], cfg.sensor.spot_sigma_px, 20000.0)
    result = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
        use_numba=True,
    )
    assert result.centroids[5, 5, 0] == pytest.approx(true_position[0], abs=0.01)
    assert isinstance(NUMBA_AVAILABLE, bool)


def test_pure_tilt_produces_uniform_slopes(cfg) -> None:
    # ``slopes_from_phase`` returns d(phase)/dx in rad/m.  Scale the phase
    # gradient so the detector sees a 1e-5 rad wavefront-angle tilt, which is
    # a measurable sub-pixel displacement for this placeholder sensor.
    phase = _phase_grid(cfg, amplitude=1.0e-5 / cfg.sensor.phase_to_angle)
    true_slopes = slopes_from_phase(phase, cfg.sensor)
    angle_slopes = true_slopes * cfg.sensor.phase_to_angle
    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    positions = simulator.spot_positions(true_slopes)
    image = _render_positions(cfg.sensor, positions)

    result = cog_centroids(
        image,
        simulator.reference_centroids,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert result.valid.all()
    slope_result = compute_slopes(
        result.centroids,
        simulator.reference_centroids,
        cfg.sensor,
        result.valid,
    )
    assert np.allclose(slope_result.slopes[0], angle_slopes[0], atol=1e-7)
    assert np.allclose(slope_result.slopes[1], 0.0, atol=1e-7)
    assert slope_result.n_invalid == 0


def test_pure_defocus_produces_linear_slopes(cfg) -> None:
    phase = _phase_grid(
        cfg, amplitude=1.0e-4 / cfg.sensor.phase_to_angle, quadratic=True
    )
    true_slopes = slopes_from_phase(phase, cfg.sensor)
    angle_slopes = true_slopes * cfg.sensor.phase_to_angle
    simulator = SensorSimulator(cfg.sensor, cfg.synthetic)
    positions = simulator.spot_positions(true_slopes)
    image = _render_positions(cfg.sensor, positions)

    result = cog_centroids(
        image,
        simulator.reference_centroids,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert result.valid.all()
    slope_result = compute_slopes(
        result.centroids,
        simulator.reference_centroids,
        cfg.sensor,
        result.valid,
    )
    assert np.allclose(slope_result.slopes, angle_slopes, atol=1e-7)


def test_all_dark_frame_is_flagged_without_nans(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    result = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert not result.valid.any()
    assert result.dark.all()
    assert np.allclose(result.centroids, reference)
    assert np.all(np.isfinite(result.centroids))

    slope_result = compute_slopes(result.centroids, reference, cfg.sensor, result.valid)
    assert slope_result.n_invalid == reference.shape[0] * reference.shape[1]
    assert slope_result.n_replaced == 0
    assert slope_result.n_unreplaced == slope_result.n_invalid
    assert np.allclose(slope_result.slopes, 0.0)


def test_saturated_frame_is_flagged(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    maximum = 2**cfg.sensor.bit_depth - 1
    image = np.full(cfg.sensor.frame_shape, maximum, dtype=np.float64)
    result = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=maximum,
    )
    assert result.saturated.all()
    assert not result.valid.any()


def test_out_of_window_and_clipped_windows_are_flagged(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    displaced = reference[4, 4] + np.array([10.0, 0.0])
    _add_gaussian(image, displaced[0], displaced[1], cfg.sensor.spot_sigma_px, 20000.0)
    result = cog_centroids(
        image,
        reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert result.edge[4, 4]
    assert not result.valid[4, 4]

    clipped_reference = np.array([[[2.0, 2.0]]], dtype=np.float64)
    clipped_image = np.zeros((32, 32), dtype=np.float64)
    _add_gaussian(clipped_image, 2.0, 2.0, cfg.sensor.spot_sigma_px, 20000.0)
    clipped = cog_centroids(
        clipped_image,
        clipped_reference,
        window_radius=cfg.pipeline.window_radius_px,
        threshold_sigma=cfg.pipeline.threshold_sigma,
        gamma=cfg.pipeline.gamma,
        max_adu=2**cfg.sensor.bit_depth - 1,
    )
    assert clipped.edge[0, 0]
    assert not clipped.valid[0, 0]


def test_neighbour_replacement_uses_valid_neighbours(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    displacement = np.zeros_like(reference)
    displacement[..., 0] = 1.0
    centroids = reference + displacement
    valid = np.ones(reference.shape[:2], dtype=bool)
    valid[3, 3] = False

    replaced = compute_slopes(
        centroids, reference, cfg.sensor, valid, neighbor_replacement=True
    )
    expected = cfg.sensor.rad_per_px
    assert replaced.n_invalid == 1
    assert replaced.n_replaced == 1
    assert replaced.n_unreplaced == 0
    assert replaced.replaced[3, 3]
    assert replaced.slopes[0, 3, 3] == pytest.approx(expected)
    assert replaced.slopes[1, 3, 3] == pytest.approx(0.0)
    assert replaced.valid_fraction == pytest.approx(0.99)

    not_replaced = compute_slopes(
        centroids, reference, cfg.sensor, valid, neighbor_replacement=False
    )
    assert not_replaced.n_replaced == 0
    assert not_replaced.n_unreplaced == 1
    assert not_replaced.slopes[0, 3, 3] == 0.0


def test_corner_replacement_uses_available_neighbours(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    displacement = np.zeros_like(reference)
    displacement[..., 1] = -2.0
    centroids = reference + displacement
    valid = np.ones(reference.shape[:2], dtype=bool)
    valid[0, 0] = False
    result = compute_slopes(centroids, reference, cfg.sensor, valid)
    assert result.replaced[0, 0]
    assert result.slopes[1, 0, 0] == pytest.approx(-2.0 * cfg.sensor.rad_per_px)


def test_input_validation(cfg) -> None:
    reference = nominal_centroids(cfg.sensor)
    image = np.zeros(cfg.sensor.frame_shape, dtype=np.float64)
    with pytest.raises(ValueError):
        cog_centroids(
            image,
            reference,
            window_radius=8,
            threshold_sigma=5.0,
            gamma=0.0,
        )
    with pytest.raises(ValueError):
        cog_centroids(
            image,
            reference,
            window_radius=8,
            threshold_sigma=5.0,
            gamma=4.0,
            background=np.zeros((10, 10)),
        )
    with pytest.raises(ValueError):
        compute_slopes(reference, reference, cfg.sensor, np.ones((9, 9), dtype=bool))
