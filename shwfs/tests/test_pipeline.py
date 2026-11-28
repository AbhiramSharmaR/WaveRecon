"""Integration tests for the setup/per-frame pipeline."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from shwfs.config import load_config
from shwfs.pipeline import Pipeline, geometric_reference_centroids
from shwfs.synthetic.sensor_sim import generate_synthetic_series, nominal_centroids


@pytest.fixture(scope="module")
def synthetic_case(default_config_dir):
    cfg = load_config(default_config_dir)
    series = generate_synthetic_series(
        cfg.sensor,
        cfg.synthetic,
        seed=cfg.synthetic.seeds.test_seeds[0],
        n_frames=4,
    )
    return cfg, series


def test_pipeline_series_shapes_and_timing(synthetic_case) -> None:
    cfg, series = synthetic_case
    pipeline = Pipeline(cfg)
    result = pipeline.process_series(series.images)
    n = cfg.sensor.lenslet_count
    assert result.centroids.shape == (4, n, n, 2)
    assert result.slopes.shape == (4, 2, n, n)
    assert result.wavefronts.shape == (4, cfg.sensor.pupil_grid_nodes, cfg.sensor.pupil_grid_nodes)
    assert result.zernike.shape == (4, cfg.pipeline.zernike_modes)
    assert result.commands.shape == (4, cfg.dm.actuator_grid**2)
    assert result.valid.shape == (4, n, n)
    assert result.frame_valid.all()
    assert np.all(result.valid)
    assert np.all(np.isfinite(result.wavefronts))
    assert np.all(np.isfinite(result.zernike))
    assert np.all(np.isfinite(result.commands))
    assert np.all(result.commands >= cfg.dm.stroke_min_rad)
    assert np.all(result.commands <= cfg.dm.stroke_max_rad)
    for key in ("preprocess", "centroid", "slopes", "zonal", "modal", "waffle", "commands", "total"):
        assert key in result.timing_ns
        assert result.timing_ns[key].shape == (4,)
        assert np.all(result.timing_ns[key] >= 0)
    assert np.all(result.timing_ns["total"] > 0)
    assert result.r0.valid
    assert np.isfinite(result.r0.r0_m)
    assert result.tau0.valid
    assert np.isfinite(result.tau0.tau0_s)
    assert result.config_hash == cfg.config_hash


def test_process_frame_matches_series_first_frame(synthetic_case) -> None:
    cfg, series = synthetic_case
    pipeline = Pipeline(cfg)
    frame = pipeline.process_frame(series.images[0], frame_index=7)
    series_result = pipeline.process_series(series.images)
    assert frame.frame_index == 7
    assert np.allclose(frame.centroids, series_result.centroids[0])
    assert np.allclose(frame.slopes, series_result.slopes[0])
    assert np.allclose(frame.wavefront, series_result.wavefronts[0])
    assert np.allclose(frame.zernike, series_result.zernike[0])
    assert np.allclose(frame.commands, series_result.commands[0])
    assert frame.valid_fraction == pytest.approx(1.0)


def test_geometric_reference_matches_synthetic_nominal(cfg) -> None:
    assert np.allclose(
        geometric_reference_centroids(cfg.sensor), nominal_centroids(cfg.sensor)
    )


def test_reference_file_mode(tmp_path, synthetic_case) -> None:
    cfg, series = synthetic_case
    path = tmp_path / "reference.npy"
    np.save(path, series.reference_centroids)
    settings = replace(
        cfg.pipeline, reference_mode="file", reference_file=str(path)
    )
    pipeline = Pipeline(replace(cfg, pipeline=settings))
    assert np.allclose(pipeline.reference, series.reference_centroids)


def test_missing_reference_file_fails_loudly(tmp_path, cfg) -> None:
    settings = replace(
        cfg.pipeline,
        reference_mode="file",
        reference_file=str(tmp_path / "missing.npy"),
    )
    with pytest.raises((FileNotFoundError, OSError)):
        Pipeline(replace(cfg, pipeline=settings))


def test_calibration_block_reference(synthetic_case) -> None:
    cfg, series = synthetic_case
    settings = replace(
        cfg.pipeline,
        reference_mode="calibration_block",
        calibration_block_frames=2,
    )
    pipeline = Pipeline(replace(cfg, pipeline=settings))
    result = pipeline.process_series(series.images)
    assert result.reference.shape == (cfg.sensor.lenslet_count, cfg.sensor.lenslet_count, 2)
    assert np.all(np.isfinite(result.reference))
    assert result.n_frames == 4


def test_dark_frame_is_flagged_without_crashing(cfg) -> None:
    pipeline = Pipeline(cfg)
    dark = np.zeros(cfg.sensor.frame_shape, dtype=np.uint16)
    result = pipeline.process_frame(dark)
    assert result.valid_fraction == 0.0
    assert not result.frame_valid
    assert np.all(np.isfinite(result.centroids))
    assert np.allclose(result.slopes, 0.0)
    assert np.allclose(result.wavefront, 0.0)
    assert np.allclose(result.commands, 0.0)


def test_one_step_command_mode(synthetic_case) -> None:
    cfg, series = synthetic_case
    pipeline = Pipeline(cfg, command_mode="one_step")
    result = pipeline.process_frame(series.images[0])
    assert result.commands.shape == (cfg.dm.actuator_grid**2,)
    assert np.all(np.isfinite(result.commands))
    assert np.all(result.commands >= cfg.dm.stroke_min_rad)
    assert np.all(result.commands <= cfg.dm.stroke_max_rad)


def test_bad_image_shape_and_modes_fail_loudly(cfg) -> None:
    pipeline = Pipeline(cfg)
    with pytest.raises(ValueError):
        pipeline.process_frame(np.zeros((3, 3), dtype=np.float64))
    with pytest.raises(ValueError):
        Pipeline(cfg, command_mode="not-a-mode")
    with pytest.raises(ValueError):
        Pipeline(cfg, stroke_mode="not-a-mode")
    with pytest.raises(ValueError):
        Pipeline(cfg, background=np.zeros((2, 2), dtype=np.float64))


def test_background_and_dark_are_combined(cfg) -> None:
    background = np.ones(cfg.sensor.frame_shape, dtype=np.float64)
    dark = np.full(cfg.sensor.frame_shape, 2.0, dtype=np.float64)
    pipeline = Pipeline(cfg, background=background, dark=dark)
    assert pipeline.background is not None
    assert np.allclose(pipeline.background, 3.0)
