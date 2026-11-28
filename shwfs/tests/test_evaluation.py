"""Known-answer tests for metrics and latency benchmarking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from shwfs.evaluation.benchmark import (
    format_timing_table,
    summarize_timings,
    write_timing_csv,
)
from shwfs.evaluation.metrics import (
    centroid_rms,
    centroid_rms_components,
    prediction_rms,
    r0_relative_error,
    residual_wavefront_rms,
    rms,
    tau0_relative_error,
    waffle_projection,
    wavefront_rms,
    zernike_coefficient_rms,
)
from shwfs.reconstruction.waffle import waffle_basis


def test_rms_and_centroid_metrics() -> None:
    assert rms(np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5))
    assert np.isnan(rms(np.array([np.nan])))

    truth = np.array([[[10.0, 20.0], [11.0, 21.0]]])
    estimate = truth + np.array([[[3.0, 4.0], [0.0, 0.0]]])
    valid = np.array([[True, False]])
    assert centroid_rms(estimate, truth, valid) == pytest.approx(np.sqrt(12.5))
    x_rms, y_rms = centroid_rms_components(estimate, truth, valid)
    assert x_rms == pytest.approx(3.0)
    assert y_rms == pytest.approx(4.0)


def test_wavefront_and_coefficient_metrics() -> None:
    truth = np.zeros((3, 3))
    estimate = np.ones((3, 3))
    assert wavefront_rms(estimate, truth) == pytest.approx(1.0)
    mask = np.array([[True, False, False], [False, True, False], [False, False, True]])
    assert wavefront_rms(estimate, truth, mask) == pytest.approx(1.0)
    assert zernike_coefficient_rms(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == pytest.approx(
        np.sqrt(2.5)
    )
    assert prediction_rms(np.array([1.0, 2.0]), np.array([0.0, 0.0])) == pytest.approx(
        np.sqrt(2.5)
    )


def test_waffle_and_residual_metrics(cfg) -> None:
    basis = waffle_basis(cfg.sensor)
    assert waffle_projection(basis, basis) == pytest.approx(1.0)
    assert waffle_projection(np.zeros_like(basis), basis) == pytest.approx(0.0)

    influence = np.array([[1.0, 0.0], [0.0, 1.0]])
    phase = np.array([1.0, -2.0])
    commands = np.array([1.0, -2.0])
    assert residual_wavefront_rms(phase, commands, influence) == pytest.approx(0.0)
    assert residual_wavefront_rms(phase, np.zeros(2), influence) == pytest.approx(
        np.sqrt(2.5)
    )


def test_relative_errors() -> None:
    assert r0_relative_error(0.06, 0.05) == pytest.approx(0.2)
    assert tau0_relative_error(0.008, 0.01) == pytest.approx(0.2)
    assert np.isnan(r0_relative_error(float("nan"), 0.05))
    with pytest.raises(ValueError):
        r0_relative_error(0.05, 0.0)


def test_benchmark_pass_and_fail() -> None:
    timings = {
        "centroid": np.array([1_000_000, 2_000_000, 3_000_000]),
        "zonal": np.array([500_000, 500_000, 500_000]),
    }
    result = summarize_timings(timings, frame_interval_s=0.005)
    assert result.passes
    assert result.p95_passes
    assert result.total_median_ms == pytest.approx(2.5)
    assert result.frame_interval_ms == pytest.approx(5.0)
    assert "PASS" in result.message

    failed = summarize_timings(timings, frame_interval_s=0.002)
    assert not failed.passes
    assert "FAIL" in failed.message


def test_benchmark_uses_total_when_present() -> None:
    timings = {
        "centroid": np.array([1_000_000, 1_000_000]),
        "total": np.array([2_000_000, 2_000_000]),
    }
    result = summarize_timings(timings, frame_interval_s=0.003)
    assert result.total_median_ms == pytest.approx(2.0)
    assert result.passes


def test_benchmark_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        summarize_timings({}, 0.003)
    with pytest.raises(ValueError):
        summarize_timings({"a": [1, 2], "b": [1]}, 0.003)
    with pytest.raises(ValueError):
        summarize_timings({"a": [1.0, -1.0]}, 0.003)
    with pytest.raises(ValueError):
        summarize_timings({"a": [1.0]}, 0.0)


def test_timing_csv_and_table(tmp_path: Path) -> None:
    result = summarize_timings(
        {"centroid": np.array([1_000_000, 2_000_000]), "total": np.array([2_000_000, 3_000_000])},
        0.005,
    )
    path = write_timing_csv(tmp_path / "timing.csv", result)
    text = path.read_text(encoding="utf-8")
    assert "stage,count,mean_ms" in text
    assert "TOTAL" in text
    assert "frame_interval_ms" in text
    table = format_timing_table(result)
    assert "| centroid |" in table
    assert "PASS" in table
