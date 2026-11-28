"""Tests for configuration loading, validation and ASSUMED detection."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from shwfs.config import (
    ConfigError,
    environment_info,
    find_assumed_fields,
    load_config,
)


def test_default_config_loads(cfg) -> None:
    assert cfg.sensor.lenslet_count == 10
    assert cfg.sensor.frame_shape == (320, 320)
    assert cfg.dm.calibration_validated is False
    assert cfg.pipeline.centroid_method in {"cog", "weighted", "iwcog"}
    assert cfg.synthetic.seeds.tuning_seeds
    assert cfg.ml.device == "cpu"
    assert len(cfg.config_hash) == 16


def test_derived_sensor_properties(cfg) -> None:
    sensor = cfg.sensor
    assert sensor.n_subapertures == 100
    assert sensor.pupil_grid_nodes == 11
    assert sensor.subaperture_size_m == pytest.approx(0.02)
    assert sensor.spot_separation_px == pytest.approx(20.0)
    assert sensor.rad_per_px == pytest.approx(2.5e-5)
    assert sensor.px_per_rad == pytest.approx(40000.0)
    assert sensor.pupil_demagnification == pytest.approx(100.0)


def test_config_hash_is_stable(default_config_dir: Path) -> None:
    first = load_config(default_config_dir)
    second = load_config(default_config_dir)
    assert first.config_hash == second.config_hash


def test_config_hash_changes_with_values(config_dir: Path) -> None:
    before = load_config(config_dir).config_hash
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8").replace("gamma: 4.0", "gamma: 3.0")
    path.write_text(text, encoding="utf-8")
    after = load_config(config_dir).config_hash
    assert before != after


def test_assumed_fields_are_detected(cfg) -> None:
    assumed = set(cfg.assumed_fields)
    assert "sensor.lenslet_count" in assumed
    assert "sensor.frame_interval_s" in assumed
    assert "dm.coupling" in assumed
    assert "pipeline.centroid_method" in assumed
    assert "synthetic.r0_m" in assumed
    assert "ml.reconstructor.epochs" in assumed
    assert "dm.calibration_validated" not in assumed


def test_assumed_values_are_logged(default_config_dir: Path, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="shwfs.config"):
        load_config(default_config_dir)
    assert "ASSUMED PLACEHOLDER" in caplog.text
    assert "sensor.lenslet_count" in caplog.text
    assert "dm.coupling" in caplog.text


def test_find_assumed_fields_handles_nested_and_flow(tmp_path: Path) -> None:
    path = tmp_path / "sample.yaml"
    path.write_text(
        "a: 1  # ASSUMED PLACEHOLDER\n"
        "b:\n"
        "  c: 2.0  # ASSUMED PLACEHOLDER\n"
        "  d: 3.0\n"
        "e: [1, 2]  # ASSUMED PLACEHOLDER\n",
        encoding="utf-8",
    )
    found = dict(find_assumed_fields(path))
    assert found["a"] == "1"
    assert found["b.c"] == "2.0"
    assert "b.d" not in found
    assert found["e[0]"] == "1"
    assert found["e[1]"] == "2"


def test_overlapping_tuning_and_test_seeds_fail_loudly(config_dir: Path) -> None:
    path = config_dir / "synthetic.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "test_seeds: [201, 202, 203]", "test_seeds: [101, 202, 203]"
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="disjoint"):
        load_config(config_dir)


def test_duplicate_test_seeds_rejected(config_dir: Path) -> None:
    path = config_dir / "synthetic.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "test_seeds: [201, 202, 203]", "test_seeds: [201, 201, 203]"
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="duplicate"):
        load_config(config_dir)


def test_negative_lenslet_count_rejected(config_dir: Path) -> None:
    path = config_dir / "sensor.yaml"
    text = path.read_text(encoding="utf-8").replace("lenslet_count: 10", "lenslet_count: -10")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="lenslet_count"):
        load_config(config_dir)


def test_unknown_key_rejected(config_dir: Path) -> None:
    path = config_dir / "sensor.yaml"
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\nunknown_sensor_key: 1  # ASSUMED PLACEHOLDER\n")
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(config_dir)


def test_frame_too_small_rejected(config_dir: Path) -> None:
    path = config_dir / "sensor.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "frame_width_px: 320", "frame_width_px: 100"
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="frame is too small"):
        load_config(config_dir)


def test_window_too_large_rejected(config_dir: Path) -> None:
    path = config_dir / "pipeline.yaml"
    text = path.read_text(encoding="utf-8").replace(
        "window_radius_px: 8", "window_radius_px: 15"
    )
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="window_radius_px"):
        load_config(config_dir)


def test_missing_file_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="missing configuration file"):
        load_config(tmp_path)


def test_to_dict_is_json_serialisable(cfg) -> None:
    payload = cfg.to_dict()
    encoded = json.dumps(payload)
    assert '"sensor"' in encoded
    assert payload["dm"]["calibration_validated"] is False


def test_environment_info_has_versions() -> None:
    info = environment_info()
    assert "python" in info
    assert "numpy" in info["packages"]
    assert "torch" in info["packages"]
    assert info["cpu_count"] is None or info["cpu_count"] >= 1
