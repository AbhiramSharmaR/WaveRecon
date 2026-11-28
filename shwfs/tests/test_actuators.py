"""Known-answer and safety tests for the DM model and command writer."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from shwfs.actuators.commands import (
    CommandSafetyError,
    CommandWriteError,
    StrokeLimitError,
    apply_stroke_limits,
    build_one_step_matrix,
    compute_commands,
    compute_commands_from_slopes,
    write_commands,
)
from shwfs.actuators.influence import (
    actuator_positions,
    actuator_sigma,
    build_command_matrix,
    build_influence_model,
)
from shwfs.reconstruction.fried_geometry import build_fried_geometry
from shwfs.reconstruction.zonal import build_zonal_reconstructor


def _command_matrix(cfg):
    model = build_influence_model(cfg.sensor, cfg.dm)
    command_matrix = build_command_matrix(
        model.matrix, cfg.dm.regularization, cfg.dm.svd_truncation
    )
    return model, command_matrix


def test_influence_model_geometry_and_coupling(cfg) -> None:
    model = build_influence_model(cfg.sensor, cfg.dm)
    assert model.matrix.shape == (
        cfg.sensor.pupil_grid_nodes**2,
        cfg.dm.actuator_grid**2,
    )
    assert model.n_actuators == cfg.dm.actuator_grid**2
    assert model.rank == cfg.dm.actuator_grid**2
    assert np.isfinite(model.condition_number)
    assert model.condition_number > 1.0
    assert model.matrix.min() >= 0.0
    # The actuator grid and the Fried nodes are not co-located, so the peak
    # sampled influence is slightly below 1.
    assert 0.9 < model.matrix.max() <= 1.0

    sigma = actuator_sigma(cfg.dm.actuator_pitch_m, cfg.dm.coupling)
    assert sigma == pytest.approx(model.sigma_m)
    coupling = np.exp(-cfg.dm.actuator_pitch_m**2 / (2.0 * sigma**2))
    assert coupling == pytest.approx(cfg.dm.coupling)
    assert actuator_positions(cfg.dm).shape == (cfg.dm.actuator_grid**2, 2)


def test_command_matrix_regularised_inverse(cfg) -> None:
    model, command_matrix = _command_matrix(cfg)
    assert command_matrix.shape == (model.n_actuators, model.n_nodes)
    rng = np.random.default_rng(12)
    commands = rng.normal(scale=0.1, size=model.n_actuators)
    recovered = command_matrix @ (model.matrix @ commands)
    assert np.linalg.norm(recovered - commands) / np.linalg.norm(commands) < 0.01


def test_one_step_and_two_step_commands_agree(cfg) -> None:
    model, command_matrix = _command_matrix(cfg)
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_zonal_reconstructor(
        geometry.gamma, cfg.pipeline.zonal_regularization
    )
    phase = 2.0e-5 * geometry.node_x - 1.0e-5 * geometry.node_y
    slopes = geometry.gamma @ phase.ravel()
    reconstructed = reconstructor.matrix @ slopes

    two_step = compute_commands(reconstructed, command_matrix, cfg.dm, mode="refuse")
    one_step_matrix = build_one_step_matrix(command_matrix, reconstructor.matrix)
    one_step = compute_commands_from_slopes(
        slopes, one_step_matrix, cfg.dm, mode="refuse"
    )
    assert np.allclose(one_step.commands, two_step.commands, atol=1e-12)
    assert one_step.n_clipped == 0
    assert one_step.raw_within_limits


def test_stroke_clipping_and_refusal(cfg) -> None:
    raw = np.array([cfg.dm.stroke_min_rad - 1.0, 0.0, cfg.dm.stroke_max_rad + 1.0])
    clipped = apply_stroke_limits(raw, cfg.dm, mode="clip")
    assert clipped.n_clipped == 2
    assert not clipped.raw_within_limits
    assert clipped.commands[0] == cfg.dm.stroke_min_rad
    assert clipped.commands[-1] == cfg.dm.stroke_max_rad
    assert np.all(clipped.commands >= cfg.dm.stroke_min_rad)
    assert np.all(clipped.commands <= cfg.dm.stroke_max_rad)

    with pytest.raises(StrokeLimitError):
        apply_stroke_limits(raw, cfg.dm, mode="refuse")
    with pytest.raises(ValueError):
        apply_stroke_limits(raw, cfg.dm, mode="unknown")


def test_command_input_validation(cfg) -> None:
    _, command_matrix = _command_matrix(cfg)
    with pytest.raises(ValueError):
        compute_commands(np.zeros(3), command_matrix, cfg.dm)
    with pytest.raises(ValueError):
        compute_commands_from_slopes(np.zeros(3), command_matrix, cfg.dm)
    with pytest.raises(ValueError):
        build_one_step_matrix(command_matrix, np.zeros((2, 2)))


def test_write_npy_and_csv_with_sidecar(cfg, tmp_path) -> None:
    commands = np.array([0.1, -0.2, 0.3])
    npy_path = write_commands(
        tmp_path / "commands.npy",
        commands,
        cfg.dm,
        metadata={"config_hash": "test"},
    )
    loaded = np.load(npy_path)
    assert np.allclose(loaded, commands)
    sidecar = npy_path.with_suffix(".json")
    record = json.loads(sidecar.read_text(encoding="utf-8"))
    assert record["config_hash"] == "test"
    assert record["n_commands"] == 3
    assert record["file_only"] is True
    assert record["calibration_validated"] is False

    csv_path = write_commands(tmp_path / "commands.csv", commands, cfg.dm)
    loaded_csv = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    assert np.allclose(loaded_csv, commands)
    assert csv_path.with_suffix(".json").exists()


def test_hardware_intent_requires_calibration(cfg, tmp_path) -> None:
    assert cfg.dm.calibration_validated is False
    destination = tmp_path / "hardware.npy"
    with pytest.raises(CommandSafetyError):
        write_commands(destination, np.zeros(3), cfg.dm, hardware_intent=True)
    assert not destination.exists()
    assert not destination.with_suffix(".json").exists()


def test_out_of_stroke_write_is_refused(cfg, tmp_path) -> None:
    destination = tmp_path / "out.npy"
    with pytest.raises(StrokeLimitError):
        write_commands(destination, np.array([10.0]), cfg.dm)
    assert not destination.exists()


def test_validated_hardware_intent_still_writes_files_only(cfg, tmp_path, caplog) -> None:
    validated = replace(cfg.dm, calibration_validated=True)
    destination = tmp_path / "validated.npy"
    with caplog.at_level("WARNING", logger="shwfs.actuators.commands"):
        write_commands(destination, np.zeros(3), validated, hardware_intent=True)
    assert destination.exists()
    record = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["hardware_intent"] is True
    assert record["calibration_validated"] is True
    assert record["file_only"] is True
    assert "no hardware interface" in caplog.text


def test_write_rejects_unknown_suffix(cfg, tmp_path) -> None:
    with pytest.raises(CommandWriteError):
        write_commands(tmp_path / "commands.txt", np.zeros(3), cfg.dm)
