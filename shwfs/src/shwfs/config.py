"""Configuration loading and validation.

The project rule is that no sensor, deformable-mirror or optical number may be
hard-coded outside YAML.  This module is the single place where YAML values
enter the code base.  It:

* parses the five configuration files into frozen dataclasses,
* validates every value and cross-file consistency at start-up,
* detects values annotated ``# ASSUMED PLACEHOLDER`` in the YAML source and
  reports them in the log,
* computes a stable configuration hash for result tables.

All angles in the configuration are radians, all lengths metres and all times
seconds unless a field name says otherwise.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

LOGGER = logging.getLogger(__name__)

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
CONFIG_FILES = ("sensor", "dm", "pipeline", "synthetic", "ml")
ASSUMED_TAG = "ASSUMED"


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


# ---------------------------------------------------------------------------
# Small validation helpers
# ---------------------------------------------------------------------------


def _check_keys(data: Mapping[str, Any], cls: type, path: str) -> None:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: expected a mapping, got {type(data).__name__}")
    expected = {f.name for f in fields(cls)}
    missing = expected - set(data)
    extra = set(data) - expected
    if missing:
        raise ConfigError(f"{path}: missing keys {sorted(missing)}")
    if extra:
        raise ConfigError(f"{path}: unknown keys {sorted(extra)}")


def _as_int(value: Any, path: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}: expected int, got {value!r}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{path}: expected >= {minimum}, got {value}")
    return value


def _as_float(value: Any, path: str, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{path}: expected float, got {value!r}")
    result = float(value)
    if positive and not result > 0.0:
        raise ConfigError(f"{path}: expected a positive value, got {result}")
    return result


def _as_bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{path}: expected bool, got {value!r}")
    return value


def _as_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{path}: expected a non-empty string, got {value!r}")
    return value


def _as_choice(value: Any, path: str, choices: tuple[str, ...]) -> str:
    text = _as_str(value, path)
    if text not in choices:
        raise ConfigError(f"{path}: expected one of {choices}, got {text!r}")
    return text


def _as_int_list(value: Any, path: str) -> tuple[int, ...]:
    if not isinstance(value, list) or not value:
        raise ConfigError(f"{path}: expected a non-empty list of integers")
    return tuple(_as_int(item, f"{path}[{i}]", minimum=0) for i, item in enumerate(value))


def _as_optional_str(value: Any, path: str) -> str | None:
    if value is None:
        return None
    return _as_str(value, path)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfigMeta:
    """Provenance of one YAML file."""

    source: str
    description: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str) -> ConfigMeta:
        _check_keys(data, cls, path)
        return cls(
            source=_as_str(data["source"], f"{path}.source"),
            description=_as_str(data["description"], f"{path}.description"),
        )


@dataclass(frozen=True)
class SensorConfig:
    """Shack-Hartmann geometry and timing.

    ``lenslet_pitch_m`` is the pitch at the lenslet array after pupil
    demagnification.  The nominal spot separation on the detector is
    ``lenslet_pitch_m / pixel_size_m`` pixels.  The telescope pupil diameter is
    ``pupil_diameter_m``; the Fried subaperture size is
    ``pupil_diameter_m / lenslet_count``.
    """

    meta: ConfigMeta
    lenslet_count: int
    lenslet_pitch_m: float
    focal_length_m: float
    pixel_size_m: float
    frame_width_px: int
    frame_height_px: int
    wavelength_m: float
    pupil_diameter_m: float
    frame_interval_s: float
    bit_depth: int
    pupil_obstruction_ratio: float
    spot_sigma_px: float
    gain_e_per_adu: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "sensor") -> SensorConfig:
        _check_keys(data, cls, path)
        return cls(
            meta=ConfigMeta.from_dict(data["meta"], f"{path}.meta"),
            lenslet_count=_as_int(data["lenslet_count"], f"{path}.lenslet_count", minimum=2),
            lenslet_pitch_m=_as_float(data["lenslet_pitch_m"], f"{path}.lenslet_pitch_m", True),
            focal_length_m=_as_float(data["focal_length_m"], f"{path}.focal_length_m", True),
            pixel_size_m=_as_float(data["pixel_size_m"], f"{path}.pixel_size_m", True),
            frame_width_px=_as_int(data["frame_width_px"], f"{path}.frame_width_px", minimum=8),
            frame_height_px=_as_int(data["frame_height_px"], f"{path}.frame_height_px", minimum=8),
            wavelength_m=_as_float(data["wavelength_m"], f"{path}.wavelength_m", True),
            pupil_diameter_m=_as_float(
                data["pupil_diameter_m"], f"{path}.pupil_diameter_m", True
            ),
            frame_interval_s=_as_float(
                data["frame_interval_s"], f"{path}.frame_interval_s", True
            ),
            bit_depth=_as_int(data["bit_depth"], f"{path}.bit_depth", minimum=8),
            pupil_obstruction_ratio=_as_float(
                data["pupil_obstruction_ratio"], f"{path}.pupil_obstruction_ratio"
            ),
            spot_sigma_px=_as_float(data["spot_sigma_px"], f"{path}.spot_sigma_px", True),
            gain_e_per_adu=_as_float(
                data["gain_e_per_adu"], f"{path}.gain_e_per_adu", True
            ),
        )

    @property
    def n_subapertures(self) -> int:
        """Number of lenslets in the square array."""
        return self.lenslet_count * self.lenslet_count

    @property
    def pupil_grid_nodes(self) -> int:
        """Number of phase nodes per side of the Fried grid."""
        return self.lenslet_count + 1

    @property
    def subaperture_size_m(self) -> float:
        """Fried subaperture size in the telescope pupil."""
        return self.pupil_diameter_m / self.lenslet_count

    @property
    def spot_separation_px(self) -> float:
        """Nominal separation of neighbouring spots on the detector, in pixels."""
        return self.lenslet_pitch_m / self.pixel_size_m

    @property
    def rad_per_px(self) -> float:
        """Small-angle wavefront slope corresponding to one detector pixel."""
        return self.pixel_size_m / self.focal_length_m

    @property
    def px_per_rad(self) -> float:
        """Detector displacement in pixels for one radian of wavefront slope."""
        return 1.0 / self.rad_per_px

    @property
    def phase_to_angle(self) -> float:
        """Wavefront-angle radians per optical-phase radian: ``lambda / (2 pi)``."""
        return self.wavelength_m / (2.0 * math.pi)

    @property
    def phase_rad_per_px(self) -> float:
        """Optical-phase gradient radians per detector pixel."""
        return self.rad_per_px / self.phase_to_angle

    @property
    def pupil_demagnification(self) -> float:
        """Telescope pupil diameter divided by the lenslet-array diameter."""
        return self.pupil_diameter_m / (self.lenslet_count * self.lenslet_pitch_m)

    @property
    def frame_shape(self) -> tuple[int, int]:
        """Detector frame shape as ``(height, width)``."""
        return (self.frame_height_px, self.frame_width_px)


@dataclass(frozen=True)
class DMConfig:
    """Deformable-mirror model and command safety limits."""

    meta: ConfigMeta
    actuator_grid: int
    actuator_pitch_m: float
    coupling: float
    influence_model: str
    stroke_min_rad: float
    stroke_max_rad: float
    regularization: float
    svd_truncation: float
    calibration_validated: bool

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "dm") -> DMConfig:
        _check_keys(data, cls, path)
        cfg = cls(
            meta=ConfigMeta.from_dict(data["meta"], f"{path}.meta"),
            actuator_grid=_as_int(data["actuator_grid"], f"{path}.actuator_grid", minimum=2),
            actuator_pitch_m=_as_float(
                data["actuator_pitch_m"], f"{path}.actuator_pitch_m", True
            ),
            coupling=_as_float(data["coupling"], f"{path}.coupling"),
            influence_model=_as_choice(
                data["influence_model"], f"{path}.influence_model", ("gaussian",)
            ),
            stroke_min_rad=_as_float(data["stroke_min_rad"], f"{path}.stroke_min_rad"),
            stroke_max_rad=_as_float(data["stroke_max_rad"], f"{path}.stroke_max_rad"),
            regularization=_as_float(
                data["regularization"], f"{path}.regularization", True
            ),
            svd_truncation=_as_float(
                data["svd_truncation"], f"{path}.svd_truncation", True
            ),
            calibration_validated=_as_bool(
                data["calibration_validated"], f"{path}.calibration_validated"
            ),
        )
        if not 0.0 <= cfg.coupling < 1.0:
            raise ConfigError(f"{path}.coupling: expected 0 <= coupling < 1")
        if cfg.stroke_min_rad >= cfg.stroke_max_rad:
            raise ConfigError(f"{path}: stroke_min_rad must be < stroke_max_rad")
        if not 0.0 < cfg.svd_truncation < 1.0:
            raise ConfigError(f"{path}.svd_truncation: expected 0 < value < 1")
        return cfg


@dataclass(frozen=True)
class NoiseConfig:
    """Detector noise parameters for the synthetic sensor."""

    photons_per_spot: float
    read_noise_e: float
    dark_current_e_per_s: float
    crosstalk_fraction: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "synthetic.noise") -> NoiseConfig:
        _check_keys(data, cls, path)
        cfg = cls(
            photons_per_spot=_as_float(
                data["photons_per_spot"], f"{path}.photons_per_spot", True
            ),
            read_noise_e=_as_float(data["read_noise_e"], f"{path}.read_noise_e"),
            dark_current_e_per_s=_as_float(
                data["dark_current_e_per_s"], f"{path}.dark_current_e_per_s"
            ),
            crosstalk_fraction=_as_float(
                data["crosstalk_fraction"], f"{path}.crosstalk_fraction"
            ),
        )
        if not 0.0 <= cfg.crosstalk_fraction < 1.0:
            raise ConfigError(f"{path}.crosstalk_fraction: expected 0 <= value < 1")
        return cfg


@dataclass(frozen=True)
class PhaseScreenConfig:
    """Phase-screen generator settings."""

    grid_size: int
    method: str
    screen_scale_factor: float
    subharmonics: bool

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], path: str = "synthetic.phase_screen"
    ) -> PhaseScreenConfig:
        _check_keys(data, cls, path)
        return cls(
            grid_size=_as_int(data["grid_size"], f"{path}.grid_size", minimum=32),
            method=_as_choice(data["method"], f"{path}.method", ("fft",)),
            screen_scale_factor=_as_float(
                data["screen_scale_factor"], f"{path}.screen_scale_factor", True
            ),
            subharmonics=_as_bool(data["subharmonics"], f"{path}.subharmonics"),
        )


@dataclass(frozen=True)
class SeedsConfig:
    """Disjoint tuning and test seeds.

    Tuning and test lists must not overlap; the loader enforces this so that a
    tuning run cannot silently score itself on test data.
    """

    tuning_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    demo_seed: int

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "synthetic.seeds") -> SeedsConfig:
        _check_keys(data, cls, path)
        cfg = cls(
            tuning_seeds=_as_int_list(data["tuning_seeds"], f"{path}.tuning_seeds"),
            test_seeds=_as_int_list(data["test_seeds"], f"{path}.test_seeds"),
            demo_seed=_as_int(data["demo_seed"], f"{path}.demo_seed", minimum=0),
        )
        overlap = set(cfg.tuning_seeds) & set(cfg.test_seeds)
        if overlap:
            raise ConfigError(
                f"{path}: tuning_seeds and test_seeds must be disjoint; overlap={sorted(overlap)}"
            )
        if len(set(cfg.tuning_seeds)) != len(cfg.tuning_seeds):
            raise ConfigError(f"{path}.tuning_seeds: duplicate seeds are not allowed")
        if len(set(cfg.test_seeds)) != len(cfg.test_seeds):
            raise ConfigError(f"{path}.test_seeds: duplicate seeds are not allowed")
        return cfg


@dataclass(frozen=True)
class SyntheticConfig:
    """Turbulence and noise scenario for synthetic validation."""

    meta: ConfigMeta
    r0_m: float
    l0_m: float
    wind_speed_m_s: float
    wind_direction_deg: float
    n_frames: int
    noise: NoiseConfig
    phase_screen: PhaseScreenConfig
    seeds: SeedsConfig

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "synthetic") -> SyntheticConfig:
        _check_keys(data, cls, path)
        return cls(
            meta=ConfigMeta.from_dict(data["meta"], f"{path}.meta"),
            r0_m=_as_float(data["r0_m"], f"{path}.r0_m", True),
            l0_m=_as_float(data["l0_m"], f"{path}.l0_m", True),
            wind_speed_m_s=_as_float(data["wind_speed_m_s"], f"{path}.wind_speed_m_s", True),
            wind_direction_deg=_as_float(
                data["wind_direction_deg"], f"{path}.wind_direction_deg"
            ),
            n_frames=_as_int(data["n_frames"], f"{path}.n_frames", minimum=2),
            noise=NoiseConfig.from_dict(data["noise"], f"{path}.noise"),
            phase_screen=PhaseScreenConfig.from_dict(
                data["phase_screen"], f"{path}.phase_screen"
            ),
            seeds=SeedsConfig.from_dict(data["seeds"], f"{path}.seeds"),
        )


@dataclass(frozen=True)
class PipelineSettings:
    """Per-frame processing choices."""

    meta: ConfigMeta
    centroid_method: str
    threshold_sigma: float
    window_radius_px: int
    gamma: float
    background_subtraction: bool
    background_frames: int
    waffle_handling: str
    zernike_modes: int
    zonal_regularization: float
    reference_mode: str
    reference_file: str | None
    calibration_block_frames: int
    neighbor_replacement: bool
    min_valid_fraction: float

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "pipeline") -> PipelineSettings:
        _check_keys(data, cls, path)
        cfg = cls(
            meta=ConfigMeta.from_dict(data["meta"], f"{path}.meta"),
            centroid_method=_as_choice(
                data["centroid_method"], f"{path}.centroid_method", ("cog", "weighted", "iwcog")
            ),
            threshold_sigma=_as_float(
                data["threshold_sigma"], f"{path}.threshold_sigma"
            ),
            window_radius_px=_as_int(
                data["window_radius_px"], f"{path}.window_radius_px", minimum=1
            ),
            gamma=_as_float(data["gamma"], f"{path}.gamma", True),
            background_subtraction=_as_bool(
                data["background_subtraction"], f"{path}.background_subtraction"
            ),
            background_frames=_as_int(
                data["background_frames"], f"{path}.background_frames", minimum=1
            ),
            waffle_handling=_as_choice(
                data["waffle_handling"],
                f"{path}.waffle_handling",
                ("off", "project_out", "constrain"),
            ),
            zernike_modes=_as_int(data["zernike_modes"], f"{path}.zernike_modes", minimum=2),
            zonal_regularization=_as_float(
                data["zonal_regularization"], f"{path}.zonal_regularization", True
            ),
            reference_mode=_as_choice(
                data["reference_mode"],
                f"{path}.reference_mode",
                ("geometric", "file", "calibration_block"),
            ),
            reference_file=_as_optional_str(data["reference_file"], f"{path}.reference_file"),
            calibration_block_frames=_as_int(
                data["calibration_block_frames"], f"{path}.calibration_block_frames", minimum=1
            ),
            neighbor_replacement=_as_bool(
                data["neighbor_replacement"], f"{path}.neighbor_replacement"
            ),
            min_valid_fraction=_as_float(
                data["min_valid_fraction"], f"{path}.min_valid_fraction"
            ),
        )
        if not 0.0 <= cfg.min_valid_fraction <= 1.0:
            raise ConfigError(f"{path}.min_valid_fraction: expected 0 <= value <= 1")
        if cfg.reference_mode == "file" and cfg.reference_file is None:
            raise ConfigError(f"{path}: reference_file is required when reference_mode=file")
        return cfg


@dataclass(frozen=True)
class MLReconstructorConfig:
    """CNN reconstructor hyperparameters."""

    input: str
    epochs: int
    batch_size: int
    learning_rate: float
    hidden_channels: int
    zernike_modes: int
    train_samples: int
    val_samples: int
    seed: int

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], path: str = "ml.reconstructor"
    ) -> MLReconstructorConfig:
        _check_keys(data, cls, path)
        return cls(
            input=_as_choice(data["input"], f"{path}.input", ("spot_images", "slopes")),
            epochs=_as_int(data["epochs"], f"{path}.epochs", minimum=1),
            batch_size=_as_int(data["batch_size"], f"{path}.batch_size", minimum=1),
            learning_rate=_as_float(data["learning_rate"], f"{path}.learning_rate", True),
            hidden_channels=_as_int(
                data["hidden_channels"], f"{path}.hidden_channels", minimum=1
            ),
            zernike_modes=_as_int(data["zernike_modes"], f"{path}.zernike_modes", minimum=2),
            train_samples=_as_int(data["train_samples"], f"{path}.train_samples", minimum=1),
            val_samples=_as_int(data["val_samples"], f"{path}.val_samples", minimum=1),
            seed=_as_int(data["seed"], f"{path}.seed", minimum=0),
        )


@dataclass(frozen=True)
class MLPredictorConfig:
    """Temporal predictor hyperparameters."""

    model: str
    horizon_frames: int
    context_frames: int
    hidden_size: int
    epochs: int
    batch_size: int
    learning_rate: float
    train_sequences: int
    seed: int

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], path: str = "ml.predictor"
    ) -> MLPredictorConfig:
        _check_keys(data, cls, path)
        return cls(
            model=_as_choice(data["model"], f"{path}.model", ("gru", "mlp")),
            horizon_frames=_as_int(data["horizon_frames"], f"{path}.horizon_frames", minimum=1),
            context_frames=_as_int(
                data["context_frames"], f"{path}.context_frames", minimum=1
            ),
            hidden_size=_as_int(data["hidden_size"], f"{path}.hidden_size", minimum=1),
            epochs=_as_int(data["epochs"], f"{path}.epochs", minimum=1),
            batch_size=_as_int(data["batch_size"], f"{path}.batch_size", minimum=1),
            learning_rate=_as_float(data["learning_rate"], f"{path}.learning_rate", True),
            train_sequences=_as_int(
                data["train_sequences"], f"{path}.train_sequences", minimum=1
            ),
            seed=_as_int(data["seed"], f"{path}.seed", minimum=0),
        )


@dataclass(frozen=True)
class MLConfig:
    """All machine-learning baseline settings."""

    meta: ConfigMeta
    reconstructor: MLReconstructorConfig
    predictor: MLPredictorConfig
    device: str

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], path: str = "ml") -> MLConfig:
        _check_keys(data, cls, path)
        return cls(
            meta=ConfigMeta.from_dict(data["meta"], f"{path}.meta"),
            reconstructor=MLReconstructorConfig.from_dict(
                data["reconstructor"], f"{path}.reconstructor"
            ),
            predictor=MLPredictorConfig.from_dict(data["predictor"], f"{path}.predictor"),
            device=_as_choice(data["device"], f"{path}.device", ("cpu", "cuda")),
        )


@dataclass(frozen=True)
class PipelineConfig:
    """Aggregate configuration used by every module."""

    sensor: SensorConfig
    dm: DMConfig
    pipeline: PipelineSettings
    synthetic: SyntheticConfig
    ml: MLConfig
    config_hash: str
    assumed_fields: tuple[str, ...]
    config_dir: str

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot (without the aggregate metadata)."""
        return {
            "sensor": asdict(self.sensor),
            "dm": asdict(self.dm),
            "pipeline": asdict(self.pipeline),
            "synthetic": asdict(self.synthetic),
            "ml": asdict(self.ml),
        }


# ---------------------------------------------------------------------------
# ASSUMED-placeholder detection
# ---------------------------------------------------------------------------


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"missing configuration file: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - exercised by malformed YAML tests
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top-level YAML must be a mapping")
    return data


def find_assumed_fields(path: Path) -> list[tuple[str, str]]:
    """Find scalars whose YAML source line contains ``ASSUMED``.

    Returns a list of ``(dotted.path, raw_value)`` pairs.  Line numbers come
    from ``yaml.compose`` so that block mappings, flow sequences and nested
    structures are all handled without a hand-maintained list.
    """
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    root = yaml.compose(text)
    if root is None:
        return []
    found: list[tuple[str, str]] = []

    def walk(node: yaml.Node, prefix: str) -> None:
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                key = str(key_node.value)
                child = f"{prefix}.{key}" if prefix else key
                walk(value_node, child)
        elif isinstance(node, yaml.SequenceNode):
            for index, value_node in enumerate(node.value):
                walk(value_node, f"{prefix}[{index}]")
        else:
            line = lines[node.start_mark.line] if node.start_mark.line < len(lines) else ""
            if ASSUMED_TAG in line:
                found.append((prefix, str(node.value)))

    walk(root, "")
    return found


def _log_assumed(assumed: tuple[tuple[str, str], ...]) -> None:
    if not assumed:
        LOGGER.warning("no ASSUMED placeholders found; verify that real values are calibrated")
        return
    LOGGER.warning(
        "%d ASSUMED PLACEHOLDER value(s) in use; these are not measurements:",
        len(assumed),
    )
    for path, value in assumed:
        LOGGER.warning("  ASSUMED %s = %s", path, value)


# ---------------------------------------------------------------------------
# Cross-file validation and loading
# ---------------------------------------------------------------------------


def _validate_cross(cfg: PipelineConfig) -> None:
    sensor = cfg.sensor
    pipe = cfg.pipeline
    dm = cfg.dm
    synth = cfg.synthetic

    if not 0.0 <= sensor.pupil_obstruction_ratio < 1.0:
        raise ConfigError("sensor.pupil_obstruction_ratio: expected 0 <= value < 1")

    separation = sensor.spot_separation_px
    if separation <= 2.0 * pipe.window_radius_px:
        raise ConfigError(
            "pipeline.window_radius_px is too large for the spot separation: "
            f"{pipe.window_radius_px} px radius vs {separation:.1f} px separation"
        )
    required_px = (sensor.lenslet_count - 1) * separation + 2.0 * pipe.window_radius_px
    available_px = min(sensor.frame_width_px, sensor.frame_height_px)
    if required_px > available_px:
        raise ConfigError(
            "detector frame is too small for the lenslet array: "
            f"need >= {required_px:.1f} px, have {available_px} px"
        )

    if pipe.zernike_modes > 2 * sensor.n_subapertures:
        raise ConfigError(
            "pipeline.zernike_modes exceeds the number of slope measurements: "
            f"{pipe.zernike_modes} > {2 * sensor.n_subapertures}"
        )
    if pipe.zernike_modes > sensor.pupil_grid_nodes**2 - 1:
        raise ConfigError(
            "pipeline.zernike_modes exceeds the number of phase nodes: "
            f"{pipe.zernike_modes} > {sensor.pupil_grid_nodes**2 - 1}"
        )

    if dm.actuator_pitch_m * (dm.actuator_grid - 1) > sensor.pupil_diameter_m * 1.001:
        raise ConfigError(
            "dm actuator grid is larger than the pupil: "
            f"{dm.actuator_pitch_m * (dm.actuator_grid - 1):.4f} m "
            f"> {sensor.pupil_diameter_m:.4f} m"
        )

    if synth.l0_m <= synth.r0_m:
        LOGGER.warning(
            "synthetic.l0_m (%.3f m) <= r0_m (%.3f m); von Karman screens will be dominated "
            "by the outer scale",
            synth.l0_m,
            synth.r0_m,
        )

    if dm.calibration_validated:
        LOGGER.warning(
            "dm.calibration_validated=true: command files may be produced. "
            "This software still never writes to hardware."
        )
    else:
        LOGGER.info(
            "dm.calibration_validated=false: actuator commands are analysis-only and "
            "will be refused for hardware use"
        )


def load_config(config_dir: str | Path | None = None) -> PipelineConfig:
    """Load, validate and hash the five YAML configuration files.

    Parameters
    ----------
    config_dir:
        Directory containing ``sensor.yaml``, ``dm.yaml``, ``pipeline.yaml``,
        ``synthetic.yaml`` and ``ml.yaml``.  Defaults to the repository's
        ``configs/`` directory.

    Returns
    -------
    PipelineConfig
        Frozen, validated configuration aggregate.

    Raises
    ------
    ConfigError
        If a file is missing, a key is unknown, a value is out of range, or
        tuning and test seeds overlap.
    """
    directory = Path(config_dir) if config_dir is not None else DEFAULT_CONFIG_DIR
    raw: dict[str, dict[str, Any]] = {}
    assumed: list[tuple[str, str]] = []

    for name in CONFIG_FILES:
        path = directory / f"{name}.yaml"
        raw[name] = _read_yaml(path)
        for field_path, value in find_assumed_fields(path):
            assumed.append((f"{name}.{field_path}", value))

    sensor = SensorConfig.from_dict(raw["sensor"], "sensor")
    dm = DMConfig.from_dict(raw["dm"], "dm")
    pipeline = PipelineSettings.from_dict(raw["pipeline"], "pipeline")
    synthetic = SyntheticConfig.from_dict(raw["synthetic"], "synthetic")
    ml = MLConfig.from_dict(raw["ml"], "ml")

    payload = json.dumps(raw, sort_keys=True, separators=(",", ":"), default=str)
    config_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    cfg = PipelineConfig(
        sensor=sensor,
        dm=dm,
        pipeline=pipeline,
        synthetic=synthetic,
        ml=ml,
        config_hash=config_hash,
        assumed_fields=tuple(path for path, _ in assumed),
        config_dir=str(directory.resolve()),
    )
    _validate_cross(cfg)
    _log_assumed(tuple(assumed))
    LOGGER.info("configuration hash %s loaded from %s", config_hash, cfg.config_dir)
    return cfg


def environment_info() -> dict[str, Any]:
    """Collect versions and a coarse hardware description for result tables.

    Importing PyTorch is intentionally avoided here because it is slow; the
    installed distribution version is read from package metadata instead.
    """
    packages = ("numpy", "scipy", "opencv-python", "matplotlib", "torch", "PyYAML", "pytest")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "packages": versions,
    }
