"""Deterministic synthetic datasets for the ML baselines.

The builders in this module never read lab frames and never use test seeds for
training.  Reconstruction samples pair a detector image (or true slope map)
with the Zernike coefficients of the same true phase map.  Prediction samples
are sequences of true modal coefficients.

The generated arrays are plain NumPy arrays so that tests and experiments can
inspect them without importing PyTorch.  The model wrappers in
``shwfs.ml.reconstructor`` and ``shwfs.ml.predictor`` consume them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from shwfs.config import PipelineConfig
from shwfs.reconstruction.fried_geometry import build_fried_geometry
from shwfs.reconstruction.modal import build_modal_reconstructor
from shwfs.synthetic.sensor_sim import generate_synthetic_series

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = [
    "ReconstructionDataset",
    "PredictionSeries",
    "generate_reconstruction_dataset",
    "split_reconstruction_dataset",
    "generate_prediction_series",
    "build_prediction_training_windows",
    "build_prediction_test_windows",
]


@dataclass(frozen=True)
class ReconstructionDataset:
    """Flattened features, modal targets and their provenance."""

    features: FloatArray
    targets: FloatArray
    true_phase: FloatArray
    input_kind: str
    feature_shape: tuple[int, ...]
    basis: FloatArray
    node_mask: NDArray[np.bool_]
    seeds: tuple[int, ...]
    frame_indices: IntArray
    n_modes: int
    config_hash: str

    @property
    def n_samples(self) -> int:
        """Number of reconstruction samples."""
        return int(self.features.shape[0])

    def subset(self, indices: NDArray[np.int_] | slice) -> ReconstructionDataset:
        """Return a dataset containing only ``indices``."""
        selected = np.arange(self.n_samples)[indices]
        return ReconstructionDataset(
            features=self.features[selected],
            targets=self.targets[selected],
            true_phase=self.true_phase[selected],
            input_kind=self.input_kind,
            feature_shape=self.feature_shape,
            basis=self.basis,
            node_mask=self.node_mask,
            seeds=tuple(self.seeds[int(index)] for index in selected),
            frame_indices=self.frame_indices[selected],
            n_modes=self.n_modes,
            config_hash=self.config_hash,
        )


@dataclass(frozen=True)
class PredictionSeries:
    """One coefficient/phase time series with its seed."""

    coefficients: FloatArray
    phase_nodes: FloatArray
    seed: int
    frame_interval_s: float

    @property
    def n_frames(self) -> int:
        """Number of frames in the series."""
        return int(self.coefficients.shape[0])


def _modal_basis(cfg: PipelineConfig) -> tuple[FloatArray, NDArray[np.bool_]]:
    geometry = build_fried_geometry(cfg.sensor)
    reconstructor = build_modal_reconstructor(
        geometry.gamma,
        geometry.node_x,
        geometry.node_y,
        cfg.sensor.pupil_diameter_m,
        n_modes=cfg.ml.reconstructor.zernike_modes,
    )
    return reconstructor.basis, geometry.node_mask


def _phase_to_coefficients(phase_nodes: FloatArray, basis: FloatArray) -> FloatArray:
    flat = phase_nodes.reshape(phase_nodes.shape[0], -1)
    return np.linalg.lstsq(basis, flat.T, rcond=None)[0].T


def _check_seed_role(cfg: PipelineConfig, seeds: tuple[int, ...], role: str) -> None:
    if not seeds:
        raise ValueError("at least one seed is required")
    if role not in ("train", "test"):
        raise ValueError("role must be 'train' or 'test'")
    tuning = set(cfg.synthetic.seeds.tuning_seeds)
    test = set(cfg.synthetic.seeds.test_seeds)
    requested = set(seeds)
    if requested & tuning and requested & test:
        raise ValueError("seed list mixes tuning and test seeds")
    if role == "train" and not requested <= tuning:
        raise ValueError("training seeds must be a subset of tuning_seeds")
    if role == "test" and not requested <= test:
        raise ValueError("test seeds must be a subset of test_seeds")


def generate_reconstruction_dataset(
    cfg: PipelineConfig,
    seeds: tuple[int, ...] | None = None,
    *,
    role: str = "train",
    samples: int | None = None,
    input_kind: str | None = None,
) -> ReconstructionDataset:
    """Generate deterministic reconstruction samples from synthetic seeds.

    ``samples`` defaults to ``ml.reconstructor.train_samples`` for training and
    ``ml.reconstructor.val_samples`` for validation-style use.  The sample
    count is distributed across the requested seeds; each seed generates its
    own frozen-flow series, so no frame is shared between seeds.
    """
    if seeds is None:
        seeds = (
            cfg.synthetic.seeds.tuning_seeds
            if role == "train"
            else cfg.synthetic.seeds.test_seeds
        )
    _check_seed_role(cfg, tuple(seeds), role)
    kind = input_kind or cfg.ml.reconstructor.input
    if kind not in ("spot_images", "slopes"):
        raise ValueError("input_kind must be 'spot_images' or 'slopes'")
    total = (
        cfg.ml.reconstructor.train_samples
        if samples is None and role == "train"
        else cfg.ml.reconstructor.val_samples
        if samples is None
        else int(samples)
    )
    if total < 1:
        raise ValueError("samples must be >= 1")
    per_seed = int(np.ceil(total / len(seeds)))

    basis, node_mask = _modal_basis(cfg)
    feature_rows: list[FloatArray] = []
    targets: list[FloatArray] = []
    phases: list[FloatArray] = []
    sample_seeds: list[int] = []
    frame_indices: list[int] = []
    maximum = float(2**cfg.sensor.bit_depth - 1)
    for seed in seeds:
        series = generate_synthetic_series(
            cfg.sensor,
            cfg.synthetic,
            seed=int(seed),
            n_frames=per_seed,
        )
        coefficients = _phase_to_coefficients(series.phase_nodes, basis)
        for index in range(per_seed):
            if kind == "spot_images":
                feature = series.images[index].astype(np.float64) / maximum
            else:
                feature = series.true_slopes[index].astype(np.float64)
            feature_rows.append(feature.ravel())
            targets.append(coefficients[index])
            phases.append(series.phase_nodes[index])
            sample_seeds.append(int(seed))
            frame_indices.append(index)
    count = min(total, len(feature_rows))
    feature_array = np.stack(feature_rows[:count])
    if kind == "spot_images":
        feature_shape = (1,) + cfg.sensor.frame_shape
    else:
        feature_shape = (2, cfg.sensor.lenslet_count, cfg.sensor.lenslet_count)
    return ReconstructionDataset(
        features=feature_array,
        targets=np.stack(targets[:count]),
        true_phase=np.stack(phases[:count]),
        input_kind=kind,
        feature_shape=feature_shape,
        basis=basis,
        node_mask=node_mask,
        seeds=tuple(sample_seeds[:count]),
        frame_indices=np.asarray(frame_indices[:count], dtype=np.int64),
        n_modes=cfg.ml.reconstructor.zernike_modes,
        config_hash=cfg.config_hash,
    )


def split_reconstruction_dataset(
    dataset: ReconstructionDataset,
    train_samples: int,
    val_samples: int,
) -> tuple[ReconstructionDataset, ReconstructionDataset]:
    """Split a dataset into deterministic, non-overlapping train/validation sets."""
    if train_samples < 1 or val_samples < 1:
        raise ValueError("train_samples and val_samples must be positive")
    if train_samples + val_samples > dataset.n_samples:
        raise ValueError(
            f"requested {train_samples + val_samples} samples but only "
            f"{dataset.n_samples} are available"
        )
    train = dataset.subset(slice(0, train_samples))
    validation = dataset.subset(slice(train_samples, train_samples + val_samples))
    return train, validation


def generate_prediction_series(
    cfg: PipelineConfig,
    seeds: tuple[int, ...] | None = None,
    *,
    role: str = "train",
    n_frames: int | None = None,
) -> list[PredictionSeries]:
    """Generate modal coefficient series from true synthetic phase maps."""
    if seeds is None:
        seeds = (
            cfg.synthetic.seeds.tuning_seeds
            if role == "train"
            else cfg.synthetic.seeds.test_seeds
        )
    _check_seed_role(cfg, tuple(seeds), role)
    frame_count = cfg.synthetic.n_frames if n_frames is None else int(n_frames)
    if frame_count < 4:
        raise ValueError("n_frames must be >= 4")
    basis, _ = _modal_basis(cfg)
    series_list = []
    for seed in seeds:
        series = generate_synthetic_series(
            cfg.sensor, cfg.synthetic, seed=int(seed), n_frames=frame_count
        )
        coefficients = _phase_to_coefficients(series.phase_nodes, basis)
        series_list.append(
            PredictionSeries(
                coefficients=coefficients,
                phase_nodes=series.phase_nodes,
                seed=int(seed),
                frame_interval_s=cfg.sensor.frame_interval_s,
            )
        )
    return series_list


def build_prediction_training_windows(
    series_list: list[PredictionSeries],
    context: int,
    horizon: int,
    *,
    validation_fraction: float = 0.2,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Build non-overlapping train/validation windows from tuning series.

    The last ``validation_fraction`` of each series is reserved for validation;
    no validation target is used to fit the model.
    """
    if not series_list:
        raise ValueError("at least one prediction series is required")
    if not 0.0 < validation_fraction < 0.5:
        raise ValueError("validation_fraction must be in (0, 0.5)")
    train_inputs: list[FloatArray] = []
    train_targets: list[FloatArray] = []
    val_inputs: list[FloatArray] = []
    val_targets: list[FloatArray] = []
    from shwfs.ml.predictor import build_sequences

    for series in series_list:
        split = max(context + horizon, int(series.n_frames * (1.0 - validation_fraction)))
        if split >= series.n_frames:
            raise ValueError("series is too short for the requested context/horizon")
        train = build_sequences(series.coefficients, context, horizon, start=0)
        train_keep = train.start_indices + horizon <= split
        if np.any(train_keep):
            train_inputs.append(train.inputs[train_keep])
            train_targets.append(train.targets[train_keep])
        validation = build_sequences(series.coefficients, context, horizon, start=0)
        val_keep = validation.start_indices >= split
        if np.any(val_keep):
            val_inputs.append(validation.inputs[val_keep])
            val_targets.append(validation.targets[val_keep])
    if not train_inputs or not val_inputs:
        raise ValueError("no train or validation windows could be built")
    return (
        np.concatenate(train_inputs, axis=0),
        np.concatenate(train_targets, axis=0),
        np.concatenate(val_inputs, axis=0),
        np.concatenate(val_targets, axis=0),
    )


def build_prediction_test_windows(
    series_list: list[PredictionSeries],
    context: int,
    horizon: int,
) -> tuple[FloatArray, FloatArray, list[IntArray]]:
    """Build all held-out windows from test series."""
    if not series_list:
        raise ValueError("at least one prediction series is required")
    from shwfs.ml.predictor import build_sequences

    inputs: list[FloatArray] = []
    targets: list[FloatArray] = []
    starts: list[IntArray] = []
    for series in series_list:
        dataset = build_sequences(series.coefficients, context, horizon, start=0)
        inputs.append(dataset.inputs)
        targets.append(dataset.targets)
        starts.append(dataset.start_indices)
    return (
        np.concatenate(inputs, axis=0),
        np.concatenate(targets, axis=0),
        starts,
    )
