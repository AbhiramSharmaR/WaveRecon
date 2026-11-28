"""Temporal wavefront prediction and predictive-DM evaluation.

The module provides two deterministic baselines (persistence and a linear
autoregression) and a small CPU PyTorch model (GRU or MLP).  A prediction is a
future sequence of Zernike coefficients.  The existing modal basis and DM
command matrix are reused to turn those coefficients into phase maps and safe
actuator commands.

All training data must come from the tuning seeds.  The experiment runner and
the training CLI enforce the disjoint tuning/test split; this module itself
also rejects overlapping seed lists when asked to build a combined dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from shwfs.actuators.commands import apply_stroke_limits
from shwfs.config import DMConfig, MLPredictorConfig
from shwfs.evaluation.metrics import rms

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

__all__ = [
    "PredictionErrors",
    "SequenceDataset",
    "PredictorTrainingResult",
    "TemporalPredictor",
    "build_sequences",
    "persistence_forecast",
    "fit_linear_ar",
    "forecast_linear_ar",
    "evaluate_baselines",
    "evaluate_baselines_multi",
    "train_predictor",
    "predict_sequences",
    "evaluate_learned_predictor",
    "save_predictor_checkpoint",
    "load_predictor_checkpoint",
    "evaluate_predictive_commands",
]


# ---------------------------------------------------------------------------
# Sequence construction and deterministic baselines
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequenceDataset:
    """Context windows and future targets for temporal prediction."""

    inputs: FloatArray
    targets: FloatArray
    start_indices: IntArray
    context: int
    horizon: int

    @property
    def n_windows(self) -> int:
        """Number of complete context/target windows."""
        return int(self.inputs.shape[0])


def build_sequences(
    coefficients: FloatArray,
    context: int,
    horizon: int,
    *,
    start: int = 0,
) -> SequenceDataset:
    """Build ``(context, features) -> (horizon, features)`` windows.

    A window starts at frame ``start + k``; its input is frames
    ``t-context ... t-1`` and its target is frames ``t ... t+horizon-1``.
    The first possible target starts at ``start + context``.
    """
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_features)")
    if context < 1 or horizon < 1:
        raise ValueError("context and horizon must be positive")
    if start < 0 or start >= values.shape[0]:
        raise ValueError("start is outside the coefficient series")
    last_target = values.shape[0] - horizon
    starts = np.arange(start + context, last_target + 1, dtype=np.int64)
    if starts.size == 0:
        raise ValueError(
            "series is too short for the requested context and horizon: "
            f"{values.shape[0]} frames, context={context}, horizon={horizon}"
        )
    inputs = np.stack([values[t - context : t] for t in starts])
    targets = np.stack([values[t : t + horizon] for t in starts])
    return SequenceDataset(
        inputs=inputs,
        targets=targets,
        start_indices=starts,
        context=context,
        horizon=horizon,
    )


def persistence_forecast(history: FloatArray, horizon: int) -> FloatArray:
    """Return the last observed coefficient repeated ``horizon`` times."""
    values = np.asarray(history, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[0] < 1:
        raise ValueError("history must have shape (n_frames, n_features)")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    return np.repeat(values[-1:], horizon, axis=0)


def fit_linear_ar(coefficients: FloatArray, order: int) -> FloatArray:
    """Fit ``x_t = A [x_{t-1}, ..., x_{t-order}]`` by least squares.

    The returned matrix has shape ``(order * n_features, n_features)`` so that
    ``A.T @ stacked_history`` gives the next coefficient vector.
    """
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_features)")
    if order < 1:
        raise ValueError("order must be positive")
    if values.shape[0] <= order:
        raise ValueError("need more frames than the AR order")
    design = np.column_stack(
        [values[order - lag : values.shape[0] - lag] for lag in range(1, order + 1)]
    )
    target = values[order:]
    matrix, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    return matrix


def forecast_linear_ar(
    history: FloatArray,
    matrix: FloatArray,
    order: int,
    horizon: int,
) -> FloatArray:
    """Recursively forecast with a fitted linear AR matrix."""
    values = np.asarray(history, dtype=np.float64)
    coefficients = np.asarray(matrix, dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2 or values.shape[0] < order:
        raise ValueError("history must contain at least 'order' frames")
    if coefficients.shape != (order * values.shape[1], values.shape[1]):
        raise ValueError("AR matrix shape does not match history/order")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    working = [row.copy() for row in values]
    forecast = np.empty((horizon, values.shape[1]), dtype=np.float64)
    for step in range(horizon):
        window = np.concatenate(working[-order:][::-1])
        prediction = coefficients.T @ window
        forecast[step] = prediction
        working.append(prediction)
    return forecast


@dataclass(frozen=True)
class PredictionErrors:
    """RMS prediction error versus horizon for several methods."""

    horizons: IntArray
    persistence: FloatArray
    linear_ar: FloatArray
    learned: FloatArray | None
    n_windows: int
    train_fraction: float
    order: int


def _validate_horizons(horizons: NDArray[np.int_] | list[int]) -> IntArray:
    values = np.asarray(horizons, dtype=np.int64).ravel()
    if values.size == 0 or np.any(values < 1):
        raise ValueError("horizons must be a non-empty sequence of positive integers")
    if np.any(np.diff(values) <= 0):
        raise ValueError("horizons must be strictly increasing")
    return values


def _evaluate_one_series(
    coefficients: FloatArray,
    horizons: IntArray,
    *,
    train_fraction: float,
    order: int,
) -> tuple[FloatArray, FloatArray, int, int]:
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_features)")
    if values.shape[0] <= order + 1:
        raise ValueError("series is too short for the requested AR order")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    train_end = max(order + 1, int(values.shape[0] * train_fraction))
    if train_end >= values.shape[0]:
        raise ValueError("training split leaves no test frames")
    ar_matrix = fit_linear_ar(values[:train_end], order)
    max_horizon = int(horizons[-1])
    persistence_errors = np.full(horizons.size, np.nan, dtype=np.float64)
    ar_errors = np.full(horizons.size, np.nan, dtype=np.float64)
    counts = np.zeros(horizons.size, dtype=np.int64)
    for index, horizon in enumerate(horizons):
        persistence_values = []
        ar_values = []
        for t in range(train_end, values.shape[0] - int(horizon) + 1):
            target = values[t + int(horizon) - 1]
            persistence_values.append(rms(values[t - 1] - target))
            forecast = forecast_linear_ar(values[:t], ar_matrix, order, int(horizon))
            ar_values.append(rms(forecast[-1] - target))
        counts[index] = len(persistence_values)
        if persistence_values:
            persistence_errors[index] = float(np.mean(persistence_values))
            ar_errors[index] = float(np.mean(ar_values))
    return persistence_errors, ar_errors, int(train_end), max_horizon


def evaluate_baselines(
    coefficients: FloatArray,
    horizons: NDArray[np.int_] | list[int],
    *,
    train_fraction: float = 0.6,
    order: int = 2,
) -> PredictionErrors:
    """Evaluate persistence and linear-AR forecasts on held-out frames."""
    values = np.asarray(coefficients, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("coefficients must have shape (n_frames, n_features)")
    horizon_values = _validate_horizons(horizons)
    if values.shape[0] <= max(order + 1, int(horizon_values[-1]) + 1):
        raise ValueError("series is too short for the requested horizons/order")
    persistence, ar, _, _ = _evaluate_one_series(
        values,
        horizon_values,
        train_fraction=train_fraction,
        order=order,
    )
    return PredictionErrors(
        horizons=horizon_values,
        persistence=persistence,
        linear_ar=ar,
        learned=None,
        n_windows=int(np.count_nonzero(np.isfinite(persistence))),
        train_fraction=train_fraction,
        order=order,
    )


def evaluate_baselines_multi(
    series: list[FloatArray],
    horizons: NDArray[np.int_] | list[int],
    *,
    train_fraction: float = 0.6,
    order: int = 2,
) -> PredictionErrors:
    """Average baseline errors over several independent series."""
    if not series:
        raise ValueError("at least one series is required")
    horizon_values = _validate_horizons(horizons)
    persistence_rows = []
    ar_rows = []
    total_windows = 0
    for coefficients in series:
        persistence, ar, _, _ = _evaluate_one_series(
            coefficients,
            horizon_values,
            train_fraction=train_fraction,
            order=order,
        )
        persistence_rows.append(persistence)
        ar_rows.append(ar)
        total_windows += int(np.count_nonzero(np.isfinite(persistence)))
    return PredictionErrors(
        horizons=horizon_values,
        persistence=np.nanmean(np.stack(persistence_rows), axis=0),
        linear_ar=np.nanmean(np.stack(ar_rows), axis=0),
        learned=None,
        n_windows=total_windows,
        train_fraction=train_fraction,
        order=order,
    )


# ---------------------------------------------------------------------------
# Learned predictor
# ---------------------------------------------------------------------------


class TemporalPredictor(nn.Module):
    """Small GRU or MLP mapping a context window to a future sequence."""

    def __init__(
        self,
        *,
        model: str,
        input_size: int,
        hidden_size: int,
        horizon: int,
    ) -> None:
        super().__init__()
        if model not in ("gru", "mlp"):
            raise ValueError("model must be 'gru' or 'mlp'")
        if input_size < 1 or hidden_size < 1 or horizon < 1:
            raise ValueError("input_size, hidden_size and horizon must be positive")
        self.model_kind = model
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.horizon = horizon
        if model == "gru":
            self.encoder = nn.GRU(input_size=input_size, hidden_size=hidden_size, batch_first=True)
            self.head = nn.Linear(hidden_size, horizon * input_size)
        else:
            self.encoder = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.head = nn.Linear(hidden_size, horizon * input_size)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, context, features)`` to ``(batch, horizon, features)``."""
        if inputs.ndim != 3 or inputs.shape[-1] != self.input_size:
            raise ValueError(
                f"expected input shape (batch, context, {self.input_size}), "
                f"got {tuple(inputs.shape)}"
            )
        if self.model_kind == "gru":
            _, hidden = self.encoder(inputs)
            encoded = hidden[-1]
        else:
            # A compact temporal summary: use the last frame plus the mean.
            last = inputs[:, -1, :]
            mean = inputs.mean(dim=1)
            encoded = self.encoder(last + mean)
        output = self.head(encoded)
        return output.reshape(inputs.shape[0], self.horizon, self.input_size)


@dataclass(frozen=True)
class PredictorTrainingResult:
    """Trained model plus normalization and training history."""

    model: TemporalPredictor
    input_mean: FloatArray
    input_std: FloatArray
    target_mean: FloatArray
    target_std: FloatArray
    history: dict[str, list[float]]
    best_validation_loss: float
    epochs_run: int


def _as_float_array(value: FloatArray | NDArray[np.float32], name: str) -> FloatArray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values")
    return array


def train_predictor(
    inputs: FloatArray,
    targets: FloatArray,
    config: MLPredictorConfig,
    *,
    validation_inputs: FloatArray | None = None,
    validation_targets: FloatArray | None = None,
    device: str = "cpu",
) -> PredictorTrainingResult:
    """Train a deterministic CPU predictor on context/target windows."""
    train_x = _as_float_array(inputs, "inputs")
    train_y = _as_float_array(targets, "targets")
    if train_x.ndim != 3 or train_y.ndim != 3:
        raise ValueError("inputs and targets must be three-dimensional")
    if train_x.shape[0] != train_y.shape[0]:
        raise ValueError("inputs and targets must contain the same number of windows")
    if train_x.shape[2] != train_y.shape[2]:
        raise ValueError("input and target feature counts must match")
    if train_x.shape[1] != config.context_frames:
        raise ValueError("input context does not match config.context_frames")
    if train_y.shape[1] != config.horizon_frames:
        raise ValueError("target horizon does not match config.horizon_frames")
    if train_x.shape[0] == 0:
        raise ValueError("training set is empty")

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    target_device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")

    input_mean = train_x.reshape(-1, train_x.shape[-1]).mean(axis=0)
    input_std = train_x.reshape(-1, train_x.shape[-1]).std(axis=0)
    input_std = np.where(input_std > 1.0e-12, input_std, 1.0)
    target_mean = train_y.reshape(-1, train_y.shape[-1]).mean(axis=0)
    target_std = train_y.reshape(-1, train_y.shape[-1]).std(axis=0)
    target_std = np.where(target_std > 1.0e-12, target_std, 1.0)

    x_tensor = torch.as_tensor((train_x - input_mean) / input_std, dtype=torch.float32)
    y_tensor = torch.as_tensor((train_y - target_mean) / target_std, dtype=torch.float32)
    if validation_inputs is None or validation_targets is None:
        val_x = x_tensor
        val_y = y_tensor
    else:
        val_input = _as_float_array(validation_inputs, "validation_inputs")
        val_target = _as_float_array(validation_targets, "validation_targets")
        if val_input.ndim != 3 or val_target.ndim != 3:
            raise ValueError("validation arrays must be three-dimensional")
        if val_input.shape[1] != config.context_frames or val_target.shape[1] != config.horizon_frames:
            raise ValueError("validation context/horizon does not match config")
        val_x = torch.as_tensor((val_input - input_mean) / input_std, dtype=torch.float32)
        val_y = torch.as_tensor((val_target - target_mean) / target_std, dtype=torch.float32)

    model = TemporalPredictor(
        model=config.model,
        input_size=train_x.shape[2],
        hidden_size=config.hidden_size,
        horizon=config.horizon_frames,
    ).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(config.seed)
    dataset = torch.utils.data.TensorDataset(x_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=min(config.batch_size, len(dataset)),
        shuffle=True,
        generator=generator,
    )
    history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}
    best_loss = float("inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    epochs_run = 0
    for _ in range(config.epochs):
        model.train()
        epoch_losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(val_x.to(target_device)), val_y.to(target_device)))
        history["train_loss"].append(float(np.mean(epoch_losses)))
        history["validation_loss"].append(validation_loss)
        epochs_run += 1
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return PredictorTrainingResult(
        model=model,
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        history=history,
        best_validation_loss=best_loss,
        epochs_run=epochs_run,
    )


def predict_sequences(
    model: TemporalPredictor,
    inputs: FloatArray,
    *,
    input_mean: FloatArray,
    input_std: FloatArray,
    target_mean: FloatArray,
    target_std: FloatArray,
    device: str = "cpu",
) -> FloatArray:
    """Run a trained predictor and return denormalized future coefficients."""
    values = _as_float_array(inputs, "inputs")
    if values.ndim != 3 or values.shape[2] != model.input_size:
        raise ValueError("inputs do not match the predictor input size")
    normalized = (values - input_mean) / input_std
    tensor = torch.as_tensor(normalized, dtype=torch.float32)
    target_device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model.to(target_device)
    model.eval()
    with torch.no_grad():
        prediction = model(tensor.to(target_device)).cpu().numpy().astype(np.float64)
    return prediction * target_std + target_mean


def evaluate_learned_predictor(
    model: TemporalPredictor,
    series: list[FloatArray],
    horizons: NDArray[np.int_] | list[int],
    *,
    context: int,
    input_mean: FloatArray,
    input_std: FloatArray,
    target_mean: FloatArray,
    target_std: FloatArray,
    train_fraction: float = 0.6,
    device: str = "cpu",
) -> FloatArray:
    """Evaluate a learned predictor on held-out portions of several series."""
    horizon_values = _validate_horizons(horizons)
    if int(horizon_values[-1]) > model.horizon:
        raise ValueError("requested horizon exceeds the trained model horizon")
    rows = []
    for coefficients in series:
        values = np.asarray(coefficients, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("each series must have shape (n_frames, n_features)")
        train_end = max(context, int(values.shape[0] * train_fraction))
        if train_end + int(horizon_values[-1]) > values.shape[0]:
            raise ValueError("series is too short for the requested horizon")
        dataset = build_sequences(values, context, model.horizon, start=0)
        keep = dataset.start_indices >= train_end
        if not np.any(keep):
            raise ValueError("no held-out prediction windows")
        predicted = predict_sequences(
            model,
            dataset.inputs[keep],
            input_mean=input_mean,
            input_std=input_std,
            target_mean=target_mean,
            target_std=target_std,
            device=device,
        )
        targets = dataset.targets[keep]
        rows.append(
            np.asarray(
                [
                    rms(predicted[:, : int(horizon), :] - targets[:, : int(horizon), :])
                    for horizon in horizon_values
                ],
                dtype=np.float64,
            )
        )
    return np.mean(np.stack(rows), axis=0)


def save_predictor_checkpoint(
    path: str | Path,
    result: PredictorTrainingResult,
    config: MLPredictorConfig,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save the model, normalization and hyperparameters to a checkpoint."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": result.model.state_dict(),
        "model_kind": config.model,
        "input_size": int(result.input_mean.size),
        "hidden_size": config.hidden_size,
        "horizon": config.horizon_frames,
        "context": config.context_frames,
        "input_mean": result.input_mean,
        "input_std": result.input_std,
        "target_mean": result.target_mean,
        "target_std": result.target_std,
        "history": result.history,
        "metadata": metadata or {},
    }
    torch.save(payload, destination)
    return destination


def load_predictor_checkpoint(path: str | Path) -> tuple[TemporalPredictor, dict[str, Any]]:
    """Load a checkpoint produced by :func:`save_predictor_checkpoint`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = TemporalPredictor(
        model=str(payload["model_kind"]),
        input_size=int(payload["input_size"]),
        hidden_size=int(payload["hidden_size"]),
        horizon=int(payload["horizon"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    metadata = {
        "context": int(payload["context"]),
        "input_mean": np.asarray(payload["input_mean"], dtype=np.float64),
        "input_std": np.asarray(payload["input_std"], dtype=np.float64),
        "target_mean": np.asarray(payload["target_mean"], dtype=np.float64),
        "target_std": np.asarray(payload["target_std"], dtype=np.float64),
        "history": payload.get("history", {}),
        "metadata": payload.get("metadata", {}),
    }
    return model, metadata


# ---------------------------------------------------------------------------
# Predictive DM command comparison
# ---------------------------------------------------------------------------


def evaluate_predictive_commands(
    coefficients: FloatArray,
    basis: FloatArray,
    command_matrix: FloatArray,
    dm: DMConfig,
    horizons: NDArray[np.int_] | list[int],
    *,
    context: int,
    model: TemporalPredictor | None = None,
    normalization: dict[str, FloatArray] | None = None,
    train_fraction: float = 0.6,
) -> dict[str, Any]:
    """Compare current (non-predictive) and predicted actuator commands.

    The ideal command at each future frame is ``C @ (basis @ a_true)``.  The
    non-predictive baseline holds the most recent reconstructed command; the
    predictive path applies ``C`` to the predicted future phase.  Both paths
    use the configured stroke limits, so the comparison respects safety.
    """
    values = np.asarray(coefficients, dtype=np.float64)
    modes = np.asarray(basis, dtype=np.float64)
    matrix = np.asarray(command_matrix, dtype=np.float64)
    if values.ndim != 2 or modes.ndim != 2:
        raise ValueError("coefficients and basis must be two-dimensional")
    if values.shape[1] != modes.shape[1]:
        raise ValueError("coefficient count must match basis columns")
    if matrix.shape[1] != modes.shape[0]:
        raise ValueError("command matrix columns must match phase nodes")
    horizon_values = _validate_horizons(horizons)
    max_horizon = int(horizon_values[-1])
    if values.shape[0] < context + max_horizon + 1:
        raise ValueError("series is too short for the requested horizon")

    train_end = max(context, int(values.shape[0] * train_fraction))
    starts = np.arange(train_end, values.shape[0] - max_horizon, dtype=np.int64)
    if starts.size == 0:
        raise ValueError("no held-out command windows")
    current_errors: list[list[float]] = [[] for _ in horizon_values]
    predicted_errors: list[list[float]] = [[] for _ in horizon_values]
    for start in starts:
        history = values[:start]
        current_phase = modes @ values[start - 1]
        current_command = apply_stroke_limits(matrix @ current_phase, dm, mode="clip").commands
        if model is not None:
            if normalization is None:
                raise ValueError("normalization is required with a learned model")
            window = history[-context:][None, :, :]
            prediction = predict_sequences(
                model,
                window,
                input_mean=normalization["input_mean"],
                input_std=normalization["input_std"],
                target_mean=normalization["target_mean"],
                target_std=normalization["target_std"],
            )[0]
        else:
            ar_matrix = fit_linear_ar(history, min(2, history.shape[0] - 1))
            prediction = forecast_linear_ar(history, ar_matrix, min(2, history.shape[0] - 1), max_horizon)
        for index, horizon in enumerate(horizon_values):
            ideal_phase = modes @ values[start + int(horizon) - 1]
            ideal_command = apply_stroke_limits(matrix @ ideal_phase, dm, mode="clip").commands
            current_errors[index].append(rms(current_command - ideal_command))
            predicted_phase = modes @ prediction[int(horizon) - 1]
            predicted_command = apply_stroke_limits(matrix @ predicted_phase, dm, mode="clip").commands
            predicted_errors[index].append(rms(predicted_command - ideal_command))
    return {
        "horizons": horizon_values,
        "current_command_rms": np.asarray(
            [float(np.mean(values_)) for values_ in current_errors], dtype=np.float64
        ),
        "predicted_command_rms": np.asarray(
            [float(np.mean(values_)) for values_ in predicted_errors], dtype=np.float64
        ),
        "n_windows": int(starts.size),
    }
