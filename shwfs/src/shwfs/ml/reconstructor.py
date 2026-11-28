"""Small PyTorch reconstructors mapping spot images or slopes to Zernikes.

The models are deliberately small CPU baselines, not tuned production models.
Training is deterministic given the configured seed.  The classical zonal and
modal reconstructors remain the reference implementations; this module exists
to compare against them on held-out synthetic seeds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from shwfs.config import MLReconstructorConfig
from shwfs.evaluation.metrics import rms, wavefront_rms

FloatArray = NDArray[np.float64]

__all__ = [
    "SpotCNN",
    "SlopeMLP",
    "ReconstructorTrainingResult",
    "build_reconstructor_model",
    "train_reconstructor",
    "predict_reconstructor",
    "reconstructor_phase",
    "evaluate_reconstructor",
    "save_reconstructor_checkpoint",
    "load_reconstructor_checkpoint",
]


class SpotCNN(nn.Module):
    """A compact convolutional model for normalised spot images."""

    def __init__(self, input_shape: tuple[int, int, int], n_modes: int, hidden_channels: int):
        super().__init__()
        if len(input_shape) != 3 or input_shape[0] != 1:
            raise ValueError("spot image shape must be (1, height, width)")
        self.input_shape = input_shape
        hidden = hidden_channels
        self.features = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(hidden, 2 * hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * hidden, 4 * hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(4 * hidden * 4 * 4, 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, n_modes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map ``(batch, 1, H, W)`` images to Zernike coefficients."""
        return self.head(self.features(inputs))


class SlopeMLP(nn.Module):
    """A compact MLP for flattened slope maps."""

    def __init__(self, input_size: int, n_modes: int, hidden_channels: int):
        super().__init__()
        hidden = max(32, 8 * hidden_channels)
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_modes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map a batch of slope maps to Zernike coefficients."""
        return self.network(inputs)


def build_reconstructor_model(
    input_kind: str,
    feature_shape: tuple[int, ...],
    n_modes: int,
    hidden_channels: int,
) -> nn.Module:
    """Build a model appropriate for ``spot_images`` or ``slopes`` input."""
    if n_modes < 1 or hidden_channels < 1:
        raise ValueError("n_modes and hidden_channels must be positive")
    if input_kind == "spot_images":
        return SpotCNN(tuple(feature_shape), n_modes, hidden_channels)
    if input_kind == "slopes":
        return SlopeMLP(int(np.prod(feature_shape)), n_modes, hidden_channels)
    raise ValueError("input_kind must be 'spot_images' or 'slopes'")


@dataclass(frozen=True)
class ReconstructorTrainingResult:
    """Trained model, normalization and history."""

    model: nn.Module
    input_mean: FloatArray
    input_std: FloatArray
    target_mean: FloatArray
    target_std: FloatArray
    history: dict[str, list[float]]
    best_validation_loss: float
    epochs_run: int
    input_kind: str
    feature_shape: tuple[int, ...]
    n_modes: int
    hidden_channels: int


def _validate_training_arrays(
    features: FloatArray,
    targets: FloatArray,
    feature_shape: tuple[int, ...],
) -> tuple[FloatArray, FloatArray]:
    values = np.asarray(features, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if values.ndim != 2 or target.ndim != 2:
        raise ValueError("features and targets must be two-dimensional")
    if values.shape[0] != target.shape[0]:
        raise ValueError("features and targets must have the same sample count")
    if values.shape[1] != int(np.prod(feature_shape)):
        raise ValueError("feature count does not match feature_shape")
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(target)):
        raise ValueError("features and targets must be finite")
    if values.shape[0] == 0:
        raise ValueError("training set is empty")
    return values, target


def train_reconstructor(
    features: FloatArray,
    targets: FloatArray,
    config: MLReconstructorConfig,
    *,
    input_kind: str,
    feature_shape: tuple[int, ...],
    validation_features: FloatArray | None = None,
    validation_targets: FloatArray | None = None,
    device: str = "cpu",
) -> ReconstructorTrainingResult:
    """Train a deterministic CPU reconstructor on held-out validation data."""
    train_x, train_y = _validate_training_arrays(features, targets, feature_shape)
    if train_y.shape[1] != config.zernike_modes:
        raise ValueError("target mode count does not match config.zernike_modes")
    if train_x.shape[0] < 1:
        raise ValueError("training set is empty")
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    target_device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")

    input_mean = train_x.mean(axis=0)
    input_std = train_x.std(axis=0)
    input_std = np.where(input_std > 1.0e-12, input_std, 1.0)
    target_mean = train_y.mean(axis=0)
    target_std = train_y.std(axis=0)
    target_std = np.where(target_std > 1.0e-12, target_std, 1.0)

    x_tensor = torch.as_tensor(
        (train_x - input_mean) / input_std, dtype=torch.float32
    ).reshape((-1,) + feature_shape)
    y_tensor = torch.as_tensor((train_y - target_mean) / target_std, dtype=torch.float32)
    if validation_features is None or validation_targets is None:
        val_x = x_tensor
        val_y = y_tensor
    else:
        val_values, val_target = _validate_training_arrays(
            validation_features, validation_targets, feature_shape
        )
        if val_target.shape[1] != config.zernike_modes:
            raise ValueError("validation target mode count does not match config")
        val_x = torch.as_tensor(
            (val_values - input_mean) / input_std, dtype=torch.float32
        ).reshape((-1,) + feature_shape)
        val_y = torch.as_tensor(
            (val_target - target_mean) / target_std, dtype=torch.float32
        )

    model = build_reconstructor_model(
        input_kind, feature_shape, config.zernike_modes, config.hidden_channels
    ).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(config.seed)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x_tensor, y_tensor),
        batch_size=min(config.batch_size, len(x_tensor)),
        shuffle=True,
        generator=generator,
    )
    history: dict[str, list[float]] = {"train_loss": [], "validation_loss": []}
    best_loss = float("inf")
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    epochs_run = 0
    for _ in range(config.epochs):
        model.train()
        batch_losses = []
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(target_device)
            batch_y = batch_y.to(target_device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation_loss = float(
                loss_fn(model(val_x.to(target_device)), val_y.to(target_device))
            )
        history["train_loss"].append(float(np.mean(batch_losses)))
        history["validation_loss"].append(validation_loss)
        epochs_run += 1
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return ReconstructorTrainingResult(
        model=model,
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        history=history,
        best_validation_loss=best_loss,
        epochs_run=epochs_run,
        input_kind=input_kind,
        feature_shape=tuple(feature_shape),
        n_modes=config.zernike_modes,
        hidden_channels=config.hidden_channels,
    )


def predict_reconstructor(
    model: nn.Module,
    features: FloatArray,
    *,
    input_mean: FloatArray,
    input_std: FloatArray,
    target_mean: FloatArray,
    target_std: FloatArray,
    feature_shape: tuple[int, ...],
    device: str = "cpu",
) -> FloatArray:
    """Run a trained reconstructor and return denormalized Zernike coefficients."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != int(np.prod(feature_shape)):
        raise ValueError("features do not match feature_shape")
    normalized = (values - input_mean) / input_std
    tensor = torch.as_tensor(normalized, dtype=torch.float32).reshape((-1,) + feature_shape)
    target_device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
    model.to(target_device)
    model.eval()
    with torch.no_grad():
        prediction = model(tensor.to(target_device)).cpu().numpy().astype(np.float64)
    return prediction * target_std + target_mean


def reconstructor_phase(
    coefficients: FloatArray,
    basis: FloatArray,
    *,
    mask: NDArray[np.bool_] | None = None,
) -> FloatArray:
    """Return phase maps ``(n_samples, nodes, nodes)`` from coefficients."""
    values = np.asarray(coefficients, dtype=np.float64)
    modal = np.asarray(basis, dtype=np.float64)
    if values.ndim != 2 or modal.ndim != 2:
        raise ValueError("coefficients and basis must be two-dimensional")
    if values.shape[1] != modal.shape[1]:
        raise ValueError("coefficient count must match basis columns")
    side = int(round(np.sqrt(modal.shape[0])))
    phase = (values @ modal.T).reshape((values.shape[0], side, side))
    if mask is not None:
        if mask.shape != (side, side):
            raise ValueError("mask must match the phase grid")
        phase = np.where(mask[None, :, :], phase, 0.0)
    return phase


def evaluate_reconstructor(
    model: nn.Module,
    dataset: Any,
    *,
    input_mean: FloatArray,
    input_std: FloatArray,
    target_mean: FloatArray,
    target_std: FloatArray,
    device: str = "cpu",
) -> dict[str, float]:
    """Evaluate coefficient and phase errors on a reconstruction dataset."""
    predicted = predict_reconstructor(
        model,
        dataset.features,
        input_mean=input_mean,
        input_std=input_std,
        target_mean=target_mean,
        target_std=target_std,
        feature_shape=dataset.feature_shape,
        device=device,
    )
    phase = reconstructor_phase(predicted, dataset.basis, mask=dataset.node_mask)
    return {
        "zernike_rms_rad": rms(predicted - dataset.targets),
        "wavefront_rms_rad": wavefront_rms(
            phase,
            dataset.true_phase,
            np.broadcast_to(dataset.node_mask, phase.shape),
        ),
        "n_samples": float(dataset.n_samples),
    }


def save_reconstructor_checkpoint(
    path: str | Path,
    result: ReconstructorTrainingResult,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save model weights, normalization and provenance."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": result.model.state_dict(),
        "input_kind": result.input_kind,
        "feature_shape": result.feature_shape,
        "n_modes": result.n_modes,
        "hidden_channels": result.hidden_channels,
        "input_mean": result.input_mean,
        "input_std": result.input_std,
        "target_mean": result.target_mean,
        "target_std": result.target_std,
        "history": result.history,
        "metadata": metadata or {},
    }
    torch.save(payload, destination)
    return destination


def load_reconstructor_checkpoint(
    path: str | Path,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint produced by :func:`save_reconstructor_checkpoint`."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    model = build_reconstructor_model(
        str(payload["input_kind"]),
        tuple(payload["feature_shape"]),
        int(payload["n_modes"]),
        int(payload["hidden_channels"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    metadata = {
        "input_kind": payload["input_kind"],
        "feature_shape": tuple(payload["feature_shape"]),
        "n_modes": int(payload["n_modes"]),
        "input_mean": np.asarray(payload["input_mean"], dtype=np.float64),
        "input_std": np.asarray(payload["input_std"], dtype=np.float64),
        "target_mean": np.asarray(payload["target_mean"], dtype=np.float64),
        "target_std": np.asarray(payload["target_std"], dtype=np.float64),
        "history": payload.get("history", {}),
        "metadata": payload.get("metadata", {}),
    }
    return model, metadata
