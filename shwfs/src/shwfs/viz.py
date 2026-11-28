"""Headless plotting helpers for demo and benchmark outputs.

All functions use Matplotlib's non-interactive ``Agg`` backend and close their
figures.  They never open a window, which keeps the CLI usable on a headless
Windows/macOS/Linux development machine.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

__all__ = [
    "plot_wavefront",
    "plot_wavefront_comparison",
    "plot_zernike_series",
    "plot_actuator_map",
    "plot_timing",
    "plot_prediction_vs_horizon",
]


def _save(figure: Figure, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=140, bbox_inches="tight")
    plt.close(figure)
    return destination


def _masked(array: FloatArray, mask: BoolArray | None) -> np.ma.MaskedArray:
    values = np.asarray(array, dtype=np.float64)
    if mask is None:
        return np.ma.masked_invalid(values)
    if mask.shape != values.shape:
        raise ValueError("mask must match the map shape")
    return np.ma.masked_array(values, mask=~mask | ~np.isfinite(values))


def plot_wavefront(
    wavefront: FloatArray,
    path: str | Path,
    *,
    title: str = "Reconstructed wavefront",
    mask: BoolArray | None = None,
    unit: str = "rad",
) -> Path:
    """Plot one wavefront map with a symmetric colour scale."""
    figure, axis = plt.subplots(figsize=(5.4, 4.6))
    values = _masked(wavefront, mask)
    limit = float(np.nanmax(np.abs(values))) if values.count() else 1.0
    limit = max(limit, 1.0e-12)
    image = axis.imshow(values, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.set_title(title)
    axis.set_xlabel("x node")
    axis.set_ylabel("y node")
    figure.colorbar(image, ax=axis, label=unit)
    return _save(figure, path)


def plot_wavefront_comparison(
    estimated: FloatArray,
    truth: FloatArray,
    path: str | Path,
    *,
    mask: BoolArray | None = None,
    unit: str = "rad",
) -> Path:
    """Plot estimated, true and residual wavefront maps side by side."""
    estimate = _masked(estimated, mask)
    reference = _masked(truth, mask)
    residual = _masked(np.asarray(estimated) - np.asarray(truth), mask)
    limit = max(
        float(np.nanmax(np.abs(estimate))) if estimate.count() else 0.0,
        float(np.nanmax(np.abs(reference))) if reference.count() else 0.0,
        1.0e-12,
    )
    residual_limit = max(
        float(np.nanmax(np.abs(residual))) if residual.count() else 0.0, 1.0e-12
    )
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for axis, data, title, scale in (
        (axes[0], estimate, "Estimated", limit),
        (axes[1], reference, "Truth", limit),
        (axes[2], residual, "Residual", residual_limit),
    ):
        image = axis.imshow(
            data, origin="lower", cmap="RdBu_r", vmin=-scale, vmax=scale
        )
        axis.set_title(title)
        figure.colorbar(image, ax=axis, label=unit)
    figure.tight_layout()
    return _save(figure, path)


def plot_zernike_series(
    zernike: FloatArray,
    frame_interval_s: float,
    path: str | Path,
    *,
    n_modes: int = 6,
) -> Path:
    """Plot the first ``n_modes`` Zernike coefficient time series."""
    values = np.asarray(zernike, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("zernike must have shape (n_frames, n_modes)")
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")
    count = min(n_modes, values.shape[1])
    time = np.arange(values.shape[0]) * frame_interval_s * 1.0e3
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    for index in range(count):
        axis.plot(time, values[:, index], label=f"Noll j={index + 2}")
    axis.set_xlabel("time (ms)")
    axis.set_ylabel("coefficient (rad)")
    axis.set_title("Zernike coefficient time series")
    if count:
        axis.legend(ncol=2, fontsize="small")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return _save(figure, path)


def plot_actuator_map(
    commands: FloatArray,
    actuator_grid: int,
    path: str | Path,
    *,
    title: str = "DM actuator map",
) -> Path:
    """Plot one actuator command map on its square grid."""
    values = np.asarray(commands, dtype=np.float64).ravel()
    if actuator_grid < 1 or values.size != actuator_grid * actuator_grid:
        raise ValueError("commands must contain actuator_grid**2 values")
    grid = values.reshape(actuator_grid, actuator_grid)
    limit = max(float(np.max(np.abs(grid))), 1.0e-12)
    figure, axis = plt.subplots(figsize=(5.0, 4.4))
    image = axis.imshow(grid, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    axis.set_title(title)
    axis.set_xlabel("actuator x")
    axis.set_ylabel("actuator y")
    figure.colorbar(image, ax=axis, label="command (rad)")
    return _save(figure, path)


def plot_timing(
    timing_ns: Mapping[str, Sequence[int] | NDArray[np.int_]],
    frame_interval_s: float,
    path: str | Path,
) -> Path:
    """Plot per-stage medians against the frame interval."""
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")
    stages = [stage for stage, values in timing_ns.items() if stage != "total" and len(values)]
    medians = [float(np.median(np.asarray(timing_ns[stage], dtype=float)) / 1.0e6) for stage in stages]
    figure, axis = plt.subplots(figsize=(8.0, 4.6))
    positions = np.arange(len(stages))
    axis.bar(positions, medians, color="tab:blue", alpha=0.8)
    axis.axhline(
        frame_interval_s * 1.0e3,
        color="tab:red",
        linestyle="--",
        label="frame interval",
    )
    axis.set_xticks(positions, stages, rotation=30, ha="right")
    axis.set_ylabel("median time (ms)")
    axis.set_title("Per-stage pipeline timing")
    axis.legend()
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    return _save(figure, path)


def plot_prediction_vs_horizon(
    horizons: Sequence[int] | NDArray[np.int_],
    errors: Mapping[str, Sequence[float] | NDArray[np.float64]],
    path: str | Path,
    *,
    unit: str = "rad",
) -> Path:
    """Plot one or more prediction-error curves against horizon in frames."""
    horizon_values = np.asarray(horizons, dtype=np.int64)
    if horizon_values.ndim != 1 or horizon_values.size == 0:
        raise ValueError("horizons must be a non-empty one-dimensional sequence")
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    for name, values in errors.items():
        array = np.asarray(values, dtype=np.float64)
        if array.shape != horizon_values.shape:
            raise ValueError(f"error curve {name!r} must match the horizon shape")
        axis.plot(horizon_values, array, marker="o", label=name)
    axis.set_xlabel("prediction horizon (frames)")
    axis.set_ylabel(f"RMS prediction error ({unit})")
    axis.set_title("Prediction error versus horizon")
    axis.grid(alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return _save(figure, path)
