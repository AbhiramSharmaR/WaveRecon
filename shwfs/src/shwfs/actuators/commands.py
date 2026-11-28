"""Safe DM command generation and file-only output.

Two equivalent command paths are supported:

* two-step: reconstruct a phase map ``W``, then ``A = C W``;
* one-step: precompute ``C R`` and use ``A = (C R) s`` directly from slopes.

Both enforce the configured stroke limits.  ``write_commands`` refuses
out-of-stroke arrays and refuses hardware-intent files unless
``dm.calibration_validated`` is true.  Even then it only writes ``.npy`` or
``.csv`` files plus a JSON sidecar; there is no hardware interface in this
package.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from shwfs.config import DMConfig

FloatArray = NDArray[np.float64]

logger = logging.getLogger(__name__)


class CommandSafetyError(RuntimeError):
    """Raised when a hardware-intent command is not calibration-validated."""


class StrokeLimitError(ValueError):
    """Raised when commands fall outside the configured DM stroke."""


class CommandWriteError(ValueError):
    """Raised when a command file cannot be written as requested."""


@dataclass(frozen=True)
class CommandResult:
    """Applied commands and the limits diagnostics for one frame."""

    commands: FloatArray
    raw_commands: FloatArray
    n_clipped: int
    raw_within_limits: bool

    @property
    def max_abs_rad(self) -> float:
        """Maximum absolute applied command in wavefront radians."""
        return float(np.max(np.abs(self.commands))) if self.commands.size else 0.0


def apply_stroke_limits(
    commands: FloatArray, dm: DMConfig, *, mode: str = "clip"
) -> CommandResult:
    """Apply the configured stroke limits.

    ``mode='clip'`` saturates out-of-range commands and reports how many were
    clipped.  ``mode='refuse'`` raises :class:`StrokeLimitError` instead.
    """
    if mode not in ("clip", "refuse"):
        raise ValueError("mode must be 'clip' or 'refuse'")
    raw = np.asarray(commands, dtype=np.float64).ravel()
    if not np.all(np.isfinite(raw)):
        raise ValueError("commands must be finite")
    below = raw < dm.stroke_min_rad
    above = raw > dm.stroke_max_rad
    n_clipped = int(np.count_nonzero(below | above))
    if mode == "refuse" and n_clipped:
        raise StrokeLimitError(
            f"{n_clipped} command(s) outside [{dm.stroke_min_rad}, {dm.stroke_max_rad}] rad"
        )
    applied = np.clip(raw, dm.stroke_min_rad, dm.stroke_max_rad)
    if n_clipped:
        logger.warning(
            "Clipped %d DM command(s) to the configured stroke [%g, %g] rad",
            n_clipped,
            dm.stroke_min_rad,
            dm.stroke_max_rad,
        )
    return CommandResult(
        commands=applied,
        raw_commands=raw,
        n_clipped=n_clipped,
        raw_within_limits=n_clipped == 0,
    )


def compute_commands(
    phase: FloatArray,
    command_matrix: FloatArray,
    dm: DMConfig,
    *,
    mode: str = "clip",
) -> CommandResult:
    """Compute ``A = C W`` and apply stroke limits."""
    if command_matrix.ndim != 2:
        raise ValueError("command_matrix must be two-dimensional")
    flat = np.asarray(phase, dtype=np.float64).ravel()
    if flat.shape[0] != command_matrix.shape[1]:
        raise ValueError(
            f"phase has {flat.shape[0]} values but command matrix expects "
            f"{command_matrix.shape[1]}"
        )
    return apply_stroke_limits(command_matrix @ flat, dm, mode=mode)


def compute_commands_from_slopes(
    slopes: FloatArray,
    one_step_matrix: FloatArray,
    dm: DMConfig,
    *,
    mode: str = "clip",
) -> CommandResult:
    """Compute ``A = (C R) s`` and apply stroke limits."""
    if one_step_matrix.ndim != 2:
        raise ValueError("one_step_matrix must be two-dimensional")
    flat = np.asarray(slopes, dtype=np.float64).ravel()
    if flat.shape[0] != one_step_matrix.shape[1]:
        raise ValueError(
            f"slope vector has {flat.shape[0]} values but one-step matrix expects "
            f"{one_step_matrix.shape[1]}"
        )
    return apply_stroke_limits(one_step_matrix @ flat, dm, mode=mode)


def build_one_step_matrix(
    command_matrix: FloatArray, reconstructor_matrix: FloatArray
) -> FloatArray:
    """Return ``C R`` for the one-step slope-to-command path."""
    if command_matrix.ndim != 2 or reconstructor_matrix.ndim != 2:
        raise ValueError("command and reconstructor matrices must be two-dimensional")
    if command_matrix.shape[1] != reconstructor_matrix.shape[0]:
        raise ValueError(
            "command matrix columns must match reconstructor matrix rows"
        )
    return command_matrix @ reconstructor_matrix


def write_commands(
    path: str | Path,
    commands: FloatArray,
    dm: DMConfig,
    *,
    hardware_intent: bool = False,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    """Write commands to ``.npy`` or ``.csv`` plus a JSON safety sidecar.

    This function never opens a hardware device.  A hardware-intent write is
    refused unless ``dm.calibration_validated`` is true, and even a validated
    write remains a file-only operation.
    """
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix not in (".npy", ".csv"):
        raise CommandWriteError("command files must use .npy or .csv")
    if hardware_intent and not dm.calibration_validated:
        raise CommandSafetyError(
            "refusing hardware-intent command output: dm.calibration_validated is false"
        )

    applied = apply_stroke_limits(commands, dm, mode="refuse")
    if hardware_intent:
        logger.warning(
            "Writing hardware-intent commands to %s; this package has no hardware interface",
            destination,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".npy":
        np.save(destination, applied.commands)
    else:
        np.savetxt(
            destination,
            applied.commands,
            delimiter=",",
            header="command_rad",
            comments="",
        )

    record: dict[str, object] = dict(metadata or {})
    record.update(
        {
            "file": destination.name,
            "n_commands": int(applied.commands.size),
            "stroke_min_rad": dm.stroke_min_rad,
            "stroke_max_rad": dm.stroke_max_rad,
            "max_abs_rad": applied.max_abs_rad,
            "hardware_intent": hardware_intent,
            "calibration_validated": dm.calibration_validated,
            "file_only": True,
        }
    )
    sidecar = destination.with_suffix(".json")
    with sidecar.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True, default=str)
    return destination
