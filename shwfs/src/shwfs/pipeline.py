"""Setup/per-frame Shack-Hartmann pipeline.

All large operators are built once in :class:`Pipeline`: the Fried ``Gamma``,
the zonal reconstructor ``R``, the modal ``Z+``, the DM influence ``H``, the
command matrix ``C``, and the one-step ``C R`` matrix.  The per-frame path then
performs centroiding, slope extraction, two matrix-vector products, waffle
handling and command generation, with timing around every stage.

No hardware is accessed.  Commands are returned as arrays; writing them is a
separate, file-only operation in :mod:`shwfs.actuators.commands`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from shwfs.actuators.commands import CommandResult, compute_commands, compute_commands_from_slopes
from shwfs.actuators.influence import (
    InfluenceModel,
    build_command_matrix,
    build_influence_model,
)
from shwfs.centroiding.base import CentroidResult
from shwfs.centroiding.cog import cog_centroids
from shwfs.centroiding.slopes import SlopeResult, compute_slopes
from shwfs.centroiding.weighted import (
    iterative_weighted_cog_centroids,
    weighted_cog_centroids,
)
from shwfs.config import PipelineConfig, SensorConfig
from shwfs.io.frames import read_reference
from shwfs.reconstruction.fried_geometry import (
    FriedGeometry,
    build_fried_geometry,
    flatten_slopes,
)
from shwfs.reconstruction.modal import ModalReconstructor, build_modal_reconstructor
from shwfs.reconstruction.waffle import (
    project_out_waffle,
    waffle_basis,
    waffle_constraint,
)
from shwfs.reconstruction.zonal import ZonalReconstructor, build_zonal_reconstructor
from shwfs.turbulence.r0_estimation import R0Result, r0_from_coefficients
from shwfs.turbulence.tau0_estimation import Tau0Result, estimate_tau0

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]

logger = logging.getLogger(__name__)

__all__ = [
    "FrameResult",
    "SeriesResult",
    "Pipeline",
    "geometric_reference_centroids",
]


def geometric_reference_centroids(sensor: SensorConfig) -> FloatArray:
    """Return nominal spot centres ``(N, N, 2)`` in ``(x, y)`` pixels.

    The lenslet array is centred in the detector frame and the nominal spacing
    is ``lenslet_pitch_m / pixel_size_m`` pixels.
    """
    separation = sensor.spot_separation_px
    span = (sensor.lenslet_count - 1) * separation
    margin_x = (sensor.frame_width_px - span) / 2.0
    margin_y = (sensor.frame_height_px - span) / 2.0
    x = margin_x + np.arange(sensor.lenslet_count) * separation
    y = margin_y + np.arange(sensor.lenslet_count) * separation
    grid_x, grid_y = np.meshgrid(x, y, indexing="xy")
    return np.stack([grid_x, grid_y], axis=-1)


@dataclass(frozen=True)
class FrameResult:
    """Outputs and diagnostics for one processed frame."""

    frame_index: int
    centroids: FloatArray
    slopes: FloatArray
    wavefront: FloatArray
    zernike: FloatArray
    commands: FloatArray
    valid: BoolArray
    valid_fraction: float
    frame_valid: bool
    n_invalid: int
    n_replaced: int
    n_unreplaced: int
    n_clipped: int
    raw_commands_within_limits: bool
    timing_ns: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class SeriesResult:
    """Arrays and series-level turbulence estimates for a processed series."""

    centroids: FloatArray
    slopes: FloatArray
    wavefronts: FloatArray
    zernike: FloatArray
    commands: FloatArray
    valid: BoolArray
    frame_valid: BoolArray
    frame_indices: IntArray
    reference: FloatArray
    timing_ns: dict[str, IntArray]
    r0: R0Result
    tau0: Tau0Result
    config_hash: str

    @property
    def n_frames(self) -> int:
        """Number of processed frames."""
        return int(self.wavefronts.shape[0])


class Pipeline:
    """Precomputed Shack-Hartmann pipeline for one configuration."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        reference: FloatArray | None = None,
        background: FloatArray | None = None,
        dark: FloatArray | None = None,
        command_mode: str = "two_step",
        stroke_mode: str = "clip",
    ) -> None:
        if command_mode not in ("two_step", "one_step"):
            raise ValueError("command_mode must be 'two_step' or 'one_step'")
        if stroke_mode not in ("clip", "refuse"):
            raise ValueError("stroke_mode must be 'clip' or 'refuse'")
        self.config = config
        self.sensor = config.sensor
        self.geometry: FriedGeometry = build_fried_geometry(config.sensor)
        self.waffle_basis = waffle_basis(config.sensor)
        constraints = (
            waffle_constraint(config.sensor)
            if config.pipeline.waffle_handling == "constrain"
            else None
        )
        self.reconstructor: ZonalReconstructor = build_zonal_reconstructor(
            self.geometry.gamma,
            config.pipeline.zonal_regularization,
            constraints=constraints,
        )
        self.modal: ModalReconstructor = build_modal_reconstructor(
            self.geometry.gamma,
            self.geometry.node_x,
            self.geometry.node_y,
            config.sensor.pupil_diameter_m,
            n_modes=config.pipeline.zernike_modes,
        )
        self.influence: InfluenceModel = build_influence_model(config.sensor, config.dm)
        self.command_matrix = build_command_matrix(
            self.influence.matrix,
            config.dm.regularization,
            config.dm.svd_truncation,
        )
        # ``Gamma`` maps optical-phase radians to phase-gradient radians/m.
        # The wavefront-angle slopes seen by the detector are the phase
        # gradients scaled by lambda/(2*pi); the zonal/modal inverse therefore
        # returns a map in wavefront-angle radians.  Convert that map to optical
        # phase radians before commands, r0 and tau0, so all downstream units
        # match the documented phase convention.
        self.phase_scale = 1.0 / self.sensor.phase_to_angle
        self.one_step_matrix = (
            self.phase_scale * (self.command_matrix @ self.reconstructor.matrix)
        )
        self.command_mode = command_mode
        self.stroke_mode = stroke_mode
        self.background = (
            self._combine_background(background, dark)
            if config.pipeline.background_subtraction
            else None
        )
        self._calibration_pending = False
        self.reference = self._resolve_reference(reference)

        n_nodes = self.geometry.n_nodes
        self._wavefront_buffer = np.empty((n_nodes, n_nodes), dtype=np.float64)
        self._coeff_buffer = np.empty(config.pipeline.zernike_modes, dtype=np.float64)

    def _combine_background(
        self, background: FloatArray | None, dark: FloatArray | None
    ) -> FloatArray | None:
        shape = self.sensor.frame_shape
        total: FloatArray | None = None
        for candidate, name in ((background, "background"), (dark, "dark")):
            if candidate is None:
                continue
            array = np.asarray(candidate, dtype=np.float64)
            if array.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {array.shape}")
            total = array if total is None else total + array
        return total

    def _resolve_reference(self, reference: FloatArray | None) -> FloatArray:
        shape = (self.sensor.lenslet_count, self.sensor.lenslet_count, 2)
        if reference is not None:
            array = np.asarray(reference, dtype=np.float64)
            if array.shape != shape:
                raise ValueError(f"reference must have shape {shape}, got {array.shape}")
            if not np.all(np.isfinite(array)):
                raise ValueError("reference contains non-finite values")
            return array.copy()

        mode = self.config.pipeline.reference_mode
        if mode == "geometric":
            return geometric_reference_centroids(self.sensor)
        if mode == "file":
            path = self.config.pipeline.reference_file
            if path is None:
                raise ValueError("reference_mode=file requires pipeline.reference_file")
            source = Path(path)
            if not source.is_absolute():
                source = Path(self.config.config_dir) / source
            return read_reference(
                source, (self.sensor.lenslet_count, self.sensor.lenslet_count)
            )
        if mode == "calibration_block":
            self._calibration_pending = True
            return geometric_reference_centroids(self.sensor)
        raise ValueError(f"unknown reference_mode: {mode!r}")

    def _max_adu(self, image: NDArray[np.generic]) -> float:
        ceiling = float(2**self.sensor.bit_depth - 1)
        if np.issubdtype(image.dtype, np.integer):
            ceiling = min(ceiling, float(np.iinfo(image.dtype).max))
        return ceiling

    def _centroid(self, image: FloatArray, reference: FloatArray) -> CentroidResult:
        settings = self.config.pipeline
        kwargs = {
            "window_radius": settings.window_radius_px,
            "threshold_sigma": settings.threshold_sigma,
            "background": self.background,
            "max_adu": self._max_adu(image),
        }
        if settings.centroid_method == "cog":
            return cog_centroids(image, reference, gamma=settings.gamma, **kwargs)
        if settings.centroid_method == "weighted":
            return weighted_cog_centroids(image, reference, **kwargs)
        if settings.centroid_method == "iwcog":
            return iterative_weighted_cog_centroids(image, reference, **kwargs)
        raise ValueError(f"unknown centroid_method: {settings.centroid_method!r}")

    def calibrate_reference(self, images: FloatArray) -> FloatArray:
        """Estimate the reference centroids from a calibration block."""
        if not self._calibration_pending:
            return self.reference
        frames = np.asarray(images)
        if frames.ndim != 3:
            raise ValueError("calibration images must have shape (n_frames, height, width)")
        count = min(self.config.pipeline.calibration_block_frames, frames.shape[0])
        if count < 1:
            raise ValueError("calibration block is empty")
        geometric = geometric_reference_centroids(self.sensor)
        estimates = []
        valids = []
        for index in range(count):
            result = self._centroid(frames[index], geometric)
            estimates.append(result.centroids)
            valids.append(result.valid)
        stack = np.stack(estimates)
        valid_stack = np.stack(valids)
        # Median only over subapertures that were valid in each calibration
        # frame; fall back to the geometric reference where all were invalid.
        masked = np.where(valid_stack[..., None], stack, np.nan)
        calibrated = np.nanmedian(masked, axis=0)
        invalid = ~np.any(valid_stack, axis=0)
        calibrated[invalid] = geometric[invalid]
        self.reference = calibrated
        self._calibration_pending = False
        logger.info("Calibrated reference from %d frame(s)", count)
        return self.reference

    def process_frame(
        self, image: FloatArray, frame_index: int = 0
    ) -> FrameResult:
        """Process one detector frame and return all per-frame outputs."""
        t_start = time.perf_counter_ns()
        frame = np.asarray(image)
        if frame.ndim != 2 or frame.shape != self.sensor.frame_shape:
            raise ValueError(
                f"image must have shape {self.sensor.frame_shape}, got {frame.shape}"
            )
        t_preprocess = time.perf_counter_ns()

        centroid_result = self._centroid(frame, self.reference)
        t_centroid = time.perf_counter_ns()

        slope_result: SlopeResult = compute_slopes(
            centroid_result.centroids,
            self.reference,
            self.sensor,
            centroid_result.valid,
            neighbor_replacement=self.config.pipeline.neighbor_replacement,
        )
        t_slopes = time.perf_counter_ns()

        flat_slopes = flatten_slopes(slope_result.slopes)
        wavefront = np.dot(
            self.reconstructor.matrix,
            flat_slopes,
            out=self._wavefront_buffer.reshape(-1),
        ).reshape(self.geometry.phase_shape)
        wavefront *= self.phase_scale
        t_zonal = time.perf_counter_ns()

        coefficients = np.dot(
            self.modal.zplus, flat_slopes, out=self._coeff_buffer
        )
        coefficients *= self.phase_scale
        t_modal = time.perf_counter_ns()

        if self.config.pipeline.waffle_handling == "project_out":
            wavefront = project_out_waffle(wavefront, self.waffle_basis)
        t_waffle = time.perf_counter_ns()

        if self.command_mode == "two_step":
            command_result: CommandResult = compute_commands(
                wavefront, self.command_matrix, self.config.dm, mode=self.stroke_mode
            )
        else:
            command_result = compute_commands_from_slopes(
                flat_slopes, self.one_step_matrix, self.config.dm, mode=self.stroke_mode
            )
        t_commands = time.perf_counter_ns()

        valid_fraction = slope_result.valid_fraction
        frame_valid = valid_fraction >= self.config.pipeline.min_valid_fraction
        if not frame_valid:
            logger.warning(
                "Frame %d has only %.1f%% valid subapertures", frame_index, 100.0 * valid_fraction
            )
        timing = {
            "preprocess": int(t_preprocess - t_start),
            "centroid": int(t_centroid - t_preprocess),
            "slopes": int(t_slopes - t_centroid),
            "zonal": int(t_zonal - t_slopes),
            "modal": int(t_modal - t_zonal),
            "waffle": int(t_waffle - t_modal),
            "commands": int(t_commands - t_waffle),
            "total": int(t_commands - t_start),
        }
        return FrameResult(
            frame_index=frame_index,
            centroids=centroid_result.centroids.copy(),
            slopes=slope_result.slopes.copy(),
            wavefront=np.array(wavefront, copy=True),
            zernike=np.array(coefficients, copy=True),
            commands=command_result.commands.copy(),
            valid=centroid_result.valid.copy(),
            valid_fraction=valid_fraction,
            frame_valid=frame_valid,
            n_invalid=slope_result.n_invalid,
            n_replaced=slope_result.n_replaced,
            n_unreplaced=slope_result.n_unreplaced,
            n_clipped=command_result.n_clipped,
            raw_commands_within_limits=command_result.raw_within_limits,
            timing_ns=timing,
        )

    def process_series(
        self, images: FloatArray, *, frame_indices: NDArray[np.int_] | None = None
    ) -> SeriesResult:
        """Process a stack of frames and compute series-level estimates."""
        frames = np.asarray(images)
        if frames.ndim != 3 or frames.shape[1:] != self.sensor.frame_shape:
            raise ValueError(
                f"images must have shape (n_frames, {self.sensor.frame_shape[0]}, "
                f"{self.sensor.frame_shape[1]}), got {frames.shape}"
            )
        if frames.shape[0] == 0:
            raise ValueError("image series is empty")
        if self._calibration_pending:
            self.calibrate_reference(frames)
        n_frames = int(frames.shape[0])
        indices = (
            np.arange(n_frames, dtype=np.int64)
            if frame_indices is None
            else np.asarray(frame_indices, dtype=np.int64)
        )
        if indices.shape != (n_frames,):
            raise ValueError("frame_indices must have one entry per frame")

        n = self.sensor.lenslet_count
        n_nodes = self.geometry.n_nodes
        centroids = np.empty((n_frames, n, n, 2), dtype=np.float64)
        slopes = np.empty((n_frames, 2, n, n), dtype=np.float64)
        wavefronts = np.empty((n_frames, n_nodes, n_nodes), dtype=np.float64)
        zernike = np.empty((n_frames, self.config.pipeline.zernike_modes), dtype=np.float64)
        commands = np.empty((n_frames, self.influence.n_actuators), dtype=np.float64)
        valid = np.empty((n_frames, n, n), dtype=bool)
        frame_valid = np.empty(n_frames, dtype=bool)
        timing_lists: dict[str, list[int]] = {}

        for index in range(n_frames):
            result = self.process_frame(frames[index], int(indices[index]))
            centroids[index] = result.centroids
            slopes[index] = result.slopes
            wavefronts[index] = result.wavefront
            zernike[index] = result.zernike
            commands[index] = result.commands
            valid[index] = result.valid
            frame_valid[index] = result.frame_valid
            for stage, value in result.timing_ns.items():
                timing_lists.setdefault(stage, []).append(value)

        timing_ns = {
            stage: np.asarray(values, dtype=np.int64)
            for stage, values in timing_lists.items()
        }
        r0 = r0_from_coefficients(zernike, self.sensor.pupil_diameter_m)
        tau0 = estimate_tau0(
            wavefronts,
            self.sensor.frame_interval_s,
            mask=self.geometry.node_mask,
        )
        return SeriesResult(
            centroids=centroids,
            slopes=slopes,
            wavefronts=wavefronts,
            zernike=zernike,
            commands=commands,
            valid=valid,
            frame_valid=frame_valid,
            frame_indices=indices,
            reference=self.reference.copy(),
            timing_ns=timing_ns,
            r0=r0,
            tau0=tau0,
            config_hash=self.config.config_hash,
        )
