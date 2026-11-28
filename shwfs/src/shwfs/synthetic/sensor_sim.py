"""Lenslet-array and detector simulation.

The simulator maps Fried-grid phase nodes to subaperture slopes, converts the
slopes to sub-pixel spot displacements, renders Gaussian spots, applies
optional optical crosstalk, and adds dark current, photon noise and read noise
before quantising to the configured bit depth.

Everything is deterministic given a seeded ``numpy.random.Generator``.  The
sensor geometry comes from :class:`shwfs.config.SensorConfig`; no optical
number is hard-coded here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve

from shwfs.config import SensorConfig, SyntheticConfig
from shwfs.synthetic.phase_screen import (
    PhaseScreenSpec,
    frozen_flow_series,
    generate_phase_screen,
    sample_phase_nodes,
    tau0_from_r0_wind,
)

FloatArray = NDArray[np.float64]
UInt16Array = NDArray[np.uint16]


@dataclass(frozen=True)
class SensorFrame:
    """One simulated detector frame and its ground truth."""

    image: UInt16Array
    true_centroids: FloatArray
    true_slopes: FloatArray
    reference_centroids: FloatArray
    frame_index: int


@dataclass(frozen=True)
class SyntheticSeries:
    """A complete synthetic time series plus ground truth."""

    images: UInt16Array
    phase_nodes: FloatArray
    true_centroids: FloatArray
    true_slopes: FloatArray
    reference_centroids: FloatArray
    r0_m: float
    tau0_s: float
    frame_interval_s: float
    seed: int


def nominal_centroids(sensor: SensorConfig) -> FloatArray:
    """Return nominal spot centres ``(N, N, 2)`` in ``(x, y)`` pixels.

    The lenslet array is centred in the detector frame.  The nominal separation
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


def slopes_from_phase(phase_nodes: FloatArray, sensor: SensorConfig) -> FloatArray:
    """Return Fried slopes ``(2, N, N)`` in radians from phase nodes.

    The phase grid is ``(N+1, N+1)``; each slope is the average of the two
    opposite edge differences divided by the subaperture size.  With ``i`` the
    row (y) index and ``j`` the column (x) index::

        sx = 0.5 * (W[i, j+1] + W[i+1, j+1] - W[i, j] - W[i+1, j]) / d
        sy = 0.5 * (W[i+1, j] + W[i+1, j+1] - W[i, j] - W[i, j+1]) / d
    """
    expected = (sensor.pupil_grid_nodes, sensor.pupil_grid_nodes)
    if phase_nodes.shape != expected:
        raise ValueError(f"expected phase nodes {expected}, got {phase_nodes.shape}")
    d = sensor.subaperture_size_m
    sx = 0.5 * (
        phase_nodes[:-1, 1:]
        + phase_nodes[1:, 1:]
        - phase_nodes[:-1, :-1]
        - phase_nodes[1:, :-1]
    ) / d
    sy = 0.5 * (
        phase_nodes[1:, :-1]
        + phase_nodes[1:, 1:]
        - phase_nodes[:-1, :-1]
        - phase_nodes[:-1, 1:]
    ) / d
    return np.stack([sx, sy], axis=0)


class SensorSimulator:
    """Render synthetic SH-WFS frames from phase nodes."""

    def __init__(self, sensor: SensorConfig, synthetic: SyntheticConfig) -> None:
        self.sensor = sensor
        self.synthetic = synthetic
        self.reference_centroids = nominal_centroids(sensor)

    def spot_positions(self, slopes: FloatArray) -> FloatArray:
        """Convert phase-gradient slopes ``(2, N, N)`` to spot centres in pixels.

        ``slopes_from_phase`` returns ``d(phase)/dx`` in radians per metre.
        The detector responds to the wavefront-angle slope, which is the phase
        gradient multiplied by ``lambda / (2 pi)``.
        """
        angle_slopes = slopes * self.sensor.phase_to_angle
        displacement = np.moveaxis(angle_slopes, 0, -1) * self.sensor.px_per_rad
        return self.reference_centroids + displacement

    def render(
        self,
        positions: FloatArray,
        rng: np.random.Generator,
        crosstalk_fraction: float | None = None,
    ) -> UInt16Array:
        """Render one detector image from spot positions in pixels."""
        sensor = self.sensor
        noise = self.synthetic.noise
        if positions.shape != (sensor.lenslet_count, sensor.lenslet_count, 2):
            raise ValueError(
                "positions must have shape "
                f"{(sensor.lenslet_count, sensor.lenslet_count, 2)}, got {positions.shape}"
            )
        height, width = sensor.frame_shape
        image = np.zeros((height, width), dtype=np.float64)
        sigma = sensor.spot_sigma_px
        half = int(np.ceil(4.0 * sigma))
        flux = noise.photons_per_spot

        for row in range(sensor.lenslet_count):
            for column in range(sensor.lenslet_count):
                x_centre, y_centre = positions[row, column]
                x0 = max(0, int(np.floor(x_centre)) - half)
                x1 = min(width, int(np.ceil(x_centre)) + half + 1)
                y0 = max(0, int(np.floor(y_centre)) - half)
                y1 = min(height, int(np.ceil(y_centre)) + half + 1)
                if x0 >= x1 or y0 >= y1:
                    continue
                xs = np.arange(x0, x1, dtype=np.float64)
                ys = np.arange(y0, y1, dtype=np.float64)
                gaussian = np.exp(
                    -((xs[None, :] - x_centre) ** 2 + (ys[:, None] - y_centre) ** 2)
                    / (2.0 * sigma**2)
                )
                total = gaussian.sum()
                if total > 0:
                    image[y0:y1, x0:x1] += flux * gaussian / total

        crosstalk = (
            noise.crosstalk_fraction if crosstalk_fraction is None else crosstalk_fraction
        )
        if crosstalk > 0:
            kernel = np.full((3, 3), crosstalk / 8.0, dtype=np.float64)
            kernel[1, 1] = 1.0 - crosstalk
            image = convolve(image, kernel, mode="constant", cval=0.0)

        image += noise.dark_current_e_per_s * sensor.frame_interval_s
        image = rng.poisson(np.maximum(image, 0.0)).astype(np.float64)
        image += rng.normal(0.0, noise.read_noise_e, size=image.shape)
        image /= sensor.gain_e_per_adu
        maximum = float(2**sensor.bit_depth - 1)
        return np.clip(np.rint(image), 0.0, maximum).astype(np.uint16)

    def simulate(
        self, phase_nodes: FloatArray, rng: np.random.Generator, frame_index: int = 0
    ) -> SensorFrame:
        """Simulate one frame from Fried-grid phase nodes."""
        phase_slopes = slopes_from_phase(phase_nodes, self.sensor)
        positions = self.spot_positions(phase_slopes)
        image = self.render(positions, rng)
        return SensorFrame(
            image=image,
            true_centroids=positions,
            true_slopes=phase_slopes * self.sensor.phase_to_angle,
            reference_centroids=self.reference_centroids.copy(),
            frame_index=frame_index,
        )


def generate_synthetic_series(
    sensor: SensorConfig,
    synthetic: SyntheticConfig,
    seed: int,
    n_frames: int | None = None,
) -> SyntheticSeries:
    """Generate a deterministic synthetic SH-WFS time series.

    Parameters
    ----------
    sensor, synthetic:
        Validated configuration objects.
    seed:
        Seed for both the phase screen and the detector noise.
    n_frames:
        Optional override for ``synthetic.n_frames`` (used by fast tests).
    """
    rng = np.random.default_rng(seed)
    frame_count = synthetic.n_frames if n_frames is None else n_frames
    if frame_count < 1:
        raise ValueError("n_frames must be >= 1")

    spec = PhaseScreenSpec(
        grid_size=synthetic.phase_screen.grid_size,
        size_m=synthetic.phase_screen.screen_scale_factor * sensor.pupil_diameter_m,
        r0_m=synthetic.r0_m,
        l0_m=synthetic.l0_m,
        subharmonics=synthetic.phase_screen.subharmonics,
    )
    screen = generate_phase_screen(rng, spec)
    screens = frozen_flow_series(
        screen=screen,
        dx_m=spec.dx_m,
        n_frames=frame_count,
        frame_interval_s=sensor.frame_interval_s,
        wind_speed_m_s=synthetic.wind_speed_m_s,
        wind_direction_deg=synthetic.wind_direction_deg,
    )

    simulator = SensorSimulator(sensor, synthetic)
    phase_nodes = np.empty(
        (frame_count, sensor.pupil_grid_nodes, sensor.pupil_grid_nodes),
        dtype=np.float64,
    )
    images = np.empty((frame_count,) + sensor.frame_shape, dtype=np.uint16)
    true_centroids = np.empty(
        (frame_count, sensor.lenslet_count, sensor.lenslet_count, 2), dtype=np.float64
    )
    true_slopes = np.empty(
        (frame_count, 2, sensor.lenslet_count, sensor.lenslet_count), dtype=np.float64
    )

    for index in range(frame_count):
        nodes = sample_phase_nodes(
            screens[index],
            spec,
            pupil_diameter_m=sensor.pupil_diameter_m,
            n_nodes=sensor.pupil_grid_nodes,
        )
        frame = simulator.simulate(nodes, rng, frame_index=index)
        phase_nodes[index] = nodes
        images[index] = frame.image
        true_centroids[index] = frame.true_centroids
        true_slopes[index] = frame.true_slopes

    return SyntheticSeries(
        images=images,
        phase_nodes=phase_nodes,
        true_centroids=true_centroids,
        true_slopes=true_slopes,
        reference_centroids=simulator.reference_centroids.copy(),
        r0_m=synthetic.r0_m,
        tau0_s=tau0_from_r0_wind(synthetic.r0_m, synthetic.wind_speed_m_s),
        frame_interval_s=sensor.frame_interval_s,
        seed=seed,
    )
