"""FFT-based Kolmogorov / von Karman phase screens with frozen flow.

The screen generator follows the standard FFT spectral method:

    Phi_phi(f) = 0.0229 * r0**(-5/3) * (f**2 + 1/L0**2)**(-11/6)

with ``f`` in cycles/m and ``Phi_phi`` in rad^2 m^2.  The Fourier coefficients
have variance ``Phi_phi(f) * df**2``; the inverse FFT therefore produces a
phase screen in radians.  Optional subharmonics add the low frequencies that a
finite periodic grid would otherwise miss.

The frozen-flow series shifts the same periodic screen by
``wind_speed * frame_interval`` per frame.  The implied temporal coherence
time follows the relations fixed by the requirements:

    fG = 0.427 * v / r0
    tau0 = 0.134 / fG = 0.314 * r0 / v

The generator does not claim that these relations describe a real site; they
are the validation model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

FloatArray = NDArray[np.float64]

#: Kolmogorov/von Karman phase PSD coefficient (rad^2 m^2).
PHASE_PSD_COEFF = 0.0229
#: Kolmogorov phase structure-function coefficient (rad^2 at r = r0).
PHASE_STRUCTURE_COEFF = 6.88


@dataclass(frozen=True)
class PhaseScreenSpec:
    """Geometry and turbulence parameters for one phase screen."""

    grid_size: int
    size_m: float
    r0_m: float
    l0_m: float
    subharmonics: bool = True

    def __post_init__(self) -> None:
        if self.grid_size < 32:
            raise ValueError("grid_size must be >= 32")
        if self.size_m <= 0:
            raise ValueError("size_m must be positive")
        if self.r0_m <= 0:
            raise ValueError("r0_m must be positive")
        if self.l0_m <= 0:
            raise ValueError("l0_m must be positive")

    @property
    def dx_m(self) -> float:
        """Grid spacing in metres."""
        return self.size_m / self.grid_size


def generate_phase_screen(rng: np.random.Generator, spec: PhaseScreenSpec) -> FloatArray:
    """Generate one periodic phase screen in radians, with zero mean.

    Parameters
    ----------
    rng:
        Seeded NumPy generator.  The caller owns reproducibility.
    spec:
        Grid size, physical size, r0, L0 and subharmonic flag.

    Returns
    -------
    ndarray
        ``(grid_size, grid_size)`` phase in radians.
    """
    n = spec.grid_size
    dx = spec.dx_m
    frequencies = np.fft.fftfreq(n, d=dx)
    fx, fy = np.meshgrid(frequencies, frequencies, indexing="xy")
    f_squared = fx**2 + fy**2
    f_squared[0, 0] = 1.0  # avoid division by zero; DC is removed below
    psd = (
        PHASE_PSD_COEFF
        * spec.r0_m ** (-5.0 / 3.0)
        * (f_squared + 1.0 / spec.l0_m**2) ** (-11.0 / 6.0)
    )
    psd[0, 0] = 0.0

    df = 1.0 / spec.size_m
    coefficients = (
        rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    ) * np.sqrt(psd) * df
    phase = np.real(np.fft.ifft2(coefficients)) * n**2

    if spec.subharmonics:
        phase = phase + _subharmonics(rng, spec)

    phase = phase - phase.mean()
    return phase


def _subharmonics(rng: np.random.Generator, spec: PhaseScreenSpec) -> FloatArray:
    """Add three levels of low-frequency plane waves below the grid fundamental."""
    n = spec.grid_size
    dx = spec.dx_m
    x = np.arange(n) * dx
    xx, yy = np.meshgrid(x, x, indexing="xy")
    result = np.zeros((n, n), dtype=np.float64)
    for level in range(1, 4):
        df = 1.0 / (3**level * spec.size_m)
        for qx in (-1, 0, 1):
            for qy in (-1, 0, 1):
                if qx == 0 and qy == 0:
                    continue
                fxx = qx * df
                fyy = qy * df
                psd = (
                    PHASE_PSD_COEFF
                    * spec.r0_m ** (-5.0 / 3.0)
                    * (fxx**2 + fyy**2 + 1.0 / spec.l0_m**2) ** (-11.0 / 6.0)
                )
                amplitude = np.sqrt(psd) * df
                argument = 2.0 * np.pi * (fxx * xx + fyy * yy)
                result += amplitude * (
                    rng.normal() * np.cos(argument) + rng.normal() * np.sin(argument)
                )
    return result


def shift_screen(screen: FloatArray, shift_x_px: float, shift_y_px: float) -> FloatArray:
    """Shift a periodic screen by a sub-pixel amount using a Fourier ramp.

    A positive shift moves the pattern in the positive x/y direction, i.e. the
    returned field is ``screen(x - shift_x, y - shift_y)``.
    """
    n = screen.shape[0]
    if screen.shape != (n, n):
        raise ValueError("screen must be square")
    frequencies = np.fft.fftfreq(n)
    fx, fy = np.meshgrid(frequencies, frequencies, indexing="xy")
    ramp = np.exp(-2j * np.pi * (fx * shift_x_px + fy * shift_y_px))
    return np.real(np.fft.ifft2(np.fft.fft2(screen) * ramp))


def frozen_flow_series(
    screen: FloatArray,
    dx_m: float,
    n_frames: int,
    frame_interval_s: float,
    wind_speed_m_s: float,
    wind_direction_deg: float = 0.0,
) -> FloatArray:
    """Return ``(n_frames, n, n)`` frozen-flow phase screens in radians.

    The screen is shifted by bilinear interpolation with nearest-edge padding.
    A periodic FFT shift is deliberately not used: the optional subharmonics
    are not periodic over the finite screen, so wrapping them would introduce
    an artificial edge discontinuity into the time series.  The caller must
    keep the sampled pupil inside the unshifted screen for the full series;
    the configured screen-scale factor is chosen to satisfy that condition.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")
    if wind_speed_m_s < 0:
        raise ValueError("wind_speed_m_s must be non-negative")
    direction = np.deg2rad(wind_direction_deg)
    vx = wind_speed_m_s * np.cos(direction)
    vy = wind_speed_m_s * np.sin(direction)
    rows, columns = np.indices(screen.shape, dtype=np.float64)
    series = np.empty((n_frames,) + screen.shape, dtype=np.float64)
    for index in range(n_frames):
        shift_x_px = vx * index * frame_interval_s / dx_m
        shift_y_px = vy * index * frame_interval_s / dx_m
        series[index] = map_coordinates(
            screen,
            [rows - shift_y_px, columns - shift_x_px],
            order=1,
            mode="nearest",
        )
    return series


def sample_phase_nodes(
    screen: FloatArray,
    spec: PhaseScreenSpec,
    pupil_diameter_m: float,
    n_nodes: int,
) -> FloatArray:
    """Sample a phase screen on an ``n_nodes x n_nodes`` Fried grid.

    The Fried grid spans ``[-D/2, +D/2]`` in both directions.  Bilinear
    interpolation with periodic wrapping is used because the screen is
    periodic.
    """
    if pupil_diameter_m <= 0:
        raise ValueError("pupil_diameter_m must be positive")
    if n_nodes < 2:
        raise ValueError("n_nodes must be >= 2")
    n = spec.grid_size
    dx = spec.dx_m
    coordinates = np.linspace(-pupil_diameter_m / 2.0, pupil_diameter_m / 2.0, n_nodes)
    pixel_x = coordinates / dx + n // 2
    pixel_y = coordinates / dx + n // 2
    grid_x, grid_y = np.meshgrid(pixel_x, pixel_y, indexing="xy")
    return map_coordinates(screen, [grid_y, grid_x], order=1, mode="wrap")


def structure_function(
    phase: FloatArray, dx_m: float, max_separation_px: int
) -> tuple[FloatArray, FloatArray]:
    """Return separations (m) and the phase structure function (rad^2).

    Differences are taken without wrapping.  The FFT screen is periodic, but a
    wrapped difference would include the artificial discontinuity at the array
    edge and flatten the structure function at large separations.
    """
    if max_separation_px < 1:
        raise ValueError("max_separation_px must be >= 1")
    n = phase.shape[0]
    max_separation_px = min(max_separation_px, n // 2)
    separations = np.arange(1, max_separation_px + 1) * dx_m
    values = np.empty(max_separation_px, dtype=np.float64)
    for step in range(1, max_separation_px + 1):
        difference_x = phase[:, step:] - phase[:, :-step]
        difference_y = phase[step:, :] - phase[:-step, :]
        values[step - 1] = 0.5 * (
            np.mean(difference_x**2) + np.mean(difference_y**2)
        )
    return separations, values


def structure_function_slope(
    separations: FloatArray, values: FloatArray, min_px: int = 2, max_px: int = 10
) -> float:
    """Fit the log-log slope of the structure function over a separation range."""
    if min_px < 1 or max_px <= min_px:
        raise ValueError("invalid separation range")
    count = min(max_px, separations.size)
    selected = slice(min_px - 1, count)
    return float(np.polyfit(np.log(separations[selected]), np.log(values[selected]), 1)[0])


def tau0_from_r0_wind(r0_m: float, wind_speed_m_s: float) -> float:
    """Return the implied tau0 in seconds using ``tau0 = 0.314 r0 / v``."""
    if r0_m <= 0:
        raise ValueError("r0_m must be positive")
    if wind_speed_m_s <= 0:
        return float("inf")
    greenwood = 0.427 * wind_speed_m_s / r0_m
    return 0.134 / greenwood
