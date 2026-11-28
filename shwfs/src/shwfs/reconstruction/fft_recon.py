"""FFT-based wavefront integration from a slope map.

For a phase map whose gradients are ``s_x = dW/dx`` and ``s_y = dW/dy``, the
Fourier-domain solution is

    W_hat(k) = (-i k_x s_x_hat - i k_y s_y_hat) / (k_x**2 + k_y**2)

with the zero-frequency (piston) mode set to zero.  This is a fast alternative
to the dense zonal inverse for the wavefront-map objective.  It assumes the
slope map is sampled on a regular, periodic grid; the Fried subaperture
averaging is an approximation to the point derivative and is documented as
such.  The returned map is in the same phase units as ``slopes * spacing``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

__all__ = ["reconstruct_fft"]


def reconstruct_fft(
    slopes: FloatArray,
    spacing_m: float,
    *,
    regularization: float = 0.0,
    remove_mean: bool = True,
) -> FloatArray:
    """Integrate a ``(2, N, N)`` slope map with a Fourier derivative inverse.

    Parameters
    ----------
    slopes:
        ``(2, N, N)`` array ordered as ``sx, sy``.  If the slopes are
        wavefront-angle radians, the result is a wavefront-angle phase map;
        multiply by ``1 / sensor.phase_to_angle`` for optical-phase radians.
    spacing_m:
        Grid spacing between slope samples in metres.
    regularization:
        Non-negative Tikhonov term added to ``k**2``.  Zero is the pure
        Fourier inverse; a small positive value damps the lowest non-zero
        modes.
    remove_mean:
        Subtract the piston (mean) mode from the result.
    """
    values = np.asarray(slopes, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] != 2:
        raise ValueError("slopes must have shape (2, N, N)")
    if values.shape[1] != values.shape[2] or values.shape[1] < 2:
        raise ValueError("slopes must form a square grid with N >= 2")
    if spacing_m <= 0:
        raise ValueError("spacing_m must be positive")
    if regularization < 0:
        raise ValueError("regularization must be non-negative")
    if not np.all(np.isfinite(values)):
        raise ValueError("slopes must be finite")

    n = values.shape[1]
    frequencies = np.fft.fftfreq(n, d=spacing_m)
    kx, ky = np.meshgrid(2.0 * np.pi * frequencies, 2.0 * np.pi * frequencies, indexing="xy")
    denominator = kx * kx + ky * ky + regularization
    denominator[0, 0] = 1.0
    sx_hat = np.fft.fft2(values[0])
    sy_hat = np.fft.fft2(values[1])
    phase_hat = (-1j * kx * sx_hat - 1j * ky * sy_hat) / denominator
    phase_hat[0, 0] = 0.0
    phase = np.fft.ifft2(phase_hat).real
    if remove_mean:
        phase -= phase.mean()
    return phase
