"""BMP frame-series reading, reference loading and image writing.

The reader is deliberately fail-soft: an unreadable, colour, or wrong-sized
frame is logged and skipped so one corrupt file cannot stop a long series.
Only the selected frames are stacked; the skipped paths are retained for the
run log.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

__all__ = [
    "FrameReadError",
    "FrameSeries",
    "read_bmp",
    "read_bmp_series",
    "read_reference",
    "write_bmp",
]

logger = logging.getLogger(__name__)


class FrameReadError(RuntimeError):
    """Raised when a series contains no readable frames."""


@dataclass(frozen=True)
class FrameSeries:
    """Readable frames, their paths, and skipped-file diagnostics."""

    frames: NDArray[np.generic]
    paths: tuple[Path, ...]
    skipped: tuple[tuple[Path, str], ...]

    @property
    def n_frames(self) -> int:
        """Number of readable frames."""
        return int(self.frames.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        """Frame shape as ``(height, width)``."""
        return (int(self.frames.shape[1]), int(self.frames.shape[2]))


def _as_gray(image: NDArray[np.generic]) -> NDArray[np.generic] | None:
    if image.ndim == 2:
        return image
    if image.ndim == 3 and image.shape[2] in (3, 4):
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return None


def read_bmp(path: str | Path, expected_shape: tuple[int, int] | None = None) -> NDArray[np.generic]:
    """Read one BMP frame, raising on an unreadable or wrong-sized file."""
    source = Path(path)
    image = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FrameReadError(f"cannot read {source}")
    gray = _as_gray(image)
    if gray is None:
        raise FrameReadError(f"{source}: expected a 2-D grayscale image")
    if expected_shape is not None and gray.shape != expected_shape:
        raise FrameReadError(
            f"{source}: expected shape {expected_shape}, got {gray.shape}"
        )
    return gray


def read_bmp_series(
    directory: str | Path,
    *,
    expected_shape: tuple[int, int] | None = None,
    pattern: str = "*.bmp",
) -> FrameSeries:
    """Read all matching BMP frames in sorted path order, skipping bad files."""
    source = Path(directory)
    if not source.is_dir():
        raise FrameReadError(f"frame directory does not exist: {source}")
    paths = sorted(source.glob(pattern))
    if not paths:
        raise FrameReadError(f"no files matching {pattern!r} in {source}")

    frames: list[NDArray[np.generic]] = []
    used: list[Path] = []
    skipped: list[tuple[Path, str]] = []
    reference_shape = expected_shape
    for path in paths:
        try:
            image = read_bmp(path)
        except FrameReadError as error:
            logger.warning("Skipping unreadable frame: %s", error)
            skipped.append((path, str(error)))
            continue
        if reference_shape is None:
            reference_shape = image.shape
        if image.shape != reference_shape:
            message = f"expected shape {reference_shape}, got {image.shape}"
            logger.warning("Skipping frame %s: %s", path, message)
            skipped.append((path, message))
            continue
        frames.append(image)
        used.append(path)

    if not frames:
        raise FrameReadError(f"no readable {pattern} frames in {source}")
    return FrameSeries(frames=np.stack(frames), paths=tuple(used), skipped=tuple(skipped))


def read_reference(path: str | Path, expected_shape: tuple[int, int]) -> NDArray[np.float64]:
    """Load a reference-centroid array from ``.npy`` or ``.csv``.

    The returned layout is ``(N, N, 2)`` in ``(x, y)`` pixels.
    """
    source = Path(path)
    if source.suffix.lower() == ".npy":
        array = np.load(source)
    elif source.suffix.lower() == ".csv":
        array = np.loadtxt(source, delimiter=",")
    else:
        raise ValueError("reference files must be .npy or .csv")
    array = np.asarray(array, dtype=np.float64)
    rows, cols = expected_shape
    if array.shape == (rows * cols, 2):
        array = array.reshape(rows, cols, 2)
    if array.shape != (rows, cols, 2):
        raise ValueError(
            f"reference must have shape {(rows, cols, 2)}, got {array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("reference contains non-finite values")
    return array


def write_bmp(path: str | Path, image: NDArray[np.generic], *, scale: float | None = None) -> Path:
    """Write an 8-bit BMP, optionally scaling an integer image to 0..255.

    OpenCV's BMP encoder is 8-bit.  ``scale`` is applied before clipping; when
    omitted, integer images are mapped by their maximum value.
    """
    destination = Path(path)
    array = np.asarray(image)
    if scale is None:
        if np.issubdtype(array.dtype, np.integer):
            maximum = float(np.iinfo(array.dtype).max)
            if array.size and array.max() < maximum:
                maximum = float(array.max())
            scale = 255.0 / maximum if maximum > 0 else 1.0
        else:
            scale = 1.0
    encoded = np.clip(np.rint(array.astype(np.float64) * scale), 0.0, 255.0).astype(
        np.uint8
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), encoded):
        raise FrameReadError(f"cannot write {destination}")
    return destination
