"""Tests for fail-soft BMP reading and reference-file loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from shwfs.io.frames import (
    FrameReadError,
    read_bmp,
    read_bmp_series,
    read_reference,
    write_bmp,
)


def _write_frame(path: Path, shape: tuple[int, int] = (12, 14), value: int = 100) -> None:
    image = np.full(shape, value, dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_read_bmp_series_sorted_and_skips_corrupt(tmp_path: Path) -> None:
    _write_frame(tmp_path / "frame_002.bmp", value=20)
    _write_frame(tmp_path / "frame_000.bmp", value=0)
    _write_frame(tmp_path / "frame_001.bmp", value=10)
    (tmp_path / "frame_003.bmp").write_text("not a bmp", encoding="utf-8")

    series = read_bmp_series(tmp_path, expected_shape=(12, 14))
    assert series.n_frames == 3
    assert series.shape == (12, 14)
    assert [path.name for path in series.paths] == [
        "frame_000.bmp",
        "frame_001.bmp",
        "frame_002.bmp",
    ]
    assert len(series.skipped) == 1
    assert series.skipped[0][0].name == "frame_003.bmp"
    assert series.frames[0].max() == 0
    assert series.frames[1].max() == 10
    assert series.frames[2].max() == 20


def test_read_bmp_series_skips_wrong_shape(tmp_path: Path) -> None:
    _write_frame(tmp_path / "good.bmp", shape=(12, 14))
    _write_frame(tmp_path / "bad.bmp", shape=(4, 4))
    series = read_bmp_series(tmp_path, expected_shape=(12, 14))
    assert series.n_frames == 1
    assert series.skipped[0][0].name == "bad.bmp"


def test_read_bmp_series_no_readable_frames_raises(tmp_path: Path) -> None:
    (tmp_path / "bad.bmp").write_text("not a bmp", encoding="utf-8")
    with pytest.raises(FrameReadError):
        read_bmp_series(tmp_path)


def test_read_bmp_converts_colour_to_gray(tmp_path: Path) -> None:
    image = np.zeros((10, 11, 3), dtype=np.uint8)
    image[..., 1] = 200
    path = tmp_path / "colour.bmp"
    assert cv2.imwrite(str(path), image)
    gray = read_bmp(path, expected_shape=(10, 11))
    assert gray.shape == (10, 11)
    assert gray.dtype == np.uint8


def test_read_reference_npy_and_csv(tmp_path: Path, cfg) -> None:
    n = cfg.sensor.lenslet_count
    reference = np.arange(n * n * 2, dtype=np.float64).reshape(n, n, 2) + 1.0
    npy = tmp_path / "reference.npy"
    np.save(npy, reference)
    assert np.allclose(read_reference(npy, (n, n)), reference)

    csv = tmp_path / "reference.csv"
    np.savetxt(csv, reference.reshape(-1, 2), delimiter=",")
    assert np.allclose(read_reference(csv, (n, n)), reference)

    with pytest.raises(ValueError):
        read_reference(csv, (n + 1, n + 1))
    with pytest.raises(ValueError):
        read_reference(tmp_path / "reference.txt", (n, n))


def test_write_bmp_is_headless_safe(tmp_path: Path) -> None:
    image = (np.arange(12 * 14, dtype=np.uint16).reshape(12, 14) * 10).astype(np.uint16)
    path = write_bmp(tmp_path / "out" / "frame.bmp", image)
    assert path.exists()
    recovered = read_bmp(path)
    assert recovered.shape == (12, 14)
    assert recovered.dtype == np.uint8
    assert recovered.max() > 0
