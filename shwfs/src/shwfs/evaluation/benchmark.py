"""Latency benchmarking with an explicit pass/fail against the frame interval.

The only hard numeric acceptance criterion in the project is per-frame
processing time.  This module reports stage medians and 95th percentiles and
compares the total per-frame latency with ``sensor.frame_interval_s``.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "TimingSummary",
    "BenchmarkResult",
    "summarize_timings",
    "write_timing_csv",
    "format_timing_table",
]


@dataclass(frozen=True)
class TimingSummary:
    """Summary statistics for one pipeline stage."""

    stage: str
    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Stage summaries and the frame-interval pass/fail decision."""

    summaries: tuple[TimingSummary, ...]
    total_median_ms: float
    total_p95_ms: float
    frame_interval_ms: float
    passes: bool
    p95_passes: bool
    message: str


def _as_float_array(values: Sequence[int] | np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("timing values must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(array)) or np.any(array < 0):
        raise ValueError("timing values must be finite and non-negative")
    return array


def summarize_timings(
    timing_ns: Mapping[str, Sequence[int] | np.ndarray],
    frame_interval_s: float,
) -> BenchmarkResult:
    """Summarise stage timings in nanoseconds and compare with the frame interval."""
    if frame_interval_s <= 0:
        raise ValueError("frame_interval_s must be positive")
    if not timing_ns:
        raise ValueError("timing_ns is empty")

    arrays = {stage: _as_float_array(values) for stage, values in timing_ns.items()}
    counts = {array.size for array in arrays.values()}
    if len(counts) != 1:
        raise ValueError("all timing stages must have the same number of frames")
    count = counts.pop()

    summaries = []
    for stage, array in arrays.items():
        milliseconds = array / 1.0e6
        summaries.append(
            TimingSummary(
                stage=stage,
                count=int(count),
                mean_ms=float(np.mean(milliseconds)),
                median_ms=float(np.median(milliseconds)),
                p95_ms=float(np.percentile(milliseconds, 95)),
                max_ms=float(np.max(milliseconds)),
            )
        )

    if "total" in arrays:
        total_ms = arrays["total"] / 1.0e6
    else:
        total_ms = sum(arrays.values()) / 1.0e6
    interval_ms = frame_interval_s * 1.0e3
    total_median = float(np.median(total_ms))
    total_p95 = float(np.percentile(total_ms, 95))
    passes = bool(total_median < interval_ms)
    p95_passes = bool(total_p95 < interval_ms)
    if passes:
        message = (
            f"PASS: median total {total_median:.3f} ms < "
            f"{interval_ms:.3f} ms frame interval"
        )
    else:
        message = (
            f"FAIL: median total {total_median:.3f} ms >= "
            f"{interval_ms:.3f} ms frame interval"
        )
    return BenchmarkResult(
        summaries=tuple(summaries),
        total_median_ms=total_median,
        total_p95_ms=total_p95,
        frame_interval_ms=interval_ms,
        passes=passes,
        p95_passes=p95_passes,
        message=message,
    )


def write_timing_csv(path: str | Path, result: BenchmarkResult) -> Path:
    """Write the stage summaries and total pass/fail row to a CSV file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["stage", "count", "mean_ms", "median_ms", "p95_ms", "max_ms"]
        )
        for summary in result.summaries:
            writer.writerow(
                [
                    summary.stage,
                    summary.count,
                    f"{summary.mean_ms:.6f}",
                    f"{summary.median_ms:.6f}",
                    f"{summary.p95_ms:.6f}",
                    f"{summary.max_ms:.6f}",
                ]
            )
        writer.writerow(
            [
                "TOTAL",
                result.summaries[0].count if result.summaries else 0,
                "",
                f"{result.total_median_ms:.6f}",
                f"{result.total_p95_ms:.6f}",
                "",
            ]
        )
        writer.writerow(
            [
                "frame_interval_ms",
                f"{result.frame_interval_ms:.6f}",
                "passes",
                result.passes,
                "p95_passes",
                result.p95_passes,
            ]
        )
    return destination


def format_timing_table(result: BenchmarkResult) -> str:
    """Return a compact Markdown timing table."""
    lines = [
        "| stage | n | mean ms | median ms | p95 ms | max ms |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for summary in result.summaries:
        lines.append(
            f"| {summary.stage} | {summary.count} | {summary.mean_ms:.3f} | "
            f"{summary.median_ms:.3f} | {summary.p95_ms:.3f} | "
            f"{summary.max_ms:.3f} |"
        )
    lines.append(
        f"| **total** |  |  | **{result.total_median_ms:.3f}** | "
        f"**{result.total_p95_ms:.3f}** |  |"
    )
    lines.append("")
    lines.append(result.message)
    return "\n".join(lines)
