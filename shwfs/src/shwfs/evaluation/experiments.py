"""Ablation experiments with strict tuning/test separation.

An ablation may select a configuration only on the tuning seeds.  The selected
configuration is then scored exactly once on the disjoint test seeds.  Lab
frames are rejected from any tuning path.  The runner writes actual measured
metrics; it never invents a row.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from shwfs.config import PipelineConfig, environment_info
from shwfs.evaluation.metrics import (
    centroid_rms,
    wavefront_rms,
    zernike_coefficient_rms,
)
from shwfs.io.results import write_json
from shwfs.pipeline import Pipeline
from shwfs.synthetic.sensor_sim import generate_synthetic_series

__all__ = [
    "ExperimentError",
    "AblationVariant",
    "AblationRow",
    "AblationResult",
    "validate_seed_split",
    "default_variants",
    "run_ablation",
    "write_ablation_outputs",
]


class ExperimentError(RuntimeError):
    """Raised when an experiment would leak tuning data into scoring."""


@dataclass(frozen=True)
class AblationVariant:
    """One named parameter override for the pipeline settings."""

    name: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class AblationRow:
    """Aggregated metrics for one variant on one seed split."""

    variant: str
    split: str
    n_seeds: int
    n_frames: int
    centroid_rms_px: float
    wavefront_rms_rad: float
    zernike_rms_rad: float
    valid_fraction: float
    r0_m: float
    tau0_s: float
    timing_median_ms: float
    parameters: dict[str, Any]


@dataclass(frozen=True)
class AblationResult:
    """Tuning rows, test rows and the selected variant."""

    tuning_rows: tuple[AblationRow, ...]
    test_rows: tuple[AblationRow, ...]
    selected_variant: str
    tuning_seeds: tuple[int, ...]
    test_seeds: tuple[int, ...]
    n_frames: int
    config_hash: str
    metadata: dict[str, Any]

    def to_markdown(self) -> str:
        """Render a compact Markdown report of actual rows."""
        lines = [
            "# Ablation results",
            "",
            f"Configuration hash: `{self.config_hash}`",
            f"Tuning seeds: `{list(self.tuning_seeds)}`",
            f"Test seeds: `{list(self.test_seeds)}`",
            f"Frames per seed: {self.n_frames}",
            f"Selected on tuning split: `{self.selected_variant}`",
            "",
            "## Tuning split (selection only)",
            "",
            "| variant | centroid RMS px | wavefront RMS rad | Zernike RMS rad | valid | median ms |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for row in self.tuning_rows:
            lines.append(
                f"| {row.variant} | {row.centroid_rms_px:.6g} | "
                f"{row.wavefront_rms_rad:.6g} | {row.zernike_rms_rad:.6g} | "
                f"{row.valid_fraction:.3f} | {row.timing_median_ms:.3f} |"
            )
        lines.extend(
            [
                "",
                "## Test split (score only)",
                "",
                "| variant | centroid RMS px | wavefront RMS rad | Zernike RMS rad | valid | median ms |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for row in self.test_rows:
            lines.append(
                f"| {row.variant} | {row.centroid_rms_px:.6g} | "
                f"{row.wavefront_rms_rad:.6g} | {row.zernike_rms_rad:.6g} | "
                f"{row.valid_fraction:.3f} | {row.timing_median_ms:.3f} |"
            )
        return "\n".join(lines) + "\n"


def validate_seed_split(
    cfg: PipelineConfig,
    tuning_seeds: tuple[int, ...] | None = None,
    test_seeds: tuple[int, ...] | None = None,
    *,
    lab_frames: bool = False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate a disjoint tuning/test split and reject lab tuning data."""
    if lab_frames:
        raise ExperimentError("lab frames are never allowed in a tuning set")
    tuning = tuple(cfg.synthetic.seeds.tuning_seeds if tuning_seeds is None else tuning_seeds)
    test = tuple(cfg.synthetic.seeds.test_seeds if test_seeds is None else test_seeds)
    if not tuning or not test:
        raise ExperimentError("both tuning and test seed lists must be non-empty")
    overlap = set(tuning) & set(test)
    if overlap:
        raise ExperimentError(f"tuning and test seeds overlap: {sorted(overlap)}")
    if len(set(tuning)) != len(tuning) or len(set(test)) != len(test):
        raise ExperimentError("seed lists must not contain duplicates")
    return tuning, test


def default_variants() -> tuple[AblationVariant, ...]:
    """Small, defensible ablation set for the centroid/window baseline."""
    return (
        AblationVariant("cog_r8", {"centroid_method": "cog", "window_radius_px": 8}),
        AblationVariant("weighted_r8", {"centroid_method": "weighted", "window_radius_px": 8}),
        AblationVariant("iwcog_r8", {"centroid_method": "iwcog", "window_radius_px": 8}),
        AblationVariant("cog_r6", {"centroid_method": "cog", "window_radius_px": 6}),
        AblationVariant("cog_r10", {"centroid_method": "cog", "window_radius_px": 10}),
    )


def _config_for_variant(cfg: PipelineConfig, variant: AblationVariant) -> PipelineConfig:
    allowed = {
        "centroid_method",
        "threshold_sigma",
        "window_radius_px",
        "gamma",
        "waffle_handling",
        "zernike_modes",
        "zonal_regularization",
        "neighbor_replacement",
    }
    unknown = set(variant.parameters) - allowed
    if unknown:
        raise ExperimentError(f"unsupported ablation parameters: {sorted(unknown)}")
    settings = replace(cfg.pipeline, **variant.parameters)
    return replace(cfg, pipeline=settings)


def _evaluate_variant(
    cfg: PipelineConfig,
    variant: AblationVariant,
    seeds: tuple[int, ...],
    n_frames: int,
    split: str,
) -> AblationRow:
    pipeline = Pipeline(_config_for_variant(cfg, variant))
    centroids: list[float] = []
    wavefronts: list[float] = []
    zernikes: list[float] = []
    valid_fractions: list[float] = []
    r0_values: list[float] = []
    tau0_values: list[float] = []
    timings: list[float] = []
    frame_count = 0
    for seed in seeds:
        series = generate_synthetic_series(
            cfg.sensor, cfg.synthetic, seed=int(seed), n_frames=n_frames
        )
        result = pipeline.process_series(series.images)
        flat_phase = series.phase_nodes.reshape(series.phase_nodes.shape[0], -1)
        true_coefficients = np.linalg.lstsq(
            pipeline.modal.basis, flat_phase.T, rcond=None
        )[0].T
        centroids.append(
            centroid_rms(result.centroids, series.true_centroids, result.valid)
        )
        mask = np.broadcast_to(pipeline.geometry.node_mask, result.wavefronts.shape)
        wavefronts.append(
            wavefront_rms(result.wavefronts, series.phase_nodes, mask)
        )
        zernikes.append(zernike_coefficient_rms(result.zernike, true_coefficients))
        valid_fractions.append(float(np.mean(result.valid)))
        r0_values.append(result.r0.r0_m)
        tau0_values.append(result.tau0.tau0_s)
        timings.append(float(np.median(result.timing_ns["total"]) / 1.0e6))
        frame_count += result.n_frames
    return AblationRow(
        variant=variant.name,
        split=split,
        n_seeds=len(seeds),
        n_frames=frame_count,
        centroid_rms_px=float(np.nanmean(centroids)),
        wavefront_rms_rad=float(np.nanmean(wavefronts)),
        zernike_rms_rad=float(np.nanmean(zernikes)),
        valid_fraction=float(np.nanmean(valid_fractions)),
        r0_m=float(np.nanmean(r0_values)),
        tau0_s=float(np.nanmean(tau0_values)),
        timing_median_ms=float(np.nanmean(timings)),
        parameters=dict(variant.parameters),
    )


def run_ablation(
    cfg: PipelineConfig,
    variants: tuple[AblationVariant, ...] | list[AblationVariant] | None = None,
    *,
    tuning_seeds: tuple[int, ...] | None = None,
    test_seeds: tuple[int, ...] | None = None,
    n_frames: int = 16,
    lab_frames: bool = False,
    output_dir: str | Path | None = None,
) -> AblationResult:
    """Run tuning-only selection followed by one test-only score."""
    if n_frames < 4:
        raise ValueError("n_frames must be >= 4")
    tuning, test = validate_seed_split(
        cfg, tuning_seeds, test_seeds, lab_frames=lab_frames
    )
    selected_variants = tuple(default_variants() if variants is None else variants)
    if not selected_variants:
        raise ExperimentError("at least one variant is required")
    names = [variant.name for variant in selected_variants]
    if len(set(names)) != len(names):
        raise ExperimentError("variant names must be unique")
    tuning_rows = tuple(
        _evaluate_variant(cfg, variant, tuning, n_frames, "tuning")
        for variant in selected_variants
    )
    # Selection is based only on tuning rows.
    best = min(tuning_rows, key=lambda row: row.wavefront_rms_rad)
    selected = next(variant for variant in selected_variants if variant.name == best.variant)
    test_rows = (_evaluate_variant(cfg, selected, test, n_frames, "test"),)
    result = AblationResult(
        tuning_rows=tuning_rows,
        test_rows=test_rows,
        selected_variant=selected.name,
        tuning_seeds=tuning,
        test_seeds=test,
        n_frames=n_frames,
        config_hash=cfg.config_hash,
        metadata={
            "environment": environment_info(),
            "config_dir": cfg.config_dir,
            "selection_metric": "mean wavefront RMS on tuning seeds",
            "scoring_metric": "mean wavefront RMS on test seeds",
            "lab_frames_used_for_tuning": False,
            "notes": [
                "Selection never reads test rows.",
                "The test row is a single held-out score, not a tuning loop.",
            ],
        },
    )
    if output_dir is not None:
        write_ablation_outputs(result, output_dir)
    return result


def write_ablation_outputs(result: AblationResult, output_dir: str | Path) -> None:
    """Write JSON, CSV and Markdown representations of actual ablation rows."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "ablations.json", result)
    with (destination / "ablations.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        fields = list(asdict(result.tuning_rows[0]).keys()) if result.tuning_rows else []
        writer.writerow(fields)
        for row in result.tuning_rows + result.test_rows:
            record = asdict(row)
            writer.writerow(
                [
                    record[field]
                    if not isinstance(record[field], dict)
                    else str(record[field])
                    for field in fields
                ]
            )
    (destination / "ablations.md").write_text(result.to_markdown(), encoding="utf-8")
