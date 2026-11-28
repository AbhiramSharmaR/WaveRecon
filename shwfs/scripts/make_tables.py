"""Render Markdown result tables from actual JSON/CSV outputs.

Missing inputs are reported explicitly; this script never fabricates a result
row.  Every table that contains a result also carries the configuration hash,
seed split and environment metadata from the producing run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from shwfs.io.results import read_json

__all__ = ["render_tables", "main"]


def _load(path: Path) -> Any | None:
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _metadata_lines(payload: dict[str, Any]) -> list[str]:
    environment = payload.get("environment") or {}
    packages = environment.get("packages") or {}
    return [
        f"- config hash: `{payload.get('config_hash', 'unknown')}`",
        f"- source: `{payload.get('source', 'unknown')}`",
        f"- seeds: tuning=`{payload.get('tuning_seeds', 'unknown')}`, "
        f"test=`{payload.get('test_seeds', 'unknown')}`, demo=`{payload.get('seed', 'unknown')}`",
        f"- Python: `{environment.get('python', 'unknown')}`",
        f"- platform: `{environment.get('platform', 'unknown')}`",
        f"- CPU: `{environment.get('processor', 'unknown')}` ({environment.get('cpu_count', '?')} cores)",
        f"- packages: `{packages}`",
    ]


def _pipeline_section(summary: dict[str, Any]) -> list[str]:
    lines = ["## Pipeline", ""]
    lines.extend(_metadata_lines(summary))
    lines.extend(["", "### Turbulence estimates", ""])
    r0 = summary.get("r0") or {}
    tau0 = summary.get("tau0") or {}
    lines.extend(
        [
            "| quantity | value | uncertainty | valid |",
            "|---|---:|---:|:---:|",
            f"| r0 (m) | {r0.get('r0_m')} | {r0.get('uncertainty_m')} | {r0.get('valid')} |",
            f"| tau0 (s) | {tau0.get('tau0_s')} | {tau0.get('uncertainty_s')} | {tau0.get('valid')} |",
            "",
        ]
    )
    timing_markdown = summary.get("timing_table_markdown")
    if timing_markdown:
        lines.extend(["### Timing", "", timing_markdown, ""])
    metrics = summary.get("metrics") or {}
    if metrics:
        lines.extend(
            [
                "### Synthetic validation metrics",
                "",
                "| metric | value |",
                "|---|---:|",
            ]
        )
        for key, value in metrics.items():
            lines.append(f"| {key} | {value} |")
        lines.append("")
    return lines


def _ablation_section(payload: dict[str, Any]) -> list[str]:
    lines = ["## Ablations", ""]
    metadata = payload.get("metadata") or {}
    environment = metadata.get("environment") or {}
    lines.extend(
        [
            f"- config hash: `{payload.get('config_hash', 'unknown')}`",
            f"- tuning seeds: `{payload.get('tuning_seeds', 'unknown')}`",
            f"- test seeds: `{payload.get('test_seeds', 'unknown')}`",
            f"- selected variant: `{payload.get('selected_variant', 'unknown')}`",
            f"- frames per seed: `{payload.get('n_frames', 'unknown')}`",
            f"- Python: `{environment.get('python', 'unknown')}`",
            "",
            "| split | variant | centroid RMS px | wavefront RMS rad | Zernike RMS rad | valid | median ms |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in payload.get("tuning_rows", []) + payload.get("test_rows", []):
        lines.append(
            f"| {row.get('split')} | {row.get('variant')} | "
            f"{row.get('centroid_rms_px')} | {row.get('wavefront_rms_rad')} | "
            f"{row.get('zernike_rms_rad')} | {row.get('valid_fraction')} | "
            f"{row.get('timing_median_ms')} |"
        )
    lines.append("")
    return lines


def _ml_section(payload: dict[str, Any]) -> list[str]:
    lines = ["## Machine-learning baselines", ""]
    lines.extend(_metadata_lines(payload))
    lines.append("")
    reconstructor = payload.get("reconstructor")
    if reconstructor:
        test = reconstructor.get("test") or {}
        classical = reconstructor.get("classical") or {}
        lines.extend(
            [
                "### Reconstruction on held-out seeds",
                "",
                "| method | Zernike RMS rad | wavefront RMS rad |",
                "|---|---:|---:|",
                f"| ML | {test.get('zernike_rms_rad')} | {test.get('wavefront_rms_rad')} |",
                f"| zonal classical | {classical.get('zernike_rms_rad')} | {classical.get('zonal_wavefront_rms_rad')} |",
                f"| modal classical | - | {classical.get('modal_wavefront_rms_rad')} |",
                "",
            ]
        )
    predictor = payload.get("predictor")
    if predictor:
        horizons = predictor.get("horizons") or []
        persistence = predictor.get("persistence_rms") or []
        linear = predictor.get("linear_ar_rms") or []
        learned = predictor.get("learned_rms") or []
        lines.extend(
            [
                "### Prediction versus horizon",
                "",
                "| horizon | persistence RMS | linear AR RMS | learned RMS |",
                "|---:|---:|---:|---:|",
            ]
        )
        for index, horizon in enumerate(horizons):
            lines.append(
                f"| {horizon} | {persistence[index]} | {linear[index]} | {learned[index]} |"
            )
        commands = predictor.get("predictive_commands") or {}
        if commands:
            lines.extend(
                [
                    "",
                    "### Predictive versus held-current commands",
                    "",
                    "| horizon | held-current command RMS | predicted command RMS |",
                    "|---:|---:|---:|",
                ]
            )
            for index, horizon in enumerate(commands.get("horizons", [])):
                lines.append(
                    f"| {horizon} | {commands['current_command_rms'][index]} | "
                    f"{commands['predicted_command_rms'][index]} |"
                )
        lines.append("")
    return lines


def render_tables(input_dir: str | Path) -> str:
    """Render all available result files under ``input_dir``."""
    root = Path(input_dir)
    sections: list[str] = ["# WaveRecon result tables", ""]
    found = False
    summary = _load(root / "demo" / "summary.json")
    if summary is None:
        summary = _load(root / "summary.json")
    if summary:
        found = True
        sections.extend(_pipeline_section(summary))
    else:
        sections.extend(["## Pipeline", "", "No pipeline summary found.", ""])

    ablations = _load(root / "ablations" / "ablations.json")
    if ablations:
        found = True
        sections.extend(_ablation_section(ablations))
    else:
        sections.extend(["## Ablations", "", "No ablation result found.", ""])

    ml = _load(root / "ml" / "ml_results.json")
    if ml:
        found = True
        sections.extend(_ml_section(ml))
    else:
        sections.extend(["## Machine-learning baselines", "", "No ML result found.", ""])

    if not found:
        sections.append("No recognized result files were found.")
    return "\n".join(sections).rstrip() + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="outputs")
    parser.add_argument("--output", default="outputs/tables.md")
    args = parser.parse_args(argv)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_tables(args.input_dir), encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
