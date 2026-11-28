"""Run the full pipeline on synthetic or real frames.

The CLI writes only files.  It never opens a hardware device.  Actuator
commands are additionally written through the safety-checked file writer, which
refuses out-of-stroke arrays and hardware-intent output.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

from shwfs.actuators.commands import write_commands
from shwfs.config import environment_info, load_config
from shwfs.evaluation.benchmark import (
    format_timing_table,
    summarize_timings,
    write_timing_csv,
)
from shwfs.evaluation.metrics import (
    centroid_rms,
    rms,
    wavefront_rms,
    zernike_coefficient_rms,
)
from shwfs.io.frames import read_bmp_series
from shwfs.io.results import write_json
from shwfs.ml.predictor import (
    build_sequences,
    evaluate_baselines,
    load_predictor_checkpoint,
    predict_sequences,
)
from shwfs.pipeline import Pipeline
from shwfs.synthetic.sensor_sim import generate_synthetic_series
from shwfs.viz import (
    plot_actuator_map,
    plot_prediction_vs_horizon,
    plot_timing,
    plot_wavefront,
    plot_wavefront_comparison,
    plot_zernike_series,
)

LOGGER = logging.getLogger("shwfs.run_pipeline")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output-dir", default="outputs/demo")
    parser.add_argument("--frames", default=None, help="directory of .bmp frames")
    parser.add_argument("--seed", type=int, default=None, help="synthetic seed")
    parser.add_argument("--n-frames", type=int, default=None, help="synthetic frame count")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--command-mode", choices=("two_step", "one_step"), default="two_step")
    parser.add_argument("--stroke-mode", choices=("clip", "refuse"), default="clip")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--predictor-checkpoint",
        default=None,
        help="optional learned predictor checkpoint for the horizon plot",
    )
    return parser


def _true_coefficients(phase_nodes: np.ndarray, basis: np.ndarray) -> np.ndarray:
    flat = phase_nodes.reshape(phase_nodes.shape[0], -1)
    return np.linalg.lstsq(basis, flat.T, rcond=None)[0].T


def _prediction_plot(
    zernike: np.ndarray,
    cfg,
    path: Path,
    checkpoint: str | None,
) -> dict[str, object] | None:
    max_horizon = min(cfg.ml.predictor.horizon_frames, max(1, zernike.shape[0] - 8))
    if max_horizon < 1 or zernike.shape[0] < 12:
        return None
    horizons = np.arange(1, max_horizon + 1, dtype=np.int64)
    try:
        baseline = evaluate_baselines(zernike, horizons)
    except ValueError as error:
        LOGGER.warning("Skipping prediction baseline plot: %s", error)
        return None
    curves = {
        "persistence": baseline.persistence,
        "linear AR": baseline.linear_ar,
    }
    result: dict[str, object] = {
        "horizons": horizons,
        "persistence_rms": baseline.persistence,
        "linear_ar_rms": baseline.linear_ar,
        "n_windows": baseline.n_windows,
    }
    if checkpoint:
        try:
            model, metadata = load_predictor_checkpoint(checkpoint)
            context = int(metadata["context"])
            dataset = build_sequences(zernike, context, model.horizon, start=0)
            predicted = predict_sequences(
                model,
                dataset.inputs,
                input_mean=metadata["input_mean"],
                input_std=metadata["input_std"],
                target_mean=metadata["target_mean"],
                target_std=metadata["target_std"],
            )
            errors = []
            for horizon in horizons:
                errors.append(
                    rms(predicted[:, : int(horizon), :] - dataset.targets[:, : int(horizon), :])
                )
            curves["learned"] = np.asarray(errors)
            result["learned_rms"] = np.asarray(errors)
            result["predictor_checkpoint"] = checkpoint
        except (OSError, ValueError, KeyError) as error:
            LOGGER.warning("Could not use predictor checkpoint %s: %s", checkpoint, error)
    plot_prediction_vs_horizon(horizons, curves, path)
    return result


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config_dir)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    synthetic_truth = None
    skipped: list[tuple[str, str]] = []
    if args.frames:
        frame_series = read_bmp_series(
            args.frames, expected_shape=cfg.sensor.frame_shape
        )
        images = frame_series.frames
        source = "bmp"
        frame_indices = np.arange(images.shape[0], dtype=np.int64)
        skipped = [(str(path), reason) for path, reason in frame_series.skipped]
        seed = None
        LOGGER.info("Read %d frames from %s", images.shape[0], args.frames)
    else:
        seed = cfg.synthetic.seeds.demo_seed if args.seed is None else args.seed
        n_frames = cfg.synthetic.n_frames if args.n_frames is None else args.n_frames
        if n_frames < 2:
            raise SystemExit("--n-frames must be >= 2")
        synthetic_truth = generate_synthetic_series(
            cfg.sensor, cfg.synthetic, seed=seed, n_frames=n_frames
        )
        images = synthetic_truth.images
        source = "synthetic"
        frame_indices = np.arange(images.shape[0], dtype=np.int64)
        LOGGER.info("Generated %d synthetic frames (seed=%d)", images.shape[0], seed)

    pipeline = Pipeline(
        cfg, command_mode=args.command_mode, stroke_mode=args.stroke_mode
    )
    result = pipeline.process_series(images, frame_indices=frame_indices)
    timing = summarize_timings(result.timing_ns, cfg.sensor.frame_interval_s)

    np.save(output / "centroids.npy", result.centroids)
    np.save(output / "slopes.npy", result.slopes)
    np.save(output / "wavefronts.npy", result.wavefronts)
    np.save(output / "zernike.npy", result.zernike)
    np.save(output / "commands.npy", result.commands)
    np.save(output / "valid.npy", result.valid)
    np.save(output / "frame_indices.npy", result.frame_indices)
    np.save(output / "reference.npy", result.reference)
    write_commands(
        output / "commands_last.npy",
        result.commands[-1],
        cfg.dm,
        hardware_intent=False,
        metadata={
            "source": source,
            "config_hash": cfg.config_hash,
            "calibration_validated": cfg.dm.calibration_validated,
            "note": "file-only analysis command; no hardware interface exists",
        },
    )
    write_timing_csv(output / "timing.csv", timing)
    (output / "timing.md").write_text(format_timing_table(timing), encoding="utf-8")

    metrics_payload: dict[str, object] = {}
    if synthetic_truth is not None:
        true_coefficients = _true_coefficients(
            synthetic_truth.phase_nodes, pipeline.modal.basis
        )
        metrics_payload = {
            "centroid_rms_px": centroid_rms(
                result.centroids, synthetic_truth.true_centroids, result.valid
            ),
            "slope_rms_rad": rms(result.slopes - synthetic_truth.true_slopes),
            "wavefront_rms_rad": wavefront_rms(
                result.wavefronts,
                synthetic_truth.phase_nodes,
                np.broadcast_to(pipeline.geometry.node_mask, result.wavefronts.shape),
            ),
            "zernike_rms_rad": zernike_coefficient_rms(
                result.zernike, true_coefficients
            ),
            "truth_r0_m": synthetic_truth.r0_m,
            "truth_tau0_s": synthetic_truth.tau0_s,
            "r0_relative_error": (
                abs(result.r0.r0_m - synthetic_truth.r0_m) / synthetic_truth.r0_m
                if np.isfinite(result.r0.r0_m)
                else None
            ),
            "tau0_relative_error": (
                abs(result.tau0.tau0_s - synthetic_truth.tau0_s) / synthetic_truth.tau0_s
                if np.isfinite(result.tau0.tau0_s)
                else None
            ),
        }

    prediction_payload = None
    if not args.no_plots:
        plot_wavefront(
            result.wavefronts[-1],
            output / "wavefront.png",
            title=f"Reconstructed wavefront, frame {int(result.frame_indices[-1])}",
            mask=pipeline.geometry.node_mask,
        )
        plot_zernike_series(
            result.zernike,
            cfg.sensor.frame_interval_s,
            output / "zernike.png",
            n_modes=min(6, cfg.pipeline.zernike_modes),
        )
        plot_actuator_map(
            result.commands[-1],
            cfg.dm.actuator_grid,
            output / "actuators.png",
            title="Last-frame DM actuator map",
        )
        plot_timing(
            result.timing_ns,
            cfg.sensor.frame_interval_s,
            output / "timing.png",
        )
        if synthetic_truth is not None:
            plot_wavefront_comparison(
                result.wavefronts[-1],
                synthetic_truth.phase_nodes[-1],
                output / "wavefront_comparison.png",
                mask=pipeline.geometry.node_mask,
            )
        prediction_payload = _prediction_plot(
            result.zernike,
            cfg,
            output / "prediction_vs_horizon.png",
            args.predictor_checkpoint,
        )

    summary = {
        "source": source,
        "n_frames": result.n_frames,
        "frame_shape": list(cfg.sensor.frame_shape),
        "frame_interval_s": cfg.sensor.frame_interval_s,
        "config_hash": cfg.config_hash,
        "config_dir": cfg.config_dir,
        "assumed_fields": list(cfg.assumed_fields),
        "environment": environment_info(),
        "seed": seed,
        "skipped_frames": skipped,
        "valid_fraction_mean": float(np.mean(np.mean(result.valid, axis=(1, 2)))),
        "frame_valid_count": int(np.count_nonzero(result.frame_valid)),
        "frame_invalid_indices": [
            int(index) for index in result.frame_indices[~result.frame_valid]
        ],
        "r0": result.r0,
        "tau0": result.tau0,
        "timing": timing,
        "timing_table_markdown": format_timing_table(timing),
        "metrics": metrics_payload,
        "prediction": prediction_payload,
        "command_mode": args.command_mode,
        "stroke_mode": args.stroke_mode,
        "calibration_validated": cfg.dm.calibration_validated,
        "notes": [
            "Synthetic metrics are validation checks, not atmospheric measurements."
            if synthetic_truth is not None
            else "Real BMP input has no ground-truth metrics in this run.",
            "Actuator commands are file-only; no hardware interface exists.",
        ],
    }
    write_json(output / "summary.json", summary)

    LOGGER.info("Wrote outputs to %s", output)
    print(timing.message)
    print(f"r0 = {result.r0.r0_m:.6g} m (valid={result.r0.valid})")
    print(f"tau0 = {result.tau0.tau0_s:.6g} s (valid={result.tau0.valid})")
    print(f"summary: {output / 'summary.json'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
