"""Train and evaluate the ML reconstruction and temporal-prediction baselines.

Training uses only ``synthetic.seeds.tuning_seeds``.  All reported ML scores
are computed on the disjoint ``synthetic.seeds.test_seeds``.  The classical
zonal and modal reconstructors are evaluated on the same held-out frames for
comparison.  The CLI writes checkpoints and JSON/PNG results; it never touches
hardware.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from shwfs.config import PipelineConfig, environment_info, load_config
from shwfs.evaluation.metrics import wavefront_rms, zernike_coefficient_rms
from shwfs.io.results import write_json
from shwfs.ml.datasets import (
    build_prediction_training_windows,
    generate_prediction_series,
    generate_reconstruction_dataset,
    split_reconstruction_dataset,
)
from shwfs.ml.predictor import (
    evaluate_baselines_multi,
    evaluate_learned_predictor,
    evaluate_predictive_commands,
    save_predictor_checkpoint,
    train_predictor,
)
from shwfs.ml.reconstructor import (
    evaluate_reconstructor,
    predict_reconstructor,
    reconstructor_phase,
    save_reconstructor_checkpoint,
    train_reconstructor,
)
from shwfs.pipeline import Pipeline
from shwfs.synthetic.sensor_sim import generate_synthetic_series
from shwfs.viz import plot_prediction_vs_horizon, plot_wavefront_comparison

LOGGER = logging.getLogger("shwfs.train_ml")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output-dir", default="outputs/ml")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="use tiny sample/epoch counts for an end-to-end smoke run",
    )
    parser.add_argument("--n-frames", type=int, default=None)
    parser.add_argument("--skip-reconstructor", action="store_true")
    parser.add_argument("--skip-predictor", action="store_true")
    return parser


def _quick_config(cfg: PipelineConfig) -> PipelineConfig:
    reconstructor = replace(
        cfg.ml.reconstructor,
        input="slopes",
        epochs=1,
        batch_size=8,
        hidden_channels=4,
        train_samples=12,
        val_samples=6,
    )
    predictor = replace(
        cfg.ml.predictor,
        epochs=1,
        batch_size=8,
        hidden_size=8,
        train_sequences=16,
    )
    return replace(cfg, ml=replace(cfg.ml, reconstructor=reconstructor, predictor=predictor))


def _classical_metrics(
    cfg: PipelineConfig,
    test_seeds: tuple[int, ...],
    samples_per_seed: int,
) -> dict[str, object]:
    pipeline = Pipeline(cfg)
    wavefront_errors = []
    modal_errors = []
    zernike_errors = []
    n_frames = 0
    for seed in test_seeds:
        series = generate_synthetic_series(
            cfg.sensor, cfg.synthetic, seed=int(seed), n_frames=samples_per_seed
        )
        result = pipeline.process_series(series.images)
        mask = np.broadcast_to(pipeline.geometry.node_mask, result.wavefronts.shape)
        wavefront_errors.append(
            wavefront_rms(result.wavefronts, series.phase_nodes, mask)
        )
        modal_phase = np.stack(
            [pipeline.modal.phase(coefficients) for coefficients in result.zernike]
        )
        modal_errors.append(wavefront_rms(modal_phase, series.phase_nodes, mask))
        flat_phase = series.phase_nodes.reshape(series.phase_nodes.shape[0], -1)
        true_coefficients = np.linalg.lstsq(
            pipeline.modal.basis, flat_phase.T, rcond=None
        )[0].T
        zernike_errors.append(
            zernike_coefficient_rms(result.zernike, true_coefficients)
        )
        n_frames += int(series.images.shape[0])
    return {
        "zonal_wavefront_rms_rad": float(np.mean(wavefront_errors)),
        "modal_wavefront_rms_rad": float(np.mean(modal_errors)),
        "zernike_rms_rad": float(np.mean(zernike_errors)),
        "n_frames": n_frames,
        "seeds": list(test_seeds),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config_dir)
    if args.quick:
        cfg = _quick_config(cfg)
        if args.n_frames is None:
            args.n_frames = 16
        LOGGER.warning("Quick mode: tiny sample/epoch counts; results are smoke-test only")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    device = args.device or cfg.ml.device

    results: dict[str, object] = {
        "config_hash": cfg.config_hash,
        "config_dir": cfg.config_dir,
        "environment": environment_info(),
        "quick": bool(args.quick),
        "device": device,
        "tuning_seeds": list(cfg.synthetic.seeds.tuning_seeds),
        "test_seeds": list(cfg.synthetic.seeds.test_seeds),
        "ml_config": cfg.ml,
        "notes": [
            "Training uses tuning_seeds only; scoring uses disjoint test_seeds.",
            "Models are small CPU baselines, not tuned production models.",
        ],
    }

    if not args.skip_reconstructor:
        total = cfg.ml.reconstructor.train_samples + cfg.ml.reconstructor.val_samples
        dataset = generate_reconstruction_dataset(
            cfg,
            cfg.synthetic.seeds.tuning_seeds,
            role="train",
            samples=total,
        )
        train, validation = split_reconstruction_dataset(
            dataset,
            cfg.ml.reconstructor.train_samples,
            cfg.ml.reconstructor.val_samples,
        )
        training = train_reconstructor(
            train.features,
            train.targets,
            cfg.ml.reconstructor,
            input_kind=train.input_kind,
            feature_shape=train.feature_shape,
            validation_features=validation.features,
            validation_targets=validation.targets,
            device=device,
        )
        test = generate_reconstruction_dataset(
            cfg,
            cfg.synthetic.seeds.test_seeds,
            role="test",
            samples=max(cfg.ml.reconstructor.val_samples, 8),
        )
        test_metrics = evaluate_reconstructor(
            training.model,
            test,
            input_mean=training.input_mean,
            input_std=training.input_std,
            target_mean=training.target_mean,
            target_std=training.target_std,
            device=device,
        )
        checkpoint = save_reconstructor_checkpoint(
            output / "reconstructor.pt",
            training,
            metadata={
                "config_hash": cfg.config_hash,
                "training_seeds": list(cfg.synthetic.seeds.tuning_seeds),
                "test_seeds": list(cfg.synthetic.seeds.test_seeds),
                "quick": args.quick,
            },
        )
        test_samples_per_seed = int(
            np.ceil(max(cfg.ml.reconstructor.val_samples, 8) / len(cfg.synthetic.seeds.test_seeds))
        )
        classical = _classical_metrics(
            cfg, cfg.synthetic.seeds.test_seeds, test_samples_per_seed
        )
        results["reconstructor"] = {
            "checkpoint": str(checkpoint),
            "history": training.history,
            "best_validation_loss": training.best_validation_loss,
            "epochs_run": training.epochs_run,
            "test": test_metrics,
            "classical": classical,
            "comparison_note": (
                "ML and classical metrics use the same test seeds and true phase maps; "
                "sample counts may differ because the classical loop processes whole series."
            ),
        }
        # A visual sanity check of the first test sample.
        predicted = predict_reconstructor(
            training.model,
            test.features[:1],
            input_mean=training.input_mean,
            input_std=training.input_std,
            target_mean=training.target_mean,
            target_std=training.target_std,
            feature_shape=test.feature_shape,
            device=device,
        )
        phase = reconstructor_phase(predicted, test.basis, mask=test.node_mask)
        plot_wavefront_comparison(
            phase[0],
            test.true_phase[0],
            output / "reconstructor_comparison.png",
            mask=test.node_mask,
        )
        LOGGER.info("Reconstructor test metrics: %s", test_metrics)

    if not args.skip_predictor:
        n_frames = args.n_frames or cfg.synthetic.n_frames
        train_series = generate_prediction_series(
            cfg,
            cfg.synthetic.seeds.tuning_seeds,
            role="train",
            n_frames=n_frames,
        )
        test_series = generate_prediction_series(
            cfg,
            cfg.synthetic.seeds.test_seeds,
            role="test",
            n_frames=n_frames,
        )
        context = cfg.ml.predictor.context_frames
        horizon = cfg.ml.predictor.horizon_frames
        train_x, train_y, val_x, val_y = build_prediction_training_windows(
            train_series, context, horizon
        )
        predictor_training = train_predictor(
            train_x,
            train_y,
            cfg.ml.predictor,
            validation_inputs=val_x,
            validation_targets=val_y,
            device=device,
        )
        checkpoint = save_predictor_checkpoint(
            output / "predictor.pt",
            predictor_training,
            cfg.ml.predictor,
            metadata={
                "config_hash": cfg.config_hash,
                "training_seeds": list(cfg.synthetic.seeds.tuning_seeds),
                "test_seeds": list(cfg.synthetic.seeds.test_seeds),
                "quick": args.quick,
            },
        )
        horizons = np.arange(1, horizon + 1, dtype=np.int64)
        baseline = evaluate_baselines_multi(
            [series.coefficients for series in test_series], horizons
        )
        learned = evaluate_learned_predictor(
            predictor_training.model,
            [series.coefficients for series in test_series],
            horizons,
            context=context,
            input_mean=predictor_training.input_mean,
            input_std=predictor_training.input_std,
            target_mean=predictor_training.target_mean,
            target_std=predictor_training.target_std,
            device=device,
        )
        plot_prediction_vs_horizon(
            horizons,
            {"persistence": baseline.persistence, "linear AR": baseline.linear_ar, "learned": learned},
            output / "prediction_vs_horizon.png",
        )
        pipeline = Pipeline(cfg)
        command_comparison = evaluate_predictive_commands(
            test_series[0].coefficients,
            pipeline.modal.basis,
            pipeline.command_matrix,
            cfg.dm,
            horizons,
            context=context,
            model=predictor_training.model,
            normalization={
                "input_mean": predictor_training.input_mean,
                "input_std": predictor_training.input_std,
                "target_mean": predictor_training.target_mean,
                "target_std": predictor_training.target_std,
            },
        )
        results["predictor"] = {
            "checkpoint": str(checkpoint),
            "history": predictor_training.history,
            "best_validation_loss": predictor_training.best_validation_loss,
            "epochs_run": predictor_training.epochs_run,
            "horizons": horizons,
            "persistence_rms": baseline.persistence,
            "linear_ar_rms": baseline.linear_ar,
            "learned_rms": learned,
            "predictive_commands": command_comparison,
            "note": (
                "Prediction errors are RMS Zernike-coefficient errors on test seeds. "
                "Command errors compare held-current and predicted commands with the "
                "ideal future command after the configured stroke limits."
            ),
        }
        LOGGER.info("Prediction errors: %s", learned)

    write_json(output / "ml_results.json", results)
    LOGGER.info("Wrote ML results to %s", output)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
