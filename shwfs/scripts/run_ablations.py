"""Run ablation experiments with strict tuning/test separation."""

from __future__ import annotations

import argparse
import logging
import sys

from shwfs.config import load_config
from shwfs.evaluation.experiments import run_ablation

LOGGER = logging.getLogger("shwfs.run_ablations")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output-dir", default="outputs/ablations")
    parser.add_argument("--n-frames", type=int, default=16)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config_dir)
    result = run_ablation(cfg, n_frames=args.n_frames, output_dir=args.output_dir)
    print(result.to_markdown())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
