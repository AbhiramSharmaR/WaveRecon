"""Robust Shack-Hartmann wavefront reconstruction (methods-validation baseline).

This package is intentionally conservative: every optical, sensor and DM number
comes from YAML, every algorithm is a provisional candidate validated first on
synthetic ground truth, and no code path can command physical hardware.
"""

from __future__ import annotations

from shwfs.config import ConfigError, PipelineConfig, environment_info, load_config

__version__ = "0.1.0"

__all__ = [
    "ConfigError",
    "PipelineConfig",
    "environment_info",
    "load_config",
    "__version__",
]
