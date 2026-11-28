"""Shared pytest fixtures.

Test fixtures use small, explicit, synthetic values.  They are not sensor or
DM claims and are never used by production code.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from shwfs.config import PipelineConfig, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def default_config_dir() -> Path:
    return CONFIG_DIR


@pytest.fixture()
def config_dir(tmp_path: Path) -> Path:
    """A writable copy of the repository configs for negative tests."""
    destination = tmp_path / "configs"
    shutil.copytree(CONFIG_DIR, destination)
    return destination


@pytest.fixture()
def cfg(default_config_dir: Path) -> PipelineConfig:
    return load_config(default_config_dir)
