"""The experimental DFLY arm, derived from the production recipe without changing it (arm_env.py is read only)."""

from __future__ import annotations

import sys
from pathlib import Path

import msgspec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arm_env  # noqa: E402

PORT = 30061
DRAFT = "/mnt/nvme0/dsv41-1214/dfly2-b6"
# The starting size only, not yet measured: the startup calibration (on in prod_env) grows or trims from it once the
# drafter is loaded, and a launch that misses the KV pin is a failed launch.
HOT_GPU_MB = "6144"


class Recipe(msgspec.Struct, frozen=True, kw_only=True):
    algorithm: str
    env: dict[str, str]
    argv: tuple[str, ...]


def dfly_recipe(*, port: int = PORT, hot_gpu_mb: str = HOT_GPU_MB) -> Recipe:
    raise NotImplementedError


def dspark_recipe(*, port: int = PORT) -> Recipe:
    raise NotImplementedError
