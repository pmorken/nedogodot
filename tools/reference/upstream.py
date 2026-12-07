"""Import individual modules of the upstream NeDO package (thirdparty/nedo) on CPU.

The upstream package ``__init__`` files pull in Triton/CUDA-only modules. We register empty
package stubs so that leaf modules (network, topology, energy kernels, ...) can be imported
directly without executing those ``__init__`` files.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UPSTREAM_ROOT = REPO_ROOT / "thirdparty" / "nedo"
_PACKAGES = ("nedo", "nedo.collision", "nedo.energy", "nedo.nn", "nedo.solver")


def _install_stubs() -> None:
    if not (UPSTREAM_ROOT / "nedo").is_dir():
        raise RuntimeError(f"upstream NeDO not found at {UPSTREAM_ROOT}; run `git submodule update --init`")
    for name in _PACKAGES:
        if name in sys.modules:
            continue
        module = types.ModuleType(name)
        module.__path__ = [str(UPSTREAM_ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = module


def module(name: str):
    """Import ``nedo.<name>`` (e.g. ``"nn.network"``) from the pinned upstream checkout."""
    _install_stubs()
    return importlib.import_module(f"nedo.{name}")


CHECKPOINT = UPSTREAM_ROOT / "checkpoints" / "2026-12-05.pt"
