"""Convert the upstream PyTorch checkpoint into a .nedow tensor archive.

Usage: python tools/reference/convert_weights.py [checkpoint.pt] [out.nedow]

The checkpoint is loaded with ``weights_only=True`` so no pickled code can execute.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nta  # noqa: E402
from upstream import CHECKPOINT, REPO_ROOT  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "project" / "addons" / "nedogodot" / "weights" / "nedo_2026-12-05.nedow"


def convert(checkpoint: Path, out: Path) -> dict[str, object]:
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = raw["config"]["network"]
    tensors: dict[str, object] = {
        "config.width": [int(config["width"])],
        "config.depth": [int(config["depth"])],
        "config.initial_scale": [float(config["initial_scale"])],
    }
    for name, value in raw["network"].items():
        if value.dtype != torch.float32:
            raise ValueError(f"{name}: expected float32, got {value.dtype}")
        tensors[name] = value
    nta.save(out, tensors)
    return tensors


def main() -> None:
    checkpoint = Path(sys.argv[1]) if len(sys.argv) > 1 else CHECKPOINT
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT
    tensors = convert(checkpoint, out)
    params = sum(t.numel() for k, t in tensors.items() if not k.startswith("config."))
    print(f"wrote {out} ({out.stat().st_size} bytes, {params} parameters)")


if __name__ == "__main__":
    main()
