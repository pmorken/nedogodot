"""Trim Quaternius's CC0 Universal Animation Library (Standard) to the character used by the Phase 5
character rig (project/rigs/assets/character/mannequin.glb): the mannequin mesh, its skin and node
tree, and a few of the 45 animations, the rest of the buffer dropped (6.6 MB to about 1 MB).

Usage: python tools/examples/trim_character.py <AnimationLibrary_Godot_Standard.glb or the zip>

The library: https://opengameart.org/content/universal-animation-library (also quaternius.com),
CC0 1.0 (see THIRD_PARTY_NOTICES.md). The mannequin is 1.83 m tall, bound in a T-pose (arms along
x), y up, 53 bones (Rigify DEF- names), 13,744 triangles in two surfaces (body and joints).
"""

from __future__ import annotations

import io
import json
import struct
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "project" / "rigs" / "assets" / "character" / "mannequin.glb"
KEEP = ["A_TPose", "Idle_Loop", "Dance_Loop", "Walk_Loop", "Jog_Fwd_Loop"]
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
COMPONENT_BYTES = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}


def read_glb(data: bytes) -> tuple[dict, bytes]:
    magic, _version, _length = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67, "not a glb"
    json_length, _ = struct.unpack_from("<II", data, 12)
    gltf = json.loads(data[20 : 20 + json_length])
    offset = 20 + json_length
    bin_length, _ = struct.unpack_from("<II", data, offset)
    return gltf, data[offset + 8 : offset + 8 + bin_length]


def write_glb(gltf: dict, binary: bytes) -> bytes:
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary += b"\0" * (-len(binary) % 4)
    length = 12 + 8 + len(text) + 8 + len(binary)
    header = struct.pack("<III", 0x46546C67, 2, length)
    return (
        header + struct.pack("<II", len(text), 0x4E4F534A) + text + struct.pack("<II", len(binary), 0x004E4942) + binary
    )


def accessor_bytes(gltf: dict, binary: bytes, accessor: dict) -> bytes:
    """The accessor's elements, tightly packed."""
    assert "sparse" not in accessor, "sparse accessors are not handled"
    view = gltf["bufferViews"][accessor["bufferView"]]
    element = COMPONENTS[accessor["type"]] * COMPONENT_BYTES[accessor["componentType"]]
    stride = view.get("byteStride", element)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    if stride == element:
        return binary[start : start + element * accessor["count"]]
    return b"".join(binary[start + i * stride : start + i * stride + element] for i in range(accessor["count"]))


def trim(gltf: dict, binary: bytes) -> tuple[dict, bytes]:
    names = [a["name"] for a in gltf["animations"]]
    missing = [n for n in KEEP if n not in names]
    assert not missing, f"animations not found: {missing}"
    gltf["animations"] = [a for a in gltf["animations"] if a["name"] in KEEP]
    assert not gltf.get("images"), "images are not handled"

    # Every accessor still referenced, renumbered in order of first use, each in its own view.
    used: dict[int, int] = {}

    def use(index: int) -> int:
        if index not in used:
            used[index] = len(used)
        return used[index]

    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["attributes"] = {k: use(v) for k, v in primitive["attributes"].items()}
            if "indices" in primitive:
                primitive["indices"] = use(primitive["indices"])
            assert "targets" not in primitive, "blend shapes are not handled"
    for skin in gltf.get("skins", []):
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = use(skin["inverseBindMatrices"])
    for animation in gltf["animations"]:
        for sampler in animation["samplers"]:
            sampler["input"] = use(sampler["input"])
            sampler["output"] = use(sampler["output"])

    accessors = [None] * len(used)
    views = []
    out = bytearray()
    for old, new in sorted(used.items(), key=lambda item: item[1]):
        accessor = dict(gltf["accessors"][old])
        data = accessor_bytes(gltf, binary, accessor)
        out += b"\0" * (-len(out) % 4)
        views.append({"buffer": 0, "byteOffset": len(out), "byteLength": len(data)})
        out += data
        accessor["bufferView"] = len(views) - 1
        accessor.pop("byteOffset", None)
        accessors[new] = accessor
    gltf["accessors"] = accessors
    gltf["bufferViews"] = views
    gltf["buffers"] = [{"byteLength": len(out)}]
    return gltf, bytes(out)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    source = Path(sys.argv[1])
    data = source.read_bytes()
    if source.suffix.lower() == ".zip":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            name = next(n for n in archive.namelist() if n.endswith("AnimationLibrary_Godot_Standard.glb"))
            data = archive.read(name)
    gltf, binary = trim(*read_glb(data))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(write_glb(gltf, binary))
    print(f"{OUT.relative_to(ROOT)}: {OUT.stat().st_size / 1e6:.2f} MB, animations {KEEP}")


if __name__ == "__main__":
    main()
