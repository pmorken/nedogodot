"""Reshape the Phase 5 mannequin (project/rigs/assets/character/mannequin.glb, see trim_character.py)
into a more feminine figure for the character rigs: project/rigs/assets/character/mannequin_f.glb.

Usage: python tools/examples/shape_character.py

A smooth warp of the bind pose (a T-pose, y up, facing +z), weighted per vertex by how much of it
the torso, collarbones and thighs carry (much of the chest's front is skinned to the collarbones),
and the arms drawn in (hands, head and lower legs stay as they are):
  - a bust: two rounded bumps on the chest's front,
  - a narrower upper chest, ribcage and waist,
  - hips widened gently from the waist and a fuller seat, fading out down the thighs,
  - slimmer shoulders, upper arms and forearms: each arm vertex drawn towards its bone's line (by
    its weight on that bone), so the joint rings and the join to the torso stay whole.
The skeleton and skin are kept (bones, inverse binds, weights), so every animation plays as before;
only vertex positions and normals change (normals turned by the warp's inverse transpose). The
garments (make_character_garments.py) are fitted to the result.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trim_character import COMPONENT_BYTES, COMPONENTS, accessor_bytes, read_glb, write_glb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHARACTER = ROOT / "project" / "rigs" / "assets" / "character"
SOURCE = CHARACTER / "mannequin.glb"
OUT = CHARACTER / "mannequin_f.glb"
DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}

# Bones whose vertices are shaped (the rest are held where they are, by their weight).
SHAPED = (
    "DEF-hips",
    "DEF-spine.001",
    "DEF-spine.002",
    "DEF-spine.003",
    "DEF-shoulder.L",  # the chest's top corners
    "DEF-shoulder.R",
    "DEF-thigh.L",
    "DEF-thigh.R",
)

BUST_Y = 1.36  # the bust's centre height (armpits about 1.38)
BUST_X = 0.072  # either side of the middle
BUST_SIZE = (0.040, 0.048)  # gaussian widths across and up
BUST_DEPTH = 0.052  # forward at the centre of each bump
CHEST_Y, CHEST_REACH = 1.48, 0.12
CHEST_SCALE = 0.90  # x: a narrower upper chest, so the shoulders read narrower
RIBS_Y, RIBS_REACH = 1.24, 0.12
RIBS_SCALE = 0.92  # x: a narrower ribcage, which also leaves the arms more room at the sides
WAIST_Y, WAIST_REACH = 1.07, 0.13
WAIST_SCALE = (0.86, 0.92)  # x, z about the torso's middle
HIPS_Y, HIPS_REACH = 0.88, 0.20  # a long reach: the waist eases into the hips
HIPS_SCALE = (1.09, 1.04, 1.14)  # x, z in front, z behind (the seat)
# Arm bones drawn in towards their lines: (bone, the bone its line runs to, scale across the line).
LIMBS = [
    (f"DEF-{bone}.{side}", f"DEF-{to}.{side}", scale)
    for side in ("L", "R")
    for bone, to, scale in (("shoulder", "upper_arm", 0.84), ("upper_arm", "forearm", 0.76), ("forearm", "hand", 0.80))
]


def bump(y: np.ndarray, centre: float, reach: float) -> np.ndarray:
    """1 at `centre`, falling smoothly (cosine squared) to 0 at `reach` away."""
    t = np.clip(np.abs(y - centre) / reach, 0.0, 1.0)
    return np.cos(0.5 * np.pi * t) ** 2


def middle_z(y: np.ndarray) -> np.ndarray:
    """The torso's middle front to back at height y (from the mannequin's profile: 1-2 cm forward of
    the origin over the hips and waist)."""
    return np.interp(y, [0.8, 1.0, 1.2, 1.4], [0.0, 0.0, 0.01, 0.0])


def warp(p: np.ndarray) -> np.ndarray:
    """The displacement at points `p` (n x 3), before weighting."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    c = middle_z(y)
    out = np.zeros_like(p)
    out[:, 0] += x * (CHEST_SCALE - 1.0) * bump(y, CHEST_Y, CHEST_REACH)
    out[:, 0] += x * (RIBS_SCALE - 1.0) * bump(y, RIBS_Y, RIBS_REACH)
    w = bump(y, WAIST_Y, WAIST_REACH)
    out[:, 0] += x * (WAIST_SCALE[0] - 1.0) * w
    out[:, 2] += (z - c) * (WAIST_SCALE[1] - 1.0) * w
    h = bump(y, HIPS_Y, HIPS_REACH)
    out[:, 0] += x * (HIPS_SCALE[0] - 1.0) * h
    behind = 0.5 - 0.5 * np.tanh((z - c) / 0.02)
    z_scale = HIPS_SCALE[1] + (HIPS_SCALE[2] - HIPS_SCALE[1]) * behind
    out[:, 2] += (z - c) * (z_scale - 1.0) * h
    front = 0.5 + 0.5 * np.tanh((z - c - 0.04) / 0.015)
    for side in (-1.0, 1.0):
        d = ((x - side * BUST_X) / BUST_SIZE[0]) ** 2 + ((y - BUST_Y) / BUST_SIZE[1]) ** 2
        lift = BUST_DEPTH * np.exp(-0.5 * d) * front
        out[:, 2] += lift
        out[:, 1] -= 0.25 * lift  # a little weight: the fullness sits low
    return out


def towards_line(p: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float) -> np.ndarray:
    """The displacement scaling points `p` across the segment a-b (towards their nearest points on
    it; round its ends, towards the end)."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    return (scale - 1.0) * (p - (a + t[:, None] * ab))


def shaped(points: np.ndarray, weight: np.ndarray, limbs: list) -> np.ndarray:
    """`weight`: each vertex's share of the torso warp; `limbs`: (weights, a, b, scale) per limb."""
    out = points + weight[:, None] * warp(points)
    for w, a, b, scale in limbs:
        out += w[:, None] * towards_line(points, a, b, scale)
    return out


def turned_normals(points: np.ndarray, normals: np.ndarray, weight: np.ndarray, limbs: list) -> np.ndarray:
    """Normals through the warp's Jacobian (central differences), inverse transposed."""
    h = 1e-4
    jac = np.zeros((len(points), 3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        jac[:, :, k] = (shaped(points + e, weight, limbs) - shaped(points - e, weight, limbs)) / (2.0 * h)
    out = np.einsum("nkj,nk->nj", np.linalg.inv(jac), normals)  # J^-T n
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def read(gltf: dict, binary: bytes, index: int) -> np.ndarray:
    accessor = gltf["accessors"][index]
    data = np.frombuffer(accessor_bytes(gltf, binary, accessor), DTYPES[accessor["componentType"]])
    return data.reshape(accessor["count"], COMPONENTS[accessor["type"]])


def write(gltf: dict, binary: bytearray, index: int, values: np.ndarray) -> None:
    """Overwrites a float VEC3 accessor in place (strided or not)."""
    accessor = gltf["accessors"][index]
    assert accessor["componentType"] == 5126 and accessor["type"] == "VEC3"
    view = gltf["bufferViews"][accessor["bufferView"]]
    element = 3 * COMPONENT_BYTES[5126]
    stride = view.get("byteStride", element)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    for i, v in enumerate(values.astype(np.float32)):
        struct.pack_into("<3f", binary, start + i * stride, *v)
    if "min" in accessor:
        accessor["min"] = [float(m) for m in values.min(axis=0)]
        accessor["max"] = [float(m) for m in values.max(axis=0)]


def joint_positions(gltf: dict, binary: bytes) -> np.ndarray:
    """Each joint's bind-pose position (from the inverse bind matrices, column major)."""
    accessor = gltf["accessors"][gltf["skins"][0]["inverseBindMatrices"]]
    inverse_binds = np.frombuffer(accessor_bytes(gltf, binary, accessor), np.float32).reshape(-1, 4, 4)
    return np.array([np.linalg.inv(m.T.astype(np.float64))[:3, 3] for m in inverse_binds])


def main() -> None:
    gltf, data = read_glb(SOURCE.read_bytes())
    binary = bytearray(data)
    joints = [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]]
    shaped_joint = np.array([name in SHAPED for name in joints], dtype=np.float64)
    heads = joint_positions(gltf, data)
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        points = read(gltf, data, attributes["POSITION"]).astype(np.float64)
        normals = read(gltf, data, attributes["NORMAL"]).astype(np.float64)
        bone = read(gltf, data, attributes["JOINTS_0"]).astype(np.int64)
        weights = read(gltf, data, attributes["WEIGHTS_0"]).astype(np.float64)
        if gltf["accessors"][attributes["WEIGHTS_0"]]["componentType"] != 5126:
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-9)
        weight = (shaped_joint[bone] * weights).sum(axis=1)
        limbs = []
        for name, to, scale in LIMBS:
            j = joints.index(name)
            limbs.append((((bone == j) * weights).sum(axis=1), heads[j], heads[joints.index(to)], scale))
        moved = shaped(points, weight, limbs)
        write(gltf, binary, attributes["POSITION"], moved)
        write(gltf, binary, attributes["NORMAL"], turned_normals(points, normals, weight, limbs))
        print(f"{len(points)} vertices, moved up to {np.linalg.norm(moved - points, axis=1).max() * 100:.1f} cm")
    OUT.write_bytes(write_glb(gltf, bytes(binary)))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
