"""Reshape the Phase 5 mannequin (project/rigs/assets/character/mannequin.glb, see trim_character.py)
into a more feminine figure for the character rigs: project/rigs/assets/character/mannequin_f.glb.

Usage: python tools/examples/shape_character.py

A smooth warp of the bind pose (a T-pose, y up, facing +z), weighted per vertex by how much of it
the torso, collarbones and thighs carry (much of the chest's front is skinned to the collarbones),
and the arms drawn in (hands and lower legs keep their shape):
  - a bust: the chest's front subdivided (its edges are about 3.8 cm, too coarse to round), the
    pectoral plate flattened (the mannequin's chest juts forward to a ledge at its lower edge),
    and two rounded bumps on it,
  - a narrower upper chest, ribcage and waist,
  - hips widened gently from the waist and a fuller seat, fading out down the thighs,
  - slimmer shoulders, upper arms and forearms: each arm vertex drawn towards its bone's line (by
    its weight on that bone), so the joint rings and the join to the torso stay whole; the top of
    the upper arm (the shoulder muscle) more,
  - narrower shoulders: each arm moved SHOULDER_IN towards the middle, its joints with it,
  - smaller feet: shorter and narrower about the ankle (the sole stays on the floor), the toe
    joint with them,
  - a rounder head: shorter, a little wider and shallower about its joint.
The bones and animations are kept (and the weights, interpolated where the chest is subdivided);
a moved joint (the upper arms, the toes) gets its new bind-pose position in the skin's inverse
binds, its node's rest translation and the animations' translation keys (the animations key
every bone's translation, at its rest), so every animation plays as before with the joint where
it now is. Normals are turned by the warp's inverse transpose. The garments
(make_character_garments.py) and the collision proxy (make_character_proxy.py) are made from the
result.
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
BUST_X = 0.078  # either side of the middle
BUST_SIZE = (0.042, 0.042)  # gaussian widths across and up
BUST_DEPTH = 0.058  # forward at the centre of each bump
CHEST_EDGE = 0.025  # metres: the chest's front is subdivided to edges at most this long
PLATE = (1.29, 1.45, 0.03)  # the pectoral plate's heights (from, to, easing out over)
PLATE_Z = 0.07  # the chest's front stands out from z = PLATE_Z ...
PLATE_FLATTEN = 0.7  # ... this much less
CHEST_Y, CHEST_REACH = 1.48, 0.12
CHEST_SCALE = 0.86  # x: a narrower upper chest, so the shoulders read narrower
RIBS_Y, RIBS_REACH = 1.24, 0.12
RIBS_SCALE = 0.92  # x: a narrower ribcage, which also leaves the arms more room at the sides
WAIST_Y, WAIST_REACH = 1.07, 0.13
WAIST_SCALE = (0.86, 0.92)  # x, z about the torso's middle
HIPS_Y, HIPS_REACH = 0.88, 0.20  # a long reach: the waist eases into the hips
HIPS_SCALE = (1.09, 1.04, 1.14)  # x, z in front, z behind (the seat)
# Arm bones drawn in towards their lines: (bone, the bone its line runs to, scale across the line,
# the scale at the bone's top, easing to `scale` over the first TOP_REACH of the line).
LIMBS = [
    (f"DEF-{bone}.{side}", f"DEF-{to}.{side}", scale, top)
    for side in ("L", "R")
    for bone, to, scale, top in (
        ("shoulder", "upper_arm", 0.72, 0.72),
        ("upper_arm", "forearm", 0.76, 0.64),  # the shoulder muscle where it meets the arm
        ("forearm", "hand", 0.80, 0.80),
    )
]
TOP_REACH = 0.45
SHOULDER_IN = 0.02  # metres each arm (the upper arm's joint and all below it) moves towards the middle
FOOT_SCALE = 0.8  # across and along, about the ankle (DEF-foot's joint)
HEAD_SCALE = (1.07, 0.88, 0.96)  # x, y, z about the head's joint (DEF-head)


def bump(y: np.ndarray, centre: float, reach: float) -> np.ndarray:
    """1 at `centre`, falling smoothly (cosine squared) to 0 at `reach` away."""
    t = np.clip(np.abs(y - centre) / reach, 0.0, 1.0)
    return np.cos(0.5 * np.pi * t) ** 2


def band(y: np.ndarray, low: float, high: float, ease: float) -> np.ndarray:
    """1 from `low` to `high`, easing (cosine squared) to 0 over `ease` beyond either end."""
    t = np.clip(np.maximum(low - y, y - high) / ease, 0.0, 1.0)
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
    across = bump(x, 0.0, 0.17)
    plate = band(y, *PLATE) * front * across
    out[:, 2] -= PLATE_FLATTEN * np.maximum(z - PLATE_Z, 0.0) * plate
    for side in (-1.0, 1.0):
        d = ((x - side * BUST_X) / BUST_SIZE[0]) ** 2 + ((y - BUST_Y) / BUST_SIZE[1]) ** 2
        out[:, 2] += BUST_DEPTH * np.exp(-0.5 * d) * front
    return out


def towards_line(p: np.ndarray, a: np.ndarray, b: np.ndarray, scale: float, top: float) -> np.ndarray:
    """The displacement scaling points `p` across the segment a-b (towards their nearest points on
    it; round its ends, towards the end), by `top` at a easing to `scale` over TOP_REACH."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0.0, 1.0)
    u = np.clip(t / TOP_REACH, 0.0, 1.0)
    s = top + (scale - top) * u * u * (3.0 - 2.0 * u)
    return (s - 1.0)[:, None] * (p - (a + t[:, None] * ab))


def shaped(points: np.ndarray, weight: np.ndarray, limbs: list, parts: list) -> np.ndarray:
    """`weight`: each vertex's share of the torso warp; `limbs`: (weights, a, b, scale, top) per limb;
    `parts`: (weights, centre, scale per axis, offset) per part scaled about a centre and moved."""
    out = points + weight[:, None] * warp(points)
    for w, a, b, scale, top in limbs:
        out += w[:, None] * towards_line(points, a, b, scale, top)
    for w, centre, scale, offset in parts:
        out += w[:, None] * ((points - centre) * (np.asarray(scale) - 1.0) + offset)
    return out


def turned_normals(points: np.ndarray, normals: np.ndarray, weight: np.ndarray, limbs: list, parts: list) -> np.ndarray:
    """Normals through the warp's Jacobian (central differences), inverse transposed."""
    h = 1e-4
    jac = np.zeros((len(points), 3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        jac[:, :, k] = (shaped(points + e, weight, limbs, parts) - shaped(points - e, weight, limbs, parts)) / (2.0 * h)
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


def in_chest(p: np.ndarray) -> np.ndarray:
    """Points on the chest's front (the bind pose), where it is subdivided."""
    return (p[..., 1] > 1.25) & (p[..., 1] < 1.50) & (p[..., 2] > 0.0) & (np.abs(p[..., 0]) < 0.17)


def merged_weights(joints: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two vertices' skin weights averaged: the four largest, renormalised."""
    total: dict[int, float] = {}
    for j, w in zip(joints.ravel(), weights.ravel(), strict=True):
        total[int(j)] = total.get(int(j), 0.0) + 0.5 * float(w)
    best = sorted(total.items(), key=lambda item: -item[1])[:4]
    best += [(0, 0.0)] * (4 - len(best))
    values = np.array([w for _, w in best])
    return np.array([j for j, _ in best]), values / values.sum()


def add_middle(attributes: dict, a: int, b: int) -> None:
    """Appends the middle of vertices a and b to every attribute list: positions and UVs averaged,
    the normal renormalised, the skin weights merged."""
    joints, weights = merged_weights(
        np.array([attributes["JOINTS_0"][a], attributes["JOINTS_0"][b]]),
        np.array([attributes["WEIGHTS_0"][a], attributes["WEIGHTS_0"][b]]),
    )
    attributes["JOINTS_0"].append(joints)
    attributes["WEIGHTS_0"].append(weights)
    for name, values in attributes.items():
        if name not in ("JOINTS_0", "WEIGHTS_0"):
            mid = (np.asarray(values[a], dtype=np.float64) + np.asarray(values[b], dtype=np.float64)) * 0.5
            if name == "NORMAL":
                mid /= max(np.linalg.norm(mid), 1e-9)
            values.append(mid)


def subdivide_chest(attributes: dict, faces: np.ndarray) -> tuple[dict, np.ndarray]:
    """Splits every edge on the chest's front longer than CHEST_EDGE at its middle, repeatedly,
    re-triangulating each face by which of its edges split (one: two faces; two: three; three:
    four). An edge splits or not by its ends' positions, so both sides of a seam (vertices doubled
    for their UVs) split alike and the surface stays closed. A middle takes its ends' attributes
    on average (normals renormalised, skin weights merged)."""
    attributes = {name: list(values) for name, values in attributes.items()}
    while True:
        p = np.array(attributes["POSITION"])
        keys = [tuple(k) for k in np.round(p / 1e-5).astype(np.int64)]
        split = set()
        for face in faces:
            for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
                if np.linalg.norm(p[a] - p[b]) > CHEST_EDGE and in_chest((p[a] + p[b]) * 0.5):
                    split.add(frozenset((keys[a], keys[b])))
        if not split:
            return {name: np.array(values) for name, values in attributes.items()}, faces
        middles: dict[tuple[int, int], int] = {}

        def middle(a: int, b: int, middles: dict = middles) -> int:
            key = (min(a, b), max(a, b))
            if key not in middles:
                add_middle(attributes, a, b)
                middles[key] = len(attributes["POSITION"]) - 1
            return middles[key]

        out = []
        for face in faces:
            v = [int(i) for i in face]
            cut = [frozenset((keys[v[k]], keys[v[(k + 1) % 3]])) in split for k in range(3)]
            n = sum(cut)
            if n == 0:
                out.append(v)
                continue
            for _ in range(3):  # rotate: edge a-b cut, and with two cuts b-c the other
                if cut[0] and (n != 2 or cut[1]):
                    break
                v, cut = v[1:] + v[:1], cut[1:] + cut[:1]
            a, b, c = v
            mab = middle(a, b)
            if n == 1:
                out += [[a, mab, c], [mab, b, c]]
            elif n == 2:
                mbc = middle(b, c)
                out += [[mab, b, mbc], [a, mab, mbc], [a, mbc, c]]
            else:
                mbc, mca = middle(b, c), middle(c, a)
                out += [[a, mab, mca], [mab, b, mbc], [mca, mbc, c], [mab, mbc, mca]]
        faces = np.array(out, dtype=np.int64)


def append_accessor(
    gltf: dict, binary: bytearray, values: np.ndarray, component: int, kind: str, target: int | None
) -> int:
    """Appends `values` to the binary chunk as a new accessor; returns its index."""
    data = values.astype(DTYPES[component]).tobytes()
    binary.extend(b"\0" * (-len(binary) % 4))
    view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
    if target is not None:
        view["target"] = target
    gltf["bufferViews"].append(view)
    binary.extend(data)
    accessor = {
        "bufferView": len(gltf["bufferViews"]) - 1,
        "componentType": component,
        "count": len(values),
        "type": kind,
    }
    if kind == "VEC3" and component == 5126:
        accessor["min"] = [float(m) for m in values.min(axis=0)]
        accessor["max"] = [float(m) for m in values.max(axis=0)]
    gltf["accessors"].append(accessor)
    gltf["buffers"][0]["byteLength"] = len(binary)
    return len(gltf["accessors"]) - 1


def subdivide_chests(gltf: dict, binary: bytearray) -> None:
    """Subdivides the chest's front in every primitive (subdivide_chest), writing the primitive's
    attributes and indices anew (appended; the old data stays unreferenced)."""
    kinds = {
        "POSITION": (5126, "VEC3"),
        "NORMAL": (5126, "VEC3"),
        "TEXCOORD_0": (5126, "VEC2"),
        "TEXCOORD_1": (5126, "VEC2"),
        "JOINTS_0": (5123, "VEC4"),
        "WEIGHTS_0": (5126, "VEC4"),
    }
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        assert set(attributes) <= set(kinds), attributes
        values = {name: read(gltf, bytes(binary), index).astype(np.float64) for name, index in attributes.items()}
        if gltf["accessors"][attributes["WEIGHTS_0"]]["componentType"] != 5126:
            w = values["WEIGHTS_0"]
            values["WEIGHTS_0"] = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        faces = read(gltf, bytes(binary), primitive["indices"]).reshape(-1, 3).astype(np.int64)
        if not in_chest(values["POSITION"][faces].mean(axis=1)).any():
            continue
        values, faces = subdivide_chest(values, faces)
        for name in attributes:
            component, kind = kinds[name]
            attributes[name] = append_accessor(gltf, binary, values[name], component, kind, 34962)
        primitive["indices"] = append_accessor(gltf, binary, faces.ravel(), 5125, "SCALAR", 34963)


def compacted(gltf: dict, binary: bytes) -> bytes:
    """Drops the accessors and buffer data nothing references any more (the subdivided primitives'
    old attributes), renumbering the rest; returns the new binary chunk."""
    used: list[int] = []

    def keep(index: int) -> int:
        if index not in used:
            used.append(index)
        return used.index(index)

    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["attributes"] = {name: keep(i) for name, i in primitive["attributes"].items()}
            if "indices" in primitive:
                primitive["indices"] = keep(primitive["indices"])
    for skin in gltf.get("skins", []):
        skin["inverseBindMatrices"] = keep(skin["inverseBindMatrices"])
    for animation in gltf.get("animations", []):
        for sampler in animation["samplers"]:
            sampler["input"] = keep(sampler["input"])
            sampler["output"] = keep(sampler["output"])
    out = bytearray()
    views, accessors = [], []
    for index in used:
        accessor = dict(gltf["accessors"][index])
        view = dict(gltf["bufferViews"][accessor["bufferView"]])
        data = binary[view.get("byteOffset", 0) : view.get("byteOffset", 0) + view["byteLength"]]
        out.extend(b"\0" * (-len(out) % 4))
        view["byteOffset"] = len(out)
        out.extend(data)
        views.append(view)
        accessor["bufferView"] = len(views) - 1
        accessors.append(accessor)
    gltf["accessors"] = accessors
    gltf["bufferViews"] = views
    gltf["buffers"] = [{"byteLength": len(out)}]
    return bytes(out)


def inverse_binds(gltf: dict, binary: bytes) -> np.ndarray:
    """The skin's inverse bind matrices (n x 4 x 4, row major)."""
    accessor = gltf["accessors"][gltf["skins"][0]["inverseBindMatrices"]]
    data = np.frombuffer(accessor_bytes(gltf, binary, accessor), np.float32).reshape(-1, 4, 4)
    return np.array([m.T.astype(np.float64) for m in data])


def write_inverse_binds(gltf: dict, binary: bytearray, matrices: np.ndarray) -> None:
    accessor = gltf["accessors"][gltf["skins"][0]["inverseBindMatrices"]]
    view = gltf["bufferViews"][accessor["bufferView"]]
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    stride = view.get("byteStride", 64)
    for i, m in enumerate(matrices):
        struct.pack_into("<16f", binary, start + i * stride, *m.T.astype(np.float32).ravel())


def move_joint(gltf: dict, binary: bytearray, binds: np.ndarray, name: str, delta: np.ndarray) -> None:
    """Moves joint `name` and everything below it by `delta` (world, bind pose): the inverse binds of
    its subtree (in `binds`, written back by the caller), its node's rest translation and every
    animation key of that translation (by the same offset in its parent's frame)."""
    skin_joints = gltf["skins"][0]["joints"]
    nodes = gltf["nodes"]
    node = next(j for j in skin_joints if nodes[j]["name"] == name)
    parent = next(i for i, n in enumerate(nodes) if node in n.get("children", []))
    parent_bind = np.linalg.inv(binds[skin_joints.index(parent)])
    local = np.linalg.solve(parent_bind[:3, :3], delta)
    nodes[node]["translation"] = [float(t) for t in np.asarray(nodes[node].get("translation", [0, 0, 0])) + local]
    keys = set()  # each keyframe accessor once (channels may share one)
    for animation in gltf.get("animations", []):
        for channel in animation["channels"]:
            if channel["target"].get("node") == node and channel["target"]["path"] == "translation":
                keys.add(animation["samplers"][channel["sampler"]]["output"])
    for index in keys:
        write(gltf, binary, index, read(gltf, bytes(binary), index).astype(np.float64) + local)
    stack = [node]
    while stack:
        n = stack.pop()
        stack += nodes[n].get("children", [])
        if n in skin_joints:
            k = skin_joints.index(n)
            bind = np.linalg.inv(binds[k])
            bind[:3, 3] += delta
            binds[k] = np.linalg.inv(bind)


def subtree_joints(gltf: dict, name: str) -> list[int]:
    """Skin joint indices of the named joint and everything below it."""
    skin_joints = gltf["skins"][0]["joints"]
    nodes = gltf["nodes"]
    stack = [next(j for j in skin_joints if nodes[j]["name"] == name)]
    out = []
    while stack:
        n = stack.pop()
        stack += nodes[n].get("children", [])
        if n in skin_joints:
            out.append(skin_joints.index(n))
    return out


def joint_positions(gltf: dict, binary: bytes) -> np.ndarray:
    """Each joint's bind-pose position (from the inverse bind matrices, column major)."""
    accessor = gltf["accessors"][gltf["skins"][0]["inverseBindMatrices"]]
    inverse_binds = np.frombuffer(accessor_bytes(gltf, binary, accessor), np.float32).reshape(-1, 4, 4)
    return np.array([np.linalg.inv(m.T.astype(np.float64))[:3, 3] for m in inverse_binds])


def main() -> None:
    gltf, data = read_glb(SOURCE.read_bytes())
    binary = bytearray(data)
    subdivide_chests(gltf, binary)
    data = bytes(binary)
    joints = [gltf["nodes"][j]["name"] for j in gltf["skins"][0]["joints"]]
    shaped_joint = np.array([name in SHAPED for name in joints], dtype=np.float64)
    heads = joint_positions(gltf, data)
    # Parts scaled about a centre and moved: (joints carrying them, centre, scale, offset).
    part_specs = []
    for side, sign in (("L", 1.0), ("R", -1.0)):
        part_specs.append(
            (
                subtree_joints(gltf, f"DEF-upper_arm.{side}"),
                np.zeros(3),
                (1, 1, 1),
                np.array([-sign * SHOULDER_IN, 0.0, 0.0]),
            )
        )
        part_specs.append(
            (
                subtree_joints(gltf, f"DEF-foot.{side}"),
                heads[joints.index(f"DEF-foot.{side}")],
                (FOOT_SCALE, 1.0, FOOT_SCALE),
                np.zeros(3),
            )
        )
    part_specs.append((subtree_joints(gltf, "DEF-head"), heads[joints.index("DEF-head")], HEAD_SCALE, np.zeros(3)))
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
        for name, to, scale, top in LIMBS:
            j = joints.index(name)
            limbs.append((((bone == j) * weights).sum(axis=1), heads[j], heads[joints.index(to)], scale, top))
        parts = [
            ((np.isin(bone, ids) * weights).sum(axis=1), centre, scale, offset)
            for ids, centre, scale, offset in part_specs
        ]
        moved = shaped(points, weight, limbs, parts)
        write(gltf, binary, attributes["POSITION"], moved)
        write(gltf, binary, attributes["NORMAL"], turned_normals(points, normals, weight, limbs, parts))
        print(f"{len(points)} vertices, moved up to {np.linalg.norm(moved - points, axis=1).max() * 100:.1f} cm")
    # The joints that moved with their parts.
    binds = inverse_binds(gltf, data)
    for side, sign in (("L", 1.0), ("R", -1.0)):
        move_joint(gltf, binary, binds, f"DEF-upper_arm.{side}", np.array([-sign * SHOULDER_IN, 0.0, 0.0]))
        ankle = heads[joints.index(f"DEF-foot.{side}")]
        toe = heads[joints.index(f"DEF-toe.{side}")]
        move_joint(gltf, binary, binds, f"DEF-toe.{side}", (toe - ankle) * (FOOT_SCALE - 1.0) * np.array([1, 0, 1]))
    write_inverse_binds(gltf, binary, binds)
    OUT.write_bytes(write_glb(gltf, compacted(gltf, bytes(binary))))
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
