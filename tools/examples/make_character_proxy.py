"""Make the character's collision proxy (project/rigs/assets/character/mannequin_f_collider.glb) from
its mesh (mannequin_f.glb, see shape_character.py): the body as it is, the hands replaced by a convex
hull per bone.

Usage: python tools/examples/make_character_proxy.py

The hands are 71% of the mesh's triangles, and colliding with them costs about 9 ms of GPU a tick
(PLAN, Phase 7 chunk 2); leaving them out opens the arms at the wrists, and cloth that reaches the
inside of a limb blows the solver up. So the proxy keeps a closed surface everywhere:
  - every triangle of the mesh but the hands' (those whose corners all carry half their weight or
    more on a hand bone or its children, as NedoSkinnedCollider3D.excluded_bones leaves out),
  - each opening that leaves (the wrists) capped by a fan round its middle, skinned as the
    opening's rim on average,
  - per bone of each hand (the palm, every finger segment), the convex hull of the vertices that
    carry 0.3 or more of their weight on it, at most HULL_POINTS of them (farthest first), bound
    to that bone alone, pushed out by HULL_INFLATE along its normals (so that no two shells share a
    vertex and each stays a part of its own). Neighbouring hulls overlap at the joints, so they
    move with any pose of the fingers (in the animations the fingers hold one curled pose; open in
    the T-pose).
The skeleton and skin are kept (the same joints and inverse binds), so the proxy plays every
animation of the mesh. It has no animations or materials of its own: NedoCharacter puts its mesh
under the mesh's skeleton, hidden, for NedoSkinnedCollider3D.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shape_character import read  # noqa: E402
from trim_character import accessor_bytes, read_glb, write_glb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHARACTER = ROOT / "project" / "rigs" / "assets" / "character"
SOURCE = CHARACTER / "mannequin_f.glb"
OUT = CHARACTER / "mannequin_f_collider.glb"
HANDS = ("DEF-hand.L", "DEF-hand.R")
HAND_WEIGHT = 0.5  # a corner on the hand (as excluded_bones)
HULL_WEIGHT = 0.3  # a vertex in its bone's hull
HULL_POINTS = 24  # per finger segment
PALM_POINTS = 48
HULL_INFLATE = 0.001  # metres
MAX_OUTSIDE = 0.005  # metres: how far a hand vertex may stick out of the hulls (in the bind pose)
WELD = 1e-5  # metres


def subtree(gltf: dict, joints: list[int], name: str) -> set[int]:
    """Skin joint indices of the named joint and its descendants."""
    names = [gltf["nodes"][j]["name"] for j in joints]
    stack = [joints[names.index(name)]]
    nodes = set()
    while stack:
        node = stack.pop()
        nodes.add(node)
        stack += gltf["nodes"][node].get("children", [])
    return {k for k, j in enumerate(joints) if j in nodes}


def load_mesh(gltf: dict, binary: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every primitive of the skinned mesh together: positions, joints, weights (normalised), faces."""
    positions, bones, weights, faces = [], [], [], []
    base = 0
    for primitive in gltf["meshes"][0]["primitives"]:
        attributes = primitive["attributes"]
        p = read(gltf, binary, attributes["POSITION"]).astype(np.float64)
        w = read(gltf, binary, attributes["WEIGHTS_0"]).astype(np.float64)
        positions.append(p)
        bones.append(read(gltf, binary, attributes["JOINTS_0"]).astype(np.int64))
        weights.append(w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9))
        faces.append(read(gltf, binary, primitive["indices"]).reshape(-1, 3).astype(np.int64) + base)
        base += len(p)
    return np.vstack(positions), np.vstack(bones), np.vstack(weights), np.vstack(faces)


def weld(positions: np.ndarray) -> np.ndarray:
    """A representative index per vertex (vertices at the same position share one)."""
    keys = np.round(positions / WELD).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return first[inverse.ravel()]


def open_edges(faces: np.ndarray, welded: np.ndarray) -> list[tuple[int, int]]:
    """Directed edges (welded ids) used by one face only."""
    count: dict[tuple[int, int], int] = {}
    directed = []
    for face in welded[faces]:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (min(a, b), max(a, b))
            count[key] = count.get(key, 0) + 1
            directed.append((int(a), int(b)))
    return [(a, b) for a, b in directed if count[(min(a, b), max(a, b))] == 1]


def loops(edges: list[tuple[int, int]]) -> list[list[int]]:
    """The open edges chained into loops (each in the faces' winding)."""
    after = {a: b for a, b in edges}
    assert len(after) == len(edges), "an opening's rim touches itself"
    out = []
    while after:
        start, b = after.popitem()
        loop = [start]
        while b != start:
            loop.append(b)
            b = after.pop(b)
        out.append(loop)
    return out


def top4(bones: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four largest of a sparse weight row (joint, weight pairs), renormalised."""
    total: dict[int, float] = {}
    for j, w in zip(bones.ravel(), weights.ravel(), strict=True):
        total[int(j)] = total.get(int(j), 0.0) + float(w)
    best = sorted(total.items(), key=lambda item: -item[1])[:4]
    best += [(0, 0.0)] * (4 - len(best))
    joints = np.array([j for j, _ in best])
    values = np.array([w for _, w in best])
    return joints, values / values.sum()


def farthest_points(points: np.ndarray, count: int) -> np.ndarray:
    if len(points) <= count:
        return points
    chosen = [int(np.argmax(np.linalg.norm(points - points.mean(axis=0), axis=1)))]
    distance = np.linalg.norm(points - points[chosen[0]], axis=1)
    while len(chosen) < count:
        chosen.append(int(np.argmax(distance)))
        distance = np.minimum(distance, np.linalg.norm(points - points[chosen[-1]], axis=1))
    return points[chosen]


def hull(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """A closed convex hull of at most `count` of the points (outward winding): vertices, faces."""
    points = farthest_points(np.unique(points, axis=0), count)
    shape = ConvexHull(points)
    used = np.unique(shape.simplices)
    remap = -np.ones(len(points), dtype=np.int64)
    remap[used] = np.arange(len(used))
    vertices = points[used]
    faces = remap[shape.simplices]
    centre = vertices.mean(axis=0)
    for f, face in enumerate(faces):
        a, b, c = vertices[face]
        if np.dot(np.cross(b - a, c - a), a - centre) < 0:
            faces[f] = face[[0, 2, 1]]
    return vertices, faces


def vertex_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(positions)
    a, b, c = (positions[faces[:, i]] for i in range(3))
    n = np.cross(b - a, c - a)
    for i in range(3):
        np.add.at(normals, faces[:, i], n)
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)


def build(gltf: dict, binary: bytes) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    joints = gltf["skins"][0]["joints"]
    positions, bones, weights, faces = load_mesh(gltf, binary)
    report = {"mesh triangles": len(faces)}
    on_hand_bone = np.zeros(len(joints), dtype=bool)
    hand_sets = [subtree(gltf, joints, name) for name in HANDS]
    for bone_set in hand_sets:
        on_hand_bone[list(bone_set)] = True
    hand_weight = (on_hand_bone[bones] * weights).sum(axis=1)
    hand_face = (hand_weight[faces] >= HAND_WEIGHT).all(axis=1)
    kept = faces[~hand_face]
    report["hand triangles removed"] = int(hand_face.sum())

    out_p = [positions]
    out_j = [bones]
    out_w = [weights]
    out_f = [kept]
    count = len(positions)

    # Cap each opening with a fan round its middle (wound as the rim's faces, so it faces out).
    welded = weld(positions)
    rims = loops(open_edges(kept, welded))
    report["openings capped"] = len(rims)
    for rim in rims:
        rim_ids = np.array(rim)
        joints4, weights4 = top4(bones[rim_ids], weights[rim_ids])
        out_p.append(positions[rim_ids].mean(axis=0)[None])
        out_j.append(joints4[None])
        out_w.append(weights4[None])
        n = len(rim)
        out_f.append(np.array([[rim[(i + 1) % n], rim[i], count] for i in range(n)]))
        count += 1

    # A hull per hand bone, bound to it alone.
    hull_faces = 0
    hand_hulls: list[tuple[np.ndarray, np.ndarray]] = []  # each hull's planes: normals, offsets
    for name, bone_set in zip(HANDS, hand_sets, strict=True):
        palm = [gltf["nodes"][j]["name"] for j in joints].index(name)
        for bone in sorted(bone_set):
            weight = ((bones == bone) * weights).sum(axis=1)
            points = positions[weight >= HULL_WEIGHT]
            if len(points) < 4:
                continue
            vertices, hull_f = hull(points, PALM_POINTS if bone == palm else HULL_POINTS)
            vertices = vertices + HULL_INFLATE * vertex_normals(vertices, hull_f)
            a, b, c = (vertices[hull_f[:, i]] for i in range(3))
            normals = np.cross(b - a, c - a)
            normals /= np.linalg.norm(normals, axis=1, keepdims=True)
            hand_hulls.append((normals, (normals * a).sum(axis=1)))
            out_p.append(vertices)
            out_j.append(np.tile([bone, 0, 0, 0], (len(vertices), 1)))
            out_w.append(np.tile([1.0, 0.0, 0.0, 0.0], (len(vertices), 1)))
            out_f.append(hull_f + count)
            count += len(vertices)
            hull_faces += len(hull_f)
    report["hand hull triangles"] = hull_faces
    # How far each hand vertex lies outside the nearest hull (0 inside one).
    hand_points = positions[np.unique(faces[hand_face])]
    outside = np.full(len(hand_points), np.inf)
    for normals, offsets in hand_hulls:
        outside = np.minimum(outside, np.maximum((hand_points @ normals.T - offsets).max(axis=1), 0.0))
    report["hand vertices outside the hulls, worst (mm)"] = round(float(outside.max()) * 1000, 2)

    p, j, w, f = np.vstack(out_p), np.vstack(out_j), np.vstack(out_w), np.vstack(out_f)
    used = np.unique(f)  # the removed hand faces' vertices go
    remap = -np.ones(len(p), dtype=np.int64)
    remap[used] = np.arange(len(used))
    p, j, w, f = p[used], j[used], w[used], remap[f]
    report["proxy triangles"] = len(f)
    report["open edges"] = len(open_edges(f, weld(p)))
    return p, j, w, f, report


def write_proxy(gltf: dict, binary: bytes, p, j, w, f) -> bytes:
    """The source's nodes and skin with the proxy as its only mesh, no animations or materials."""
    skin = gltf["skins"][0]
    inverse_binds = accessor_bytes(gltf, binary, gltf["accessors"][skin["inverseBindMatrices"]])
    out = bytearray()
    views, accessors = [], []

    def add(data: bytes, component: int, kind: str, count: int, target: int | None, bounds=None) -> int:
        out.extend(b"\0" * (-len(out) % 4))
        view = {"buffer": 0, "byteOffset": len(out), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        out.extend(data)
        accessor = {"bufferView": len(views) - 1, "componentType": component, "count": count, "type": kind}
        if bounds is not None:
            accessor["min"], accessor["max"] = bounds
        accessors.append(accessor)
        return len(accessors) - 1

    p32 = p.astype(np.float32)
    bounds = ([float(v) for v in p32.min(0)], [float(v) for v in p32.max(0)])
    position = add(p32.tobytes(), 5126, "VEC3", len(p), 34962, bounds)
    normal = add(vertex_normals(p, f).astype(np.float32).tobytes(), 5126, "VEC3", len(p), 34962)
    joint = add(j.astype(np.uint16).tobytes(), 5123, "VEC4", len(p), 34962)
    weight = add(w.astype(np.float32).tobytes(), 5126, "VEC4", len(p), 34962)
    indices = add(f.astype(np.uint32).tobytes(), 5125, "SCALAR", f.size, 34963)
    skin["inverseBindMatrices"] = add(inverse_binds, 5126, "MAT4", len(skin["joints"]), None)

    gltf["meshes"] = [
        {
            "name": "Collider",
            "primitives": [
                {
                    "attributes": {"POSITION": position, "NORMAL": normal, "JOINTS_0": joint, "WEIGHTS_0": weight},
                    "indices": indices,
                }
            ],
        }
    ]
    for node in gltf["nodes"]:
        if "mesh" in node:
            node["name"] = "Collider"
    for key in ("animations", "materials", "textures", "images", "samplers"):
        gltf.pop(key, None)
    gltf["accessors"] = accessors
    gltf["bufferViews"] = views
    gltf["buffers"] = [{"byteLength": len(out)}]
    return write_glb(gltf, bytes(out))


def main() -> None:
    gltf, binary = read_glb(SOURCE.read_bytes())
    p, j, w, f, report = build(gltf, binary)
    assert report["open edges"] == 0, report
    assert report["hand vertices outside the hulls, worst (mm)"] <= MAX_OUTSIDE * 1000, report
    OUT.write_bytes(write_proxy(gltf, binary, p, j, w, f))
    for key, value in report.items():
        print(f"{key}: {value}")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
