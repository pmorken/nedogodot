"""Write the example tet meshes used by the soft-body rigs and tests (project/rigs/assets/tet).

Usage: python tools/examples/make_tet_examples.py

Voxel shapes split into Kuhn tetrahedra (6 per cell, the same split in every cell, so neighbouring
cells share their face diagonals), written in the three formats NedoTetMesh reads:
  torus.msh            Gmsh ASCII 4.1 (1-based tags, positive orientation)
  torus.node/.ele      TetGen (1-based, corners stored with negative orientation, as TetGen does)
  bracket.json         {"vertices": [[x, y, z], ...], "tets": [[a, b, c, d], ...]}
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "project" / "rigs" / "assets" / "tet"


def manifold_cells(cells: set) -> set:
    """Adds cells until no two cells touch only along an edge or at a corner: such contacts make the
    surface non-manifold (primitives touching at zero distance that no topology filter excludes)."""
    cells = set(cells)
    offsets = [d for d in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, d)) >= 2]
    changed = True
    while changed:
        changed = False
        for c in sorted(cells):
            for d in offsets:
                other = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
                if other not in cells:
                    continue
                # Connected through faces along some axis-by-axis path from c to other?
                axes = [a for a in range(3) if d[a] != 0]
                connected = False
                for order in itertools.permutations(axes):
                    p = list(c)
                    ok = True
                    for a in order[:-1]:
                        p[a] += d[a]
                        if tuple(p) not in cells:
                            ok = False
                            break
                    if ok:
                        connected = True
                        break
                if not connected:
                    p = list(c)
                    for a in axes[:-1]:
                        p[a] += d[a]
                        cells.add(tuple(p))
                    changed = True
    return cells


def kuhn_mesh(inside, shape, cell, origin):
    """Kuhn tets of every cell (i, j, k) of a grid of `shape` cells for which inside(centre), plus
    the cells that keep the surface manifold."""
    occupied = {
        (i, j, k)
        for i, j, k in itertools.product(*(range(n) for n in shape))
        if inside(origin + (np.array([i, j, k]) + 0.5) * cell)
    }
    occupied = manifold_cells(occupied)
    ids = {}
    vertices = []

    def vid(corner):
        if corner not in ids:
            ids[corner] = len(vertices)
            vertices.append(origin + np.array(corner, float) * cell)
        return ids[corner]

    tets = []
    for i, j, k in sorted(occupied):
        for order in itertools.permutations(range(3)):
            corner = [i, j, k]
            tet = [vid(tuple(corner))]
            for axis in order:
                corner[axis] += 1
                tet.append(vid(tuple(corner)))
            tets.append(tet)
    vertices = np.array(vertices)
    tets = np.array(tets)
    edges = vertices[tets[:, 1:]] - vertices[tets[:, :1]]
    flip = np.linalg.det(edges) < 0
    tets[flip] = tets[flip][:, [0, 2, 1, 3]]
    return vertices, tets


def write_gmsh41(path, vertices, tets):
    n, m = len(vertices), len(tets)
    lines = ["$MeshFormat", "4.1 0 8", "$EndMeshFormat", "$Nodes", f"1 {n} 1 {n}", f"3 1 0 {n}"]
    lines += [str(i + 1) for i in range(n)]
    lines += [f"{x:.6f} {y:.6f} {z:.6f}" for x, y, z in vertices]
    lines += ["$EndNodes", "$Elements", f"1 {m} 1 {m}", f"3 1 4 {m}"]
    lines += [f"{e + 1} " + " ".join(str(v + 1) for v in t) for e, t in enumerate(tets)]
    lines += ["$EndElements", ""]
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def write_tetgen(base, vertices, tets):
    node = [f"{len(vertices)} 3 0 0"] + [f"{i + 1} {x:.6f} {y:.6f} {z:.6f}" for i, (x, y, z) in enumerate(vertices)]
    # TetGen lists the corners so that the volume is negative; the importer flips them back.
    ele = [f"{len(tets)} 4 0"] + [f"{e + 1} {a + 1} {c + 1} {b + 1} {d + 1}" for e, (a, b, c, d) in enumerate(tets)]
    base.with_suffix(".node").write_text("\n".join(node) + "\n", encoding="utf-8", newline="\n")
    base.with_suffix(".ele").write_text("\n".join(ele) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # Torus in the XZ plane: major radius 11 cm, minor 4.5 cm, 2.5 cm voxels.
    major, minor, cell = 0.11, 0.045, 0.025

    def in_torus(p):
        return (np.hypot(p[0], p[2]) - major) ** 2 + p[1] ** 2 <= minor**2

    n = int(np.ceil(2 * (major + minor) / cell))
    vertices, tets = kuhn_mesh(in_torus, (n, 4, n), cell, np.array([-n * cell / 2, -2 * cell, -n * cell / 2]))
    write_gmsh41(OUT / "torus.msh", vertices, tets)
    write_tetgen(OUT / "torus", vertices, tets)
    print(f"torus: {len(vertices)} vertices, {len(tets)} tets")

    # L-shaped bracket: 20 x 20 cm, 5 cm wide arms, 5 cm thick (inner corner is concave).
    cell = 0.025

    def in_bracket(p):
        return p[0] < 0.05 or p[1] < 0.05

    vertices, tets = kuhn_mesh(in_bracket, (8, 8, 2), cell, np.zeros(3))
    data = {"vertices": np.round(vertices, 6).tolist(), "tets": tets.tolist()}
    (OUT / "bracket.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8", newline="\n")
    print(f"bracket: {len(vertices)} vertices, {len(tets)} tets")


if __name__ == "__main__":
    main()
