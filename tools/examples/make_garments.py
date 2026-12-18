"""Write the example garments and the mannequin used by the garment rigs and tests
(project/rigs/assets/garments).

Usage: python tools/examples/make_garments.py

Each file is JSON: {"vertices": [[x, y, z], ...], "uvs": [[u, v], ...], "triangles": [[a, b, c], ...],
"stitches": [[x, y, z], ...]} with one UV per vertex (vertices split along UV seams share a
position: NedoCloth3D welds them), triangles wound clockwise seen from outside (Godot's front
faces), UVs as the sewing pattern in metres, and stitches as pairs of points (NedoCloth3D.stitches:
the first point's vertex is sewn onto the second point). In metres, y up; the mannequin stands on
y = 0, its waist at y = 1.08.

  mannequin.json      a lathed dress form on a pole (a closed surface, for a ConcavePolygonShape3D):
                      its waist narrower than its hips, so a skirt's waistband rests there
  skirt_panels.json   a flared skirt as four flat trapezoid panels hanging 30 cm from the
                      mannequin's axis, apart; stitches sew each panel's side to the next one's
                      (upstream's "unseen stitching" case, with panels instead of a dress)
  flared_tube.json    the same skirt modelled carelessly in 3D as a straight tube (20 cm radius,
                      clear of the form's hips), one UV seam, its UVs the flared pattern: with
                      rest_from_uv its waistband closes onto the form's waist and it hangs flared;
                      without, it stays a tube too wide to stay on
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "project" / "rigs" / "assets" / "garments"

# Mannequin profile: (height, radius) from the base up: a stand, a pole, then the dress form from
# below its hips to its neck.
PROFILE = [
    (0.01, 0.16),
    (0.04, 0.16),
    (0.06, 0.03),
    (0.70, 0.03),
    (0.74, 0.12),
    (0.78, 0.165),
    (0.88, 0.18),
    (0.96, 0.17),
    (1.03, 0.14),
    (1.08, 0.12),
    (1.14, 0.122),
    (1.24, 0.14),
    (1.34, 0.152),
    (1.42, 0.16),
    (1.47, 0.10),
    (1.52, 0.055),
    (1.58, 0.05),
]
WAIST_Y = 1.10  # the skirt's waistband starts here
SKIRT_LENGTH = 0.5
WAIST_RADIUS = 0.125  # the sewn waistband's radius (just over the form's waist, well under its hips)
HEM_RADIUS = 0.30  # the sewn hem's radius when flared out
PANEL_DISTANCE = 0.30  # the flat panels' distance from the axis
PANEL_ROWS = 21
PANEL_COLUMNS = 11
TUBE_COLUMNS = 40
TUBE_ROWS = 21
TUBE_RADIUS = 0.20  # the tube as modelled: clear of the dress form's hips (18 cm), as a garment must start


def wind_outward(points: np.ndarray, triangles: list[tuple[int, int, int]], outward) -> list[list[int]]:
    """Each triangle wound clockwise seen from outside (its right-hand normal pointing inward);
    `outward(centre)` gives the outward direction at a triangle's centre."""
    out = []
    for a, b, c in triangles:
        normal = np.cross(points[b] - points[a], points[c] - points[a])
        centre = (points[a] + points[b] + points[c]) / 3.0
        out.append([a, c, b] if np.dot(normal, outward(centre)) > 0.0 else [a, b, c])
    return out


def radial(centre: np.ndarray) -> np.ndarray:
    return np.array([centre[0], 0.0, centre[2]])


def grid_triangles(rows: int, columns: int, base: int = 0) -> list[tuple[int, int, int]]:
    """Quads of a rows x columns vertex grid (row-major) split along alternating diagonals."""
    out = []
    for r in range(rows - 1):
        for c in range(columns - 1):
            a = base + r * columns + c
            b, d = a + 1, a + columns
            e = d + 1
            out += [(a, d, b), (b, d, e)] if (r + c) % 2 == 0 else [(a, d, e), (a, e, b)]
    return out


def mannequin() -> dict:
    segments = 48
    vertices = [[0.0, PROFILE[0][0], 0.0]]  # bottom pole
    for y, r in PROFILE:
        for s in range(segments):
            a = 2.0 * math.pi * s / segments
            vertices.append([r * math.cos(a), y, r * math.sin(a)])
    vertices.append([0.0, PROFILE[-1][0] + 0.03, 0.0])  # top pole
    top = len(vertices) - 1
    triangles = []
    for s in range(segments):
        t = (s + 1) % segments
        triangles.append((0, 1 + s, 1 + t))
        for ring in range(len(PROFILE) - 1):
            a, b = 1 + ring * segments + s, 1 + ring * segments + t
            c, d = a + segments, b + segments
            triangles += [(a, c, b), (b, c, d)]
        last = 1 + (len(PROFILE) - 1) * segments
        triangles.append((last + s, top, last + t))
    points = np.array(vertices)
    low, high = PROFILE[0][0] + 0.05, PROFILE[-1][0] - 0.02

    def outward(centre):
        # From the nearest point of the axis between the caps: down at the bottom cap, up and out
        # at the top one, outward from the axis elsewhere.
        return centre - np.array([0.0, min(max(centre[1], low), high), 0.0])

    return {
        "vertices": vertices,
        "uvs": [[0.0, 0.0]] * len(vertices),
        "triangles": wind_outward(points, triangles, outward),
    }


def panel_half_width(v: float, top: float, bottom: float) -> float:
    return top + (bottom - top) * v / SKIRT_LENGTH


def skirt_panels() -> dict:
    """Four trapezoids: a waist of 2 pi WAIST_RADIUS and a hem of 2 pi HEM_RADIUS when sewn."""
    top = 2.0 * math.pi * WAIST_RADIUS / 8.0
    bottom = 2.0 * math.pi * HEM_RADIUS / 8.0
    vertices, uvs, triangles = [], [], []
    edges = []  # per panel: (left column positions, right column positions), top to bottom
    for k in range(4):
        theta = 0.5 * math.pi * k
        normal = np.array([math.cos(theta), 0.0, math.sin(theta)])
        tangent = np.array([-math.sin(theta), 0.0, math.cos(theta)])
        base = len(vertices)
        left, right = [], []
        for r in range(PANEL_ROWS):
            v = SKIRT_LENGTH * r / (PANEL_ROWS - 1)
            half = panel_half_width(v, top, bottom)
            for c in range(PANEL_COLUMNS):
                u = half * (2.0 * c / (PANEL_COLUMNS - 1) - 1.0)
                p = PANEL_DISTANCE * normal + u * tangent + np.array([0.0, WAIST_Y - v, 0.0])
                vertices.append(p.tolist())
                uvs.append([u + 0.6 * k, v])  # panels side by side in the pattern
                if c == 0:
                    left.append(p)
                if c == PANEL_COLUMNS - 1:
                    right.append(p)
        triangles += grid_triangles(PANEL_ROWS, PANEL_COLUMNS, base)
        edges.append((left, right))
    stitches = []
    for k in range(4):
        right = edges[k][1]
        left = edges[(k + 1) % 4][0]
        for a, b in zip(right, left, strict=True):
            stitches += [a.tolist(), b.tolist()]
    points = np.array(vertices)
    return {
        "vertices": vertices,
        "uvs": uvs,
        "triangles": wind_outward(points, triangles, radial),
        "stitches": stitches,
    }


def flared_tube() -> dict:
    """A straight tube of the waist's radius whose UVs are the flared skirt's pattern (a cone
    unrolled: an annular sector), cut open along one seam."""
    waist = 2.0 * math.pi * WAIST_RADIUS
    hem = 2.0 * math.pi * HEM_RADIUS
    angle = (hem - waist) / SKIRT_LENGTH
    inner = waist / angle
    vertices, uvs = [], []
    for r in range(TUBE_ROWS):
        v = SKIRT_LENGTH * r / (TUBE_ROWS - 1)
        radius = inner + v
        for c in range(TUBE_COLUMNS + 1):  # the last column repeats the first (the UV seam)
            a = 2.0 * math.pi * c / TUBE_COLUMNS
            vertices.append([TUBE_RADIUS * math.cos(a), WAIST_Y - v, TUBE_RADIUS * math.sin(a)])
            sector = angle * (c / TUBE_COLUMNS - 0.5)
            uvs.append([radius * math.sin(sector) + 1.0, radius * math.cos(sector)])
    # Rows of TUBE_COLUMNS + 1 vertices; the seam column's positions equal the first column's.
    for r in range(TUBE_ROWS):
        first = r * (TUBE_COLUMNS + 1)
        vertices[first + TUBE_COLUMNS] = list(vertices[first])
    points = np.array(vertices)
    triangles = grid_triangles(TUBE_ROWS, TUBE_COLUMNS + 1)
    return {"vertices": vertices, "uvs": uvs, "triangles": wind_outward(points, triangles, radial), "stitches": []}


def write(name: str, data: dict) -> None:
    def rounded(rows):
        return [[round(float(x), 6) for x in row] for row in rows]

    data = {
        "vertices": rounded(data["vertices"]),
        "uvs": rounded(data["uvs"]),
        "triangles": [[int(i) for i in t] for t in data["triangles"]],
        "stitches": rounded(data.get("stitches", [])),
    }
    path = OUT / name
    path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{path.relative_to(OUT.parents[3])}: {len(data['vertices'])} vertices, {len(data['triangles'])} triangles")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write("mannequin.json", mannequin())
    write("skirt_panels.json", skirt_panels())
    write("flared_tube.json", flared_tube())


if __name__ == "__main__":
    main()
