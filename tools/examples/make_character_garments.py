"""Write the garments of the Phase 5 character rig (project/rigs/assets/character), fitted to the
CC0 mannequin in its bind pose (a T-pose), as shaped by shape_character.py (mannequin_f.glb; the
original from trim_character.py).

Usage: python tools/examples/make_character_garments.py

Same JSON as make_garments.py (vertices, uvs, triangles wound clockwise from outside, stitches),
plus "attached": one 0/1 per vertex, the vertices to attach to the body (NedoGarment.mesh paints
them green, the colour NedoDeformable3D.attach_to takes by default).

  dress.json    a strapless dress: a close bodice from below the armpits (its top band attached
                at the front and back, free under the arms) to the waist, then a skirt flaring
                out to a hem at mid-thigh
  vest.json     a short vest over it, open at the front and at the sides (the armholes reach its
                hem): two fronts and a back joined over the shoulders by straps and a collar round
                the base of the neck (attached)

The mannequin's upper arms come within 1.2 cm of its sides in the dance, so nothing may lie between
them for long: the dress fits close (6 mm), its band is free under the arms, and the vest has no
side panels (with them, or with sleeves, the arm pinched the cloth against the body and pushed
through it). In the jog the thighs rise to level and the heels kick up to the thighs: a skirt fitted
over the hips is caught in the hip crease, and a hem near the knee behind it, so the skirt flares
from the waist and ends at mid-thigh (Phase 8 chunk 2; fitted to the hips with its hem just above
the knees, the jog's crossings ran to thousands and the solver to a second a tick).

Each garment is a stack of rows round the body, each row a set of angular intervals (seen from
above, about the body's own centre at that height), neighbouring rows joined by triangles. A row's
distance from the centre at each angle is the body's (the farthest hit of a ray from the centre,
smoothed) dilated by the garment's gap in the plane of that angle and the height, so a sloping
surface such as the top of a shoulder is cleared by the gap too, not only a vertical one.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trim_character import COMPONENTS, accessor_bytes, read_glb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
CHARACTER = ROOT / "project" / "rigs" / "assets" / "character"
DTYPES = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}

EDGE = 0.016  # target edge length (metres)
PROFILE_BOTTOM = 0.46  # the body's profile rows from here up (the vest's depend on the grid)
ANGLES = 256  # rays per row for the body's profile
TORSO_HALF_WIDTH = 0.16  # body vertices nearer the middle than this give a row's centre

DRESS_TOP = 1.30  # under the bust and armpits (1.36, 1.38), where a lowered arm comes within 1-3 cm of the side
DRESS_FREE_SIDE = math.radians(70.0)  # the top band is attached except this far either side of the arms
# (50 degrees on the original figure; the shaped one's swinging upper arm caught the band behind it)
DRESS_FLARE = 1.06  # the skirt flares from here (the waist, 1.08)
DRESS_HEM = 0.74  # mid-thigh
DRESS_HEM_RADIUS = 0.30
DRESS_GAP = 0.006  # the upper arms come within 1.2 cm of the sides: room for the dress and contact radii

VEST_BOTTOM = 1.12  # above the waist (1.08)
VEST_SHOULDER = 1.535  # the armholes from the hem up to here (over the shoulder caps), then the straps
VEST_COLLAR = 1.58
ARM_X = 0.20  # the vest is fitted to the body without its arms (triangles beyond this, in the T-pose)
VEST_GAP = 0.025  # over the dress's 6 mm
VEST_FRONT = math.radians(20.0)  # the front opening's half angle
VEST_ARMHOLE = (math.radians(55.0), math.radians(135.0))  # the arm, seen from above (from the front)
# (to 125 degrees on the original figure; on the shaped one the arm swinging back caught the back panel)


def body() -> tuple[np.ndarray, np.ndarray]:
    """The mannequin's bind pose: vertices and triangles (both surfaces)."""
    gltf, binary = read_glb((CHARACTER / "mannequin_f.glb").read_bytes())

    def array(index: int) -> np.ndarray:
        accessor = gltf["accessors"][index]
        data = np.frombuffer(accessor_bytes(gltf, binary, accessor), DTYPES[accessor["componentType"]])
        return data.reshape(accessor["count"], COMPONENTS[accessor["type"]])

    points, triangles, count = [], [], 0
    for primitive in gltf["meshes"][0]["primitives"]:
        p = array(primitive["attributes"]["POSITION"]).astype(np.float64)
        points.append(p)
        triangles.append(array(primitive["indices"]).astype(np.int64).reshape(-1, 3) + count)
        count += len(p)
    return np.concatenate(points), np.concatenate(triangles)


def farthest_hits(origins: np.ndarray, directions: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Distance to each ray's farthest hit on the triangles (Moller-Trumbore), 0 for a miss."""
    v0 = corners[:, 0]
    e1, e2 = corners[:, 1] - v0, corners[:, 2] - v0
    out = np.zeros(len(origins))
    for s in range(0, len(origins), 64):
        o, d = origins[s : s + 64, None, :], directions[s : s + 64, None, :]
        p = np.cross(d, e2[None])
        det = np.einsum("rtk,tk->rt", p, e1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = o - v0[None]
        u = np.einsum("rtk,rtk->rt", tv, p) * inv
        q = np.cross(tv, e1[None])
        v = np.einsum("rk,rtk->rt", directions[s : s + 64], q) * inv
        t = np.einsum("rtk,tk->rt", q, e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        out[s : s + 64] = np.where(hit, t, 0.0).max(axis=1)
    return out


class Profile:
    """The body seen from above at heights `ys`: per height a centre (x 0, z the torso's middle)
    and the farthest body surface at ANGLES angles about it (angle 0 towards +z, the front, then
    towards +x)."""

    def __init__(self, points: np.ndarray, triangles: np.ndarray, ys: np.ndarray) -> None:
        self.ys = ys
        corners = points[triangles]
        angles = 2.0 * math.pi * np.arange(ANGLES) / ANGLES
        self.directions = np.stack([np.sin(angles), np.zeros(ANGLES), np.cos(angles)], axis=1)
        torso = points[np.abs(points[:, 0]) < TORSO_HALF_WIDTH]
        self.centres = np.zeros(len(ys))
        self.radii = np.zeros((len(ys), ANGLES))
        for i, y in enumerate(ys):
            width = 0.02
            band = torso[np.abs(torso[:, 1] - y) < width]
            while len(band) == 0:  # long smooth segments have few vertices
                width *= 2.0
                band = torso[np.abs(torso[:, 1] - y) < width]
            self.centres[i] = 0.5 * (band[:, 2].min() + band[:, 2].max())
        self.centres = np.convolve(np.pad(self.centres, 3, mode="edge"), np.ones(7) / 7, mode="valid")
        low, high = corners[:, :, 1].min(axis=1), corners[:, :, 1].max(axis=1)
        for i, y in enumerate(ys):
            origins = np.tile([0.0, y, self.centres[i]], (ANGLES, 1))
            crossing = corners[(low <= y) & (high >= y)]  # the only triangles a level ray can hit
            self.radii[i] = farthest_hits(origins, self.directions, crossing)

    def dilated(self, gap: float, limit: float) -> np.ndarray:
        """Radii of a surface `gap` clear of the body (rays beyond `limit` count as `limit`: an arm
        seen past the torso), widened by an angle either side and smoothed round each row."""
        radii = np.minimum(self.radii, limit)
        radii = np.maximum.reduce([np.roll(radii, k, axis=1) for k in (-2, -1, 0, 1, 2)])
        step = self.ys[1] - self.ys[0]
        reach = int(math.ceil(gap / step))
        out = np.zeros_like(radii)
        for i in range(len(self.ys)):
            best = radii[i] + gap
            for k in range(-reach, reach + 1):
                j = i + k
                dy = abs(k) * step
                if 0 <= j < len(self.ys) and dy < gap:
                    best = np.maximum(best, radii[j] + math.sqrt(gap * gap - dy * dy))
            out[i] = best
        kernel = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0
        for _ in range(3):
            out = sum(w * np.roll(out, k, axis=1) for w, k in zip(kernel, (-2, -1, 0, 1, 2), strict=True))
        return out

    def row_index(self, y: float) -> int:
        return int(np.argmin(np.abs(self.ys - y)))


def ring_point(radii: np.ndarray, centre: float, y: float, angle: float) -> np.ndarray:
    """The point at `angle` of a row with `radii` (interpolated between rays)."""
    f = (angle % (2.0 * math.pi)) / (2.0 * math.pi) * ANGLES
    i = int(math.floor(f)) % ANGLES
    t = f - math.floor(f)
    r = (1.0 - t) * radii[i] + t * radii[(i + 1) % ANGLES]
    return np.array([r * math.sin(angle), y, centre + r * math.cos(angle)])


def interval_angles(radii: np.ndarray, centre: float, y: float, start: float, end: float, closed: bool) -> list[float]:
    """Angles from `start` to `end` spaced about EDGE apart along the row (both ends included,
    unless closed: then `end` is `start` a turn on and left out)."""
    dense = np.linspace(start, end, 400)
    pts = np.array([ring_point(radii, centre, y, a) for a in dense])
    lengths = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    count = max(1, round(lengths[-1] / EDGE))
    targets = np.linspace(0.0, lengths[-1], count + 1)
    angles = list(np.interp(targets, lengths, dense))
    return angles[:-1] if closed else angles


class Garment:
    """Rows of points; each row a list of intervals (start angle, end angle, closed) with their
    points' indices and angles."""

    def __init__(self) -> None:
        self.vertices: list[np.ndarray] = []
        self.uvs: list[list[float]] = []
        self.attached: list[int] = []
        self.triangles: list[tuple[int, int, int]] = []
        self.rows: list[list[tuple[float, float, bool, list[int], list[float]]]] = []

    def add_row(self, radii, centre, y, intervals, attached=False, breaks=()) -> None:
        """A row over `intervals`; an open interval also has points at the `breaks` inside it (the
        ends of a neighbouring row's intervals)."""
        row = []
        for start, end, closed in intervals:
            if closed:
                angles = interval_angles(radii, centre, y, start, end, closed)
            else:
                cuts = [start] + sorted(b for b in breaks if start + 1e-6 < b < end - 1e-6) + [end]
                angles = []
                for s, e in zip(cuts[:-1], cuts[1:], strict=True):
                    angles += interval_angles(radii, centre, y, s, e, False)[(1 if angles else 0) :]
            indices = []
            for a in angles:
                indices.append(len(self.vertices))
                p = ring_point(radii, centre, y, a)
                self.vertices.append(p)
                self.uvs.append([a * 0.15, -y])  # for a texture only (the rest is the 3D shape)
                self.attached.append(1 if (attached(a) if callable(attached) else attached) else 0)
            row.append((start, end, closed, indices, angles))
        if self.rows:
            self.join(self.rows[-1], row)
        self.rows.append(row)

    def join(self, lower, upper) -> None:
        """Triangles between two rows, over each pair of overlapping intervals."""
        for ls, le, lc, li, la in lower:
            for us, ue, uc, ui, ua in upper:
                if lc and uc:
                    self.zip(li, la, ui, ua, closed=True)
                    continue
                start, end = max(ls, us), min(le, ue)
                if lc:  # a closed row below an open one: the open interval's span of it
                    start, end = us, ue
                if uc:
                    start, end = ls, le
                if end - start < 1e-9:
                    continue
                a = [(i, x) for i, x in zip(li, self.unwrap(la, start), strict=True) if start - 1e-6 <= x <= end + 1e-6]
                b = [(i, x) for i, x in zip(ui, self.unwrap(ua, start), strict=True) if start - 1e-6 <= x <= end + 1e-6]
                a.sort(key=lambda e: e[1])
                b.sort(key=lambda e: e[1])
                self.zip([e[0] for e in a], [e[1] for e in a], [e[0] for e in b], [e[1] for e in b], closed=False)

    @staticmethod
    def unwrap(angles: list[float], start: float) -> list[float]:
        return [start + ((x - start + 1e-6) % (2.0 * math.pi)) - 1e-6 for x in angles]

    def zip(self, ai, aa, bi, ba, closed: bool) -> None:
        """Triangulate between two rows of points ordered by angle, always advancing on the row
        whose next point comes first (closed: both are full turns starting near angle 0)."""
        if closed:
            ai, aa, bi, ba = ai + ai[:1], aa + [aa[0] + 2.0 * math.pi], bi + bi[:1], ba + [ba[0] + 2.0 * math.pi]
        i = j = 0
        while i < len(ai) - 1 or j < len(bi) - 1:
            if j == len(bi) - 1 or (i < len(ai) - 1 and aa[i + 1] <= ba[j + 1]):
                self.triangles.append((ai[i], ai[i + 1], bi[j]))
                i += 1
            else:
                self.triangles.append((ai[i], bi[j + 1], bi[j]))
                j += 1

    def data(self) -> dict:
        points = np.array(self.vertices)
        triangles = []
        for a, b, c in self.triangles:
            normal = np.cross(points[b] - points[a], points[c] - points[a])
            centre = (points[a] + points[b] + points[c]) / 3.0
            outward = np.array([centre[0], 0.0, centre[2] - 0.02])
            triangles.append([a, c, b] if np.dot(normal, outward) > 0.0 else [a, b, c])
        return {
            "vertices": points.tolist(),
            "uvs": self.uvs,
            "triangles": triangles,
            "stitches": [],
            "attached": self.attached,
        }


def rows_between(top: float, bottom: float) -> np.ndarray:
    count = max(1, round((top - bottom) / (EDGE * 0.87)))
    return np.linspace(top, bottom, count + 1)


def under_arm(angle: float) -> bool:
    """Seen from above, within DRESS_FREE_SIDE of either side (where the upper arms come down)."""
    return abs(abs(math.sin(angle)) - 1.0) < 1.0 - math.cos(DRESS_FREE_SIDE)


def dress(profile: Profile) -> dict:
    radii = profile.dilated(DRESS_GAP, 0.30)
    garment = Garment()
    flare_row = profile.row_index(DRESS_FLARE)
    full = [(0.0, 2.0 * math.pi, True)]
    for y in rows_between(DRESS_TOP, DRESS_HEM):
        i = profile.row_index(y)
        if y >= DRESS_FLARE:
            row, centre = radii[i], profile.centres[i]
        else:  # flaring from the waist's row to a round hem, never inside the hips or legs
            t = (DRESS_FLARE - y) / (DRESS_FLARE - DRESS_HEM)
            flare = (1.0 - t) * radii[flare_row] + t * DRESS_HEM_RADIUS
            row, centre = np.maximum(flare, radii[i]), profile.centres[flare_row]
        band = abs(y - DRESS_TOP) < 1e-9
        garment.add_row(row, centre, y, full, attached=lambda a, band=band: band and not under_arm(a))
    return garment.data()


def vest(profile: Profile) -> dict:
    radii = profile.dilated(VEST_GAP, 0.30)
    garment = Garment()
    left, right = VEST_FRONT, 2.0 * math.pi - VEST_FRONT
    a0, a1 = VEST_ARMHOLE
    yoke = [(left, right, False)]  # straps and collar: one piece from front edge to front edge
    panels = [(left, a0, False), (a1, 2.0 * math.pi - a1, False), (2.0 * math.pi - a0, right, False)]
    breaks = [a0, a1, 2.0 * math.pi - a1, 2.0 * math.pi - a0]
    for y in rows_between(VEST_COLLAR, VEST_BOTTOM)[::-1]:
        i = profile.row_index(y)
        intervals = panels if y < VEST_SHOULDER else yoke
        garment.add_row(radii[i], profile.centres[i], y, intervals, attached=abs(y - VEST_COLLAR) < 1e-9, breaks=breaks)
    return garment.data()


def write(name: str, data: dict) -> None:
    def rounded(rows):
        return [[round(float(x), 6) for x in row] for row in rows]

    out = {
        "vertices": rounded(data["vertices"]),
        "uvs": rounded(data["uvs"]),
        "triangles": [[int(i) for i in t] for t in data["triangles"]],
        "stitches": [],
        "attached": [int(a) for a in data["attached"]],
    }
    path = CHARACTER / name
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"{path.relative_to(ROOT)}: {len(out['vertices'])} vertices, {len(out['triangles'])} triangles")


def main() -> None:
    points, triangles = body()
    ys = np.arange(PROFILE_BOTTOM, VEST_COLLAR + 0.06, 0.004)
    write("dress.json", dress(Profile(points, triangles, ys)))
    centres = points[triangles].mean(axis=1)
    torso = triangles[np.abs(centres[:, 0]) < ARM_X]
    write("vest.json", vest(Profile(points, torso, ys)))


if __name__ == "__main__":
    main()
