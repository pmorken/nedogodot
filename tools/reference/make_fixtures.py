"""Generate golden fixtures for the C++ core from the upstream NeDO implementation (CPU).

Usage: python tools/reference/make_fixtures.py [out_dir]   (default: tests/fixtures)

Fixtures are .nta tensor archives (see nta.py). Everything is deterministic (fixed seeds).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import warp as wp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nta  # noqa: E402
import upstream  # noqa: E402
from upstream import CHECKPOINT, REPO_ROOT  # noqa: E402

wp.config.quiet = True
DEVICE = "cpu"


# ----------------------------------------------------------------------------------------------
# Meshes
# ----------------------------------------------------------------------------------------------


def grid_mesh(nx: int, nz: int, size: float = 0.5, curve: float = 0.0):
    """Regular grid in the XZ plane, alternating diagonals, optional Y curvature."""
    xs = np.linspace(-size / 2, size / 2, nx)
    zs = np.linspace(-size / 2, size / 2, nz)
    rest = np.array([(x, curve * (x * x + 0.5 * z * z), z) for z in zs for x in xs], dtype=np.float32)
    faces = []
    for j in range(nz - 1):
        for i in range(nx - 1):
            a, b = j * nx + i, j * nx + i + 1
            c, d = a + nx, b + nx
            if (i + j) % 2 == 0:
                faces += [(a, c, b), (b, c, d)]
            else:
                faces += [(a, c, d), (a, d, b)]
    return torch.from_numpy(rest), torch.tensor(faces, dtype=torch.long)


def mesh_graph(model, network_module):
    loops = torch.arange(len(model.rest)).expand(2, -1)
    graph_edges = model.edges if model.graph_edges is None else model.graph_edges
    edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
    return network_module.MeshGraph.build(edges, len(model.rest))


def build_cloth_model(rest, faces, pinned=None):
    model_module = upstream.module("model")
    config_module = upstream.module("config")
    builder = model_module.ModelBuilder(rest, faces, pinned=pinned)
    return builder.build(config_module.Material(), config_module.PhysicsConfig()), config_module


# ----------------------------------------------------------------------------------------------
# Network fixtures
# ----------------------------------------------------------------------------------------------


def make_network_fixtures(out_dir: Path) -> None:
    network_module = upstream.module("nn.network")
    state_module = upstream.module("state")
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = raw["config"]["network"]
    net = network_module.LearnedOptimizer(cfg["width"], cfg["depth"], cfg["initial_scale"])
    net.load_state_dict(raw["network"])
    net.eval()

    rest, faces = grid_mesh(9, 7, curve=0.3)
    pinned = torch.zeros(len(rest), dtype=torch.bool)
    pinned[[0, 8]] = True
    model, _ = build_cloth_model(rest, faces, pinned)
    graph = mesh_graph(model, network_module)
    vertices = len(rest)

    generator = torch.Generator().manual_seed(1234)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator) * scale

    cases = {
        "initial": state_module.History.zeros(rest[None], cfg["initial_scale"]),
        "warm": state_module.History(
            randn(1, vertices, 3, scale=0.5),
            randn(1, vertices, 3, scale=2e-4),
            torch.tensor([[[math.log(3e-4), math.log(1e-4), math.log(5e-4)]]]),
        ),
    }
    for name, history in cases.items():
        # Mix of scales so the RMS normalisation and soft clipping are exercised.
        gradient = randn(1, vertices, 3)
        gradient[0, 5] *= 40.0
        gradient[0, 11] *= 1e-3
        with torch.no_grad():
            features, raw_gradient = network_module.node_features(
                gradient=gradient, history=history, pinned=model.pinned
            )
            update, new_history = net(gradient=gradient, history=history, pinned=model.pinned, graph=graph)
        nta.save(
            out_dir / f"network_{name}.nta",
            {
                "neighbors": graph.neighbors,
                "row_ptr": graph.row_ptr,
                "pinned": model.pinned,
                "gradient": gradient[0],
                "history.last_gradient": history.last_gradient[0],
                "history.last_update": history.last_update[0],
                "history.log_scale": history.log_scale[0, 0],
                "expected.features": features[0],
                "expected.raw_gradient": raw_gradient[0],
                "expected.update": update[0],
                "expected.log_scale": new_history.log_scale[0, 0],
            },
        )


# ----------------------------------------------------------------------------------------------
# Cloth model + energy fixtures
# ----------------------------------------------------------------------------------------------


def _wp(array, dtype=None):
    array = np.ascontiguousarray(array.detach().cpu().numpy() if hasattr(array, "detach") else array)
    return wp.array(array, dtype=dtype, device=DEVICE) if dtype else wp.array(array, device=DEVICE)


def evaluate_cloth_energy(model, config_module, x, inertial, current, body=None):
    """Run upstream Warp kernels on CPU. Returns (gradient[V,3], per-term totals[8])."""
    kernels = upstream.module("energy.kernels")
    physical = upstream.module("energy.physical")
    material, phys = model.material, model.config
    bulk, slope = physical._stretching_coefficients(material)
    epsilon = phys.friction_eps * phys.dt

    if body is None:
        points = normals = displacement = _wp(np.zeros((0, 0, 3), np.float32), wp.vec3)
    else:
        points, displacement, normals = (_wp(b.astype(np.float32), wp.vec3) for b in body)

    faces = _wp(model.faces.int(), wp.int32)
    edges = _wp(model.edges.int(), wp.int32)
    hinges = _wp(model.bending_indices.int(), wp.int32)
    dm = _wp(model.dm_inverse)
    area = _wp(model.face_area)
    mass = _wp(model.vertex_mass)
    bending_weight = _wp(model.bending_weight)
    x_wp, inertial_wp, current_wp = (_wp(v, wp.vec3) for v in (x, inertial, current))

    gradient = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
    wp.launch(
        kernels.vertex_gradient,
        len(x),
        device=DEVICE,
        inputs=[
            x_wp,
            inertial_wp,
            current_wp,
            mass,
            phys.dt,
            phys.gravity,
            points,
            displacement,
            normals,
            phys.body_contact_radius,
            phys.body_contact_stiffness,
            material.friction,
            epsilon,
            gradient,
        ],
    )
    wp.launch(
        kernels.elasticity_gradient,
        max(len(model.faces), len(model.bending_indices)),
        device=DEVICE,
        inputs=[x_wp, faces, dm, area, hinges, bending_weight, material.tri_ke, bulk, slope, gradient],
    )

    bins = max(len(x), len(model.faces), len(model.bending_indices))
    traj = kernels.EnergyTrajectory()
    traj.count = bins
    traj.gravity, traj.dt, traj.epsilon = phys.gravity, phys.dt, epsilon
    traj.body_radius, traj.cloth_radius = phys.body_contact_radius, phys.cloth_contact_radius
    traj.edge_epsilon = 1e-5
    traj.x, traj.inertial, traj.current = x_wp, inertial_wp, current_wp
    traj.mass, traj.faces, traj.dm, traj.area = mass, faces, dm, area
    traj.hinges, traj.bending_weight, traj.edges = hinges, bending_weight, edges
    empty_i = _wp(np.zeros(0, np.int32), wp.int32)
    traj.vertices = traj.face_ids = traj.first_edges = traj.second_edges = empty_i
    traj.points, traj.body_displacement, traj.normals = points, displacement, normals
    traj.mu, traj.bulk, traj.slope = material.tri_ke, bulk, slope
    traj.body_friction = traj.cloth_friction = material.friction
    traj.body_k, traj.cloth_k = phys.body_contact_stiffness, 0.0
    values = wp.zeros((8, bins), dtype=float, device=DEVICE)
    traj.values = values
    wp.launch(kernels.physical_values, bins, inputs=[traj], device=DEVICE)
    return gradient.numpy(), values.numpy().sum(axis=1)


def make_cloth_fixtures(out_dir: Path) -> None:
    wp.init()
    rest, faces = grid_mesh(8, 6, curve=0.4)
    pinned = torch.zeros(len(rest), dtype=torch.bool)
    pinned[[0, 7]] = True
    model, config_module = build_cloth_model(rest, faces, pinned)
    phys, material = model.config, model.material

    topology = upstream.module("collision.topology")
    filters = {}
    for rings in (1, 2, 3):
        vt, ee = topology.contact_filter_keys(model.faces, model.edges, len(model.rest), rings)
        edge_count = len(model.edges)
        a, b = (ee // edge_count).numpy(), (ee % edge_count).numpy()
        canonical = np.unique(np.minimum(a, b) * edge_count + np.maximum(a, b))
        # int64 keys are split into (high, low) int32 pairs for the archive.
        filters[f"filter{rings}.vt"] = np.stack((vt.numpy() // 2**31, vt.numpy() % 2**31), 1)
        filters[f"filter{rings}.ee"] = np.stack((canonical // 2**31, canonical % 2**31), 1)

    nta.save(
        out_dir / "cloth_model.nta",
        {
            **filters,
            "rest": model.rest,
            "faces": model.faces,
            "pinned": model.pinned,
            "material": [material.density, material.tri_ke, material.tri_ka, material.edge_ke, material.friction],
            "expected.edges": model.edges,
            "expected.bending_indices": model.bending_indices,
            "expected.dm_inverse": model.dm_inverse,
            "expected.face_area": model.face_area,
            "expected.vertex_mass": model.vertex_mass,
            "expected.bending_weight": model.bending_weight,
            "expected.rest_edge_length": model.rest_edge_length,
        },
    )

    rng = np.random.default_rng(42)
    rest_np = model.rest.numpy()
    vertices = len(rest_np)
    current = rest_np + rng.normal(0, 0.002, rest_np.shape).astype(np.float32)
    inertial = current + rng.normal(0, 0.003, rest_np.shape).astype(np.float32)
    x = inertial + rng.normal(0, 0.01, rest_np.shape).astype(np.float32)
    # Strongly compress the triangles around vertex 20 (x0.05 toward it) and fold vertex 21 over.
    # Exactly-degenerate triangles are NOT used here: their neighbours' gradients depend on
    # floating-point rounding noise (compiler dependent). The det < 1e-20 branch is covered by
    # analytic unit tests in tests/core/test_cloth.cpp instead.
    x_compressed = x.copy()
    center = x_compressed[20].copy()
    for v in (12, 13, 19, 21, 27, 28):
        x_compressed[v] = center + 0.05 * (x_compressed[v] - center)
    x_compressed[21] = center - (x_compressed[21] - center) + np.float32([0, 0.002, 0])

    # Two body contact planes per vertex; gaps straddle the contact radius.
    shapes = 2
    normals = rng.normal(0, 1, (vertices, shapes, 3))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    gaps = rng.uniform(-0.001, 0.004, (vertices, shapes, 1))
    points = x[:, None, :] - gaps * normals
    displacement = rng.normal(0, 2e-4, (vertices, shapes, 3))

    cases = {
        "free": (x, None),
        "compressed": (x_compressed, None),
        "body": (x, (points, displacement, normals)),
    }
    for name, (positions, body) in cases.items():
        gradient, terms = evaluate_cloth_energy(model, config_module, positions, inertial, current, body)
        tensors = {
            "x": positions,
            "inertial": inertial,
            "current": current,
            "physics": [
                phys.dt,
                phys.gravity,
                phys.body_contact_radius,
                phys.body_contact_stiffness,
                phys.friction_eps,
            ],
            "expected.gradient": gradient,
            "expected.terms": terms,
        }
        if body is not None:
            tensors["body.points"], tensors["body.displacement"], tensors["body.normals"] = body
        nta.save(out_dir / f"cloth_energy_{name}.nta", tensors)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "tests" / "fixtures"
    torch.manual_seed(0)
    make_network_fixtures(out_dir)
    make_cloth_fixtures(out_dir)
    for path in sorted(out_dir.glob("*.nta")):
        print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
