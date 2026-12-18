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


def all_candidate_pairs(faces: np.ndarray, edges: np.ndarray, vertex_count: int):
    """Every VT pair (v not in f) and every EE pair (a < b, no shared vertex)."""
    vt = [(v, f) for v in range(vertex_count) for f in range(len(faces)) if v not in faces[f]]
    ee = [
        (a, b)
        for a in range(len(edges))
        for b in range(a + 1, len(edges))
        if not set(edges[a].tolist()) & set(edges[b].tolist())
    ]
    return np.array(vt, np.int32), np.array(ee, np.int32)


def make_contact_fixture(out_dir: Path) -> None:
    """Sheet folded over itself; cloth contact gradient/energy over every candidate pair."""
    wp.init()
    kernels = upstream.module("energy.kernels")
    rest, faces = grid_mesh(9, 7, curve=0.0)
    model, _ = build_cloth_model(rest, faces)
    rng = np.random.default_rng(7)
    rest_np = model.rest.numpy()
    x = rest_np.copy()
    right = x[:, 0] > 0.0
    x[right, 0] = -x[right, 0] + 0.02  # fold the right half back over the left half...
    x[right, 1] = 0.012  # ...one layer up
    x[right, 2] += 0.01
    x += rng.normal(0, 0.002, x.shape).astype(np.float32)
    current = x - rng.normal(0, 0.003, x.shape).astype(np.float32)

    faces_np, edges_np = model.faces.numpy(), model.edges.numpy()
    vt, ee = all_candidate_pairs(faces_np, edges_np, len(x))
    radius, stiffness, friction, cloth_friction, edge_eps = 0.03, 500.0, 0.6, 0.3, 1e-5
    phys = model.config
    epsilon = phys.friction_eps * phys.dt

    x_wp, current_wp = _wp(x, wp.vec3), _wp(current, wp.vec3)
    faces_wp, edges_wp = _wp(faces_np.astype(np.int32), wp.int32), _wp(edges_np.astype(np.int32), wp.int32)
    face_spheres = wp.zeros(len(faces_np), dtype=wp.vec4, device=DEVICE)
    edge_spheres = wp.zeros(len(edges_np), dtype=wp.vec4, device=DEVICE)
    wp.launch(
        kernels.build_primitive_spheres,
        max(len(faces_np), len(edges_np)),
        device=DEVICE,
        inputs=[x_wp, faces_wp, edges_wp, face_spheres, edge_spheres],
    )
    gradient = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
    no_counts = _wp(np.zeros(0, np.int32), wp.int32)
    vt_v, vt_f = _wp(vt[:, 0].copy(), wp.int32), _wp(vt[:, 1].copy(), wp.int32)
    ee_a, ee_b = _wp(ee[:, 0].copy(), wp.int32), _wp(ee[:, 1].copy(), wp.int32)
    wp.launch(
        kernels.cloth_vt_gradient,
        len(vt),
        device=DEVICE,
        inputs=[x_wp, current_wp, faces_wp, face_spheres, vt_v, vt_f, radius, stiffness, cloth_friction, epsilon]
        + [no_counts, len(vt), gradient],
    )
    wp.launch(
        kernels.cloth_ee_gradient,
        len(ee),
        device=DEVICE,
        inputs=[x_wp, current_wp, edges_wp, edge_spheres, ee_a, ee_b, radius, stiffness, cloth_friction, epsilon]
        + [edge_eps, no_counts, len(ee), gradient],
    )

    bins = max(len(x), len(faces_np), len(model.bending_indices), len(vt) + len(ee))
    traj = kernels.EnergyTrajectory()
    traj.count = bins
    traj.gravity, traj.dt, traj.epsilon = phys.gravity, phys.dt, epsilon
    traj.body_radius, traj.cloth_radius, traj.edge_epsilon = phys.body_contact_radius, radius, edge_eps
    traj.x, traj.inertial, traj.current = x_wp, x_wp, current_wp
    traj.mass, traj.faces, traj.dm, traj.area = (
        _wp(model.vertex_mass),
        faces_wp,
        _wp(model.dm_inverse),
        _wp(model.face_area),
    )
    traj.hinges, traj.bending_weight, traj.edges = (
        _wp(model.bending_indices.int(), wp.int32),
        _wp(model.bending_weight),
        edges_wp,
    )
    traj.vertices, traj.face_ids, traj.first_edges, traj.second_edges = vt_v, vt_f, ee_a, ee_b
    empty_planes = _wp(np.zeros((0, 0, 3), np.float32), wp.vec3)
    traj.points = traj.body_displacement = traj.normals = empty_planes
    traj.mu, traj.bulk, traj.slope = model.material.tri_ke, 30.0, 0.0
    traj.body_friction, traj.cloth_friction = friction, cloth_friction
    traj.body_k, traj.cloth_k = phys.body_contact_stiffness, stiffness
    values = wp.zeros((8, bins), dtype=float, device=DEVICE)
    traj.values = values
    wp.launch(kernels.physical_values, bins, inputs=[traj], device=DEVICE)
    terms = values.numpy().sum(axis=1)

    contact_gradient = gradient.numpy()
    active = int((np.linalg.norm(contact_gradient, axis=1) > 0).sum())
    assert active > 10, f"fixture has too few active contacts ({active})"
    nta.save(
        out_dir / "cloth_contact.nta",
        {
            "rest": model.rest,
            "faces": model.faces,
            "x": x,
            "current": current,
            "vt": vt,
            "ee": ee,
            "contact": [radius, stiffness, friction, cloth_friction, edge_eps, phys.dt, phys.friction_eps],
            "expected.contact_gradient": contact_gradient,
            "expected.cloth_terms": terms[6:8],
        },
    )


def folded_sheet(model, noise: float, seed: int) -> np.ndarray:
    """Right half of a flat grid folded back over the left half, 12 mm higher."""
    rng = np.random.default_rng(seed)
    x = model.rest.numpy().copy()
    right = x[:, 0] > 0.0
    x[right, 0] = -x[right, 0] + 0.02
    x[right, 1] = 0.012
    x[right, 2] += 0.01
    return x + rng.normal(0, noise, x.shape).astype(np.float32), right


def make_dat_fixtures(out_dir: Path) -> None:
    """Upstream DAT projection (all five kernels) on CPU for a folded sheet."""
    wp.init()
    dat = upstream.module("collision.dat")
    rest, faces = grid_mesh(9, 7, curve=0.0)
    model, _ = build_cloth_model(rest, faces)
    x, top = folded_sheet(model, 0.001, 11)
    faces_np, edges_np = model.faces.numpy(), model.edges.numpy()
    vt, ee = all_candidate_pairs(faces_np, edges_np, len(x))
    query_radius, gamma = 0.02, 0.85
    radius = gamma * query_radius * 0.5
    rng = np.random.default_rng(5)

    push = np.zeros_like(x)
    push[top, 1] = -0.03  # drive the top layer straight through the bottom one...
    push[~top, 1] = 0.005  # ...while the bottom rises
    push += rng.normal(0, 0.001, x.shape).astype(np.float32)
    cases = {"push": x + push, "random": x + rng.normal(0, 0.004, x.shape).astype(np.float32)}

    n, nf, ne = len(x), len(faces_np), len(edges_np)
    for name, proposed in cases.items():
        origin = _wp(x, wp.vec3)
        displacement = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
        vert_bounds = wp.zeros((n, 2), dtype=wp.vec3, device=DEVICE)
        fractions = wp.zeros(n, dtype=float, device=DEVICE)
        refresh = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        face_bounds = wp.zeros((nf, 2), dtype=wp.vec3, device=DEVICE)
        edge_bounds = wp.zeros((ne, 2), dtype=wp.vec3, device=DEVICE)
        faces_wp, edges_wp = _wp(faces_np.astype(np.int32), wp.int32), _wp(edges_np.astype(np.int32), wp.int32)
        no_counts = _wp(np.zeros(0, np.int32), wp.int32)
        positions = wp.zeros(n, dtype=wp.vec3, device=DEVICE)

        def launch(kernel, dim, inputs):
            wp.launch(kernel, dim, inputs=inputs, device=DEVICE)

        launch(dat._init_projection, n, [_wp(proposed, wp.vec3), origin, displacement, vert_bounds, fractions, refresh])
        launch(
            dat._build_prim_bounds, max(nf, ne), [origin, displacement, faces_wp, edges_wp, face_bounds, edge_bounds]
        )
        vt_v, vt_f = _wp(vt[:, 0].copy(), wp.int32), _wp(vt[:, 1].copy(), wp.int32)
        ee_a, ee_b = _wp(ee[:, 0].copy(), wp.int32), _wp(ee[:, 1].copy(), wp.int32)
        launch(
            dat._vt_truncate,
            len(vt),
            [
                origin,
                displacement,
                vert_bounds,
                face_bounds,
                faces_wp,
                vt_v,
                vt_f,
                no_counts,
                len(vt),
                gamma,
                fractions,
            ],
        )
        launch(
            dat._ee_truncate,
            len(ee),
            [origin, displacement, edge_bounds, edges_wp, ee_a, ee_b, no_counts, len(ee), gamma, fractions],
        )
        # Reference == current: the snapshot was just taken at x.
        launch(
            dat._apply_truncation,
            n,
            [_wp(x, wp.vec3), origin, displacement, fractions, radius, positions, radius * (1 - 1e-6), -1, refresh],
        )
        nta.save(
            out_dir / f"dat_{name}.nta",
            {
                "rest": model.rest,
                "faces": model.faces,
                "x": x,
                "proposed": proposed,
                "vt": vt,
                "ee": ee,
                "params": [query_radius, gamma],
                "expected.positions": positions.numpy(),
                "expected.fractions": fractions.numpy(),
                "expected.refresh": refresh.numpy(),
            },
        )


def make_step_fixtures(out_dir: Path) -> None:
    """Full solver steps (reference_step.ReferenceSolver) with an all-candidate-pairs detector."""
    import reference_step

    wp.init()
    network_module = upstream.module("nn.network")
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = raw["config"]["network"]
    net = network_module.LearnedOptimizer(cfg["width"], cfg["depth"], cfg["initial_scale"])
    net.load_state_dict(raw["network"])
    net.eval()

    rest, faces = grid_mesh(9, 7, curve=0.0)
    pinned = torch.zeros(len(rest), dtype=torch.bool)
    pinned[0] = True
    model, _ = build_cloth_model(rest, faces, pinned)
    x, top = folded_sheet(model, 0.001, 11)
    vt, ee = all_candidate_pairs(model.faces.numpy(), model.edges.numpy(), len(x))
    pairs = reference_step.Pairs(vt, ee)

    # Static ground plane at y = -4 mm (one contact plane per vertex, normal +y).
    ground_y = -0.004
    points = x[:, None, :].copy()
    points[:, 0, 1] = ground_y
    normals = np.zeros_like(points)
    normals[:, 0, 1] = 1.0
    body = (points, np.zeros_like(points), normals)

    velocity = np.zeros_like(x)
    velocity[top, 1] = -0.6  # squeeze the top layer onto the bottom one while falling
    velocity[~top, 1] = -0.3
    cases = {
        "adaptive": reference_step.StepConfig(iterations=5, initialization="adaptive", reuse_contacts=True),
        "inertial": reference_step.StepConfig(iterations=3, initialization="inertial", reuse_contacts=False),
    }
    steps = 6
    for name, config in cases.items():
        solver = reference_step.ReferenceSolver(model, net, lambda _p: pairs, config, body=body)
        state = {"positions": x.copy(), "velocity": velocity.copy()}
        trajectory = []
        # Full solver state before each step (for step-by-step "teacher-forced" comparison).
        pre = {key: [] for key in ("positions", "velocity", "previous_velocity", "g", "u", "log_scale", "snapshot")}
        for _ in range(steps):
            history = solver.history
            pre["positions"].append(state["positions"].copy())
            pre["velocity"].append(state["velocity"].copy())
            pre["previous_velocity"].append(state.get("previous_velocity", state["velocity"]).copy())
            pre["g"].append(np.zeros_like(x) if history is None else history.last_gradient[0].numpy())
            pre["u"].append(np.zeros_like(x) if history is None else history.last_update[0].numpy())
            pre["log_scale"].append(
                np.full(3, np.log(cfg["initial_scale"]), np.float32) if history is None else history.log_scale[0, 0]
            )
            pre["snapshot"].append(x.copy() if solver.snapshot is None else solver.snapshot[0].copy())
            solver.step(state, pin_targets=x[[0]])
            trajectory.append(state["positions"].copy())
        nta.save(
            out_dir / f"step_{name}.nta",
            {
                "rest": model.rest,
                "faces": model.faces,
                "pinned": model.pinned,
                "x": x,
                "velocity": velocity,
                "vt": vt,
                "ee": ee,
                "body.points": points,
                "body.displacement": body[1],
                "body.normals": normals,
                "config": [config.iterations, INIT_CODES[config.initialization], int(config.reuse_contacts)],
                "dat": [config.query_radius, config.gamma],
                "expected.positions": np.stack(trajectory),
                "expected.velocity": state["velocity"],
                "expected.log_scale": solver.history.log_scale[0, 0],
                **{f"pre.{key}": np.stack([np.asarray(v, np.float32) for v in values]) for key, values in pre.items()},
            },
        )


INIT_CODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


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


# ----------------------------------------------------------------------------------------------
# Volumetric (tet) fixtures
# ----------------------------------------------------------------------------------------------


def upstream_cuboid_tets():
    """Upstream examples/scenes.py _cuboid_tets, compiled on its own (the module imports trimesh
    and the scene loader, which the fixtures do not need)."""
    import ast

    source = (upstream.UPSTREAM_ROOT / "examples" / "scenes.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_cuboid_tets")
    namespace = {"np": np}
    exec(compile(ast.Module([function], []), "examples/scenes.py", "exec"), namespace)  # noqa: S102
    return namespace["_cuboid_tets"]


def build_tet_model(rest, tets, material_kwargs, tet_density=None, stiffness_scale=None):
    model_module = upstream.module("model")
    config_module = upstream.module("config")
    builder = model_module.TetModelBuilder(
        torch.from_numpy(rest), torch.from_numpy(tets), tet_density=tet_density, tet_stiffness_scale=stiffness_scale
    )
    material = config_module.TetMaterial(**material_kwargs)
    return builder.build(material, config_module.PhysicsConfig()), config_module, material


def make_tet_fixtures(out_dir: Path) -> None:
    """TetModelBuilder outputs and Stable Neo-Hookean energy / gradient on a Kuhn-split box."""
    wp.init()
    tet_module = upstream.module("energy.tet")
    cuboid = upstream_cuboid_tets()
    rest64, tets = cuboid(4, 2, 3, 0.025)
    rest = rest64.astype(np.float32)
    tets = tets.astype(np.int64)

    # Beam-like bands: alternating density and stiffness along x.
    band = (np.floor(rest64[tets].mean(1)[:, 0] / 0.025) % 2).astype(np.int64)
    density = torch.from_numpy(np.array([10.0, 1000.0], np.float32)[band])
    stiffness = torch.from_numpy(np.array([1.0, 100.0], np.float32)[band])

    nta.save(out_dir / "tet_box.nta", {"cells": [4, 2, 3], "cell_size": [0.025], "rest": rest, "tets": tets})

    rng = np.random.default_rng(7)
    for name, kwargs, overrides in (
        ("shift", {"young_modulus": 1e5, "poisson_ratio": 0.4, "lame_shift": True}, (None, None)),
        ("noshift", {"young_modulus": 1e4, "poisson_ratio": 0.3, "lame_shift": False}, (density, stiffness)),
    ):
        model, config_module, material = build_tet_model(rest, tets, kwargs, *overrides)
        mu, lam = material.lame
        weight = model.tet_volume if model.tet_stiffness_scale is None else model.tet_volume * model.tet_stiffness_scale

        current = rest + rng.normal(0, 0.001, rest.shape).astype(np.float32)
        inertial = current + rng.normal(0, 0.001, rest.shape).astype(np.float32)
        x = inertial + rng.normal(0, 0.003, rest.shape).astype(np.float32)
        # Push interior vertex (2, 1, 1) 1.6 cells along +x so the tets around it invert.
        interior = (2 * 3 + 1) * 4 + 1
        x[interior, 0] += np.float32(1.6 * 0.025)

        gradient, terms = evaluate_cloth_energy(model, config_module, x, inertial, current)
        x_wp = _wp(x, wp.vec3)
        tets_wp = _wp(model.tets.numpy().astype(np.int32), wp.int32)
        dm_wp = _wp(model.tet_dm_inverse.numpy(), wp.mat33)
        weight_wp = _wp(weight.numpy())
        values = wp.zeros(len(model.tets), dtype=float, device=DEVICE)
        wp.launch(
            tet_module._tet_energy, len(model.tets), [x_wp, tets_wp, dm_wp, weight_wp, mu, lam, values], device=DEVICE
        )
        tet_gradient = wp.array(gradient, dtype=wp.vec3, device=DEVICE)
        wp.launch(
            tet_module._tet_gradient,
            len(model.tets),
            [x_wp, tets_wp, dm_wp, weight_wp, mu, lam, tet_gradient],
            device=DEVICE,
        )
        nta.save(
            out_dir / f"tet_energy_{name}.nta",
            {
                "material": [kwargs["young_modulus"], kwargs["poisson_ratio"], float(kwargs["lame_shift"]), 1000.0],
                "density": density.numpy() if overrides[0] is not None else np.zeros(0, np.float32),
                "stiffness_scale": stiffness.numpy() if overrides[1] is not None else np.zeros(0, np.float32),
                "physics": [model.config.dt, model.config.gravity],
                "x": x,
                "inertial": inertial,
                "current": current,
                "expected.lame": [mu, lam],
                "expected.faces": model.faces,
                "expected.face_tet": model.face_tet_ids,
                "expected.edges": model.edges,
                "expected.graph_edges": model.graph_edges,
                "expected.tet_dm_inverse": model.tet_dm_inverse.reshape(-1, 9),
                "expected.tet_volume": model.tet_volume,
                "expected.tet_weight": weight,
                "expected.vertex_mass": model.vertex_mass,
                "expected.rest_edge_length": model.rest_edge_length,
                "expected.gradient": tet_gradient.numpy(),
                "expected.terms": terms,  # upstream's 8 cloth terms (stretching and bending are 0)
                "expected.tet_energy": [float(values.numpy().astype(np.float64).sum())],
            },
        )


def load_network():
    network_module = upstream.module("nn.network")
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = raw["config"]["network"]
    net = network_module.LearnedOptimizer(cfg["width"], cfg["depth"], cfg["initial_scale"])
    net.load_state_dict(raw["network"])
    return net.eval(), cfg


def run_reference_steps(solver, x, velocity, steps, pin_targets, initial_scale):
    """Steps a ReferenceSolver; returns the trajectory and the full state before each step."""
    state = {"positions": x.copy(), "velocity": velocity.copy()}
    trajectory = []
    pre = {key: [] for key in ("positions", "velocity", "previous_velocity", "g", "u", "log_scale", "snapshot")}
    for _ in range(steps):
        history = solver.history
        pre["positions"].append(state["positions"].copy())
        pre["velocity"].append(state["velocity"].copy())
        pre["previous_velocity"].append(state.get("previous_velocity", state["velocity"]).copy())
        pre["g"].append(np.zeros_like(x) if history is None else history.last_gradient[0].numpy())
        pre["u"].append(np.zeros_like(x) if history is None else history.last_update[0].numpy())
        pre["log_scale"].append(
            np.full(3, np.log(initial_scale), np.float32) if history is None else history.log_scale[0, 0]
        )
        pre["snapshot"].append(x.copy() if solver.snapshot is None else solver.snapshot[0].copy())
        solver.step(state, pin_targets=pin_targets)
        trajectory.append(state["positions"].copy())
    return state, trajectory, pre


def ulp_perturbed(x: np.ndarray, rng) -> np.ndarray:
    """Every coordinate moved by one float32 ulp in a random direction."""
    direction = np.where(rng.random(x.shape) < 0.5, -np.inf, np.inf).astype(np.float32)
    return np.nextafter(x.astype(np.float32), direction)


def step_sensitivity(make_solver, x, velocity, pre, trajectory, final, pin_targets, rng, samples=3):
    """How far the reference itself moves when its start positions move by one ulp: per step from
    the pre-step state (teacher-forced), per step of a free run, and for the final log scale; the
    largest over a few random perturbations. These scale the C++ tolerances, since stiff,
    unconverged scenes amplify rounding."""
    state_module = upstream.module("state")
    steps = len(trajectory)
    forced = np.zeros(steps, np.float32)
    free = np.zeros(steps, np.float32)
    log_scale = 0.0
    for _ in range(samples):
        for s in range(steps):
            solver = make_solver()
            solver.history = state_module.History(
                torch.from_numpy(pre["g"][s])[None],
                torch.from_numpy(pre["u"][s])[None],
                torch.from_numpy(np.asarray(pre["log_scale"][s], np.float32))[None, None],
            )
            if solver.config.dat:
                solver.take_snapshot(np.asarray(pre["snapshot"][s], np.float32))
            state = {
                "positions": ulp_perturbed(pre["positions"][s], rng),
                "velocity": pre["velocity"][s].copy(),
                "previous_velocity": pre["previous_velocity"][s].copy(),
            }
            solver.step(state, pin_targets=pin_targets)
            forced[s] = max(forced[s], float(np.abs(state["positions"] - trajectory[s]).max()))
        solver = make_solver()
        _, perturbed, _ = run_reference_steps(solver, ulp_perturbed(x, rng), velocity, steps, pin_targets, 1e-4)
        for s in range(steps):
            free[s] = max(free[s], float(np.abs(perturbed[s] - trajectory[s]).max()))
        log_scale = max(log_scale, float(np.abs(solver.history.log_scale[0, 0].numpy() - final).max()))
    return forced, free, log_scale


def make_tet_step_fixtures(out_dir: Path) -> None:
    """Volumetric solver steps: upstream's two beam scenes (examples/scenes.py _layered_beam_scene
    with the beam-*-ratio configs, DAT off) and a tilted tet box dropped on the ground with DAT
    and an all-candidate surface pair set (the squishy-ball configuration)."""
    import reference_step

    wp.init()
    net, cfg = load_network()
    config_module = upstream.module("config")
    model_module = upstream.module("model")
    cuboid = upstream_cuboid_tets()

    def beam(vertical, band_young=None, band_densities=None, young=1e4):
        nx, ny, nz, cell, bands = 16, 2, 2, 0.025, 8
        rest_np, tets_np = cuboid(nx, ny, nz, cell)
        dist = rest_np[:, 0].copy()
        pin = dist < 1e-8
        tet_band = np.floor(dist[tets_np].mean(1) / (nx * cell / bands)).astype(np.int64) % 2
        if vertical:
            rest_np = rest_np[:, [1, 0, 2]].copy()
            rest_np[:, 1] *= -1.0
        density = None
        stiffness = None
        if band_densities is not None:
            density = torch.from_numpy(np.asarray(band_densities, np.float32)[tet_band])
        if band_young is not None:
            youngs = np.asarray(band_young, np.float64)
            stiffness = torch.from_numpy((youngs[tet_band] / young).astype(np.float32))
        material = {"density": 1000.0, "young_modulus": young, "poisson_ratio": 0.3, "lame_shift": False}
        physics = {"dt": 1 / 120, "gravity": 9.81, "damping_rate": 8.0}
        physics |= {"body_contact_stiffness": 0.0, "cloth_contact_stiffness": 0.0}
        return rest_np.astype(np.float32), tets_np.astype(np.int64), pin, material, physics, density, stiffness

    cases = {}
    rest, tets, pin, material, physics, density, stiffness = beam(False, band_young=[1e4, 1e6])
    cases["beam_stiffness"] = (rest, tets, pin, material, physics, density, stiffness, None, 12)
    rest, tets, pin, material, physics, density, stiffness = beam(True, band_densities=[10.0, 1000.0], young=1e5)
    cases["beam_mass"] = (rest, tets, pin, material, physics, density, stiffness, None, 12)

    # A 3 x 3 x 3-cell box (6 cm), tilted, falling at 0.5 m/s onto the ground at y = 0.
    rest64, box_tets = cuboid(3, 3, 3, 0.02)
    angle_x, angle_z = np.radians(20.0), np.radians(35.0)
    rx = np.array([[1, 0, 0], [0, np.cos(angle_x), -np.sin(angle_x)], [0, np.sin(angle_x), np.cos(angle_x)]])
    rz = np.array([[np.cos(angle_z), -np.sin(angle_z), 0], [np.sin(angle_z), np.cos(angle_z), 0], [0, 0, 1]])
    box = (rest64 - 0.03) @ (rz @ rx).T
    box[:, 1] += 0.003 - box[:, 1].min()
    material = {"density": 1000.0, "young_modulus": 1e5, "poisson_ratio": 0.4, "lame_shift": True}
    cases["tet_drop"] = (box.astype(np.float32), box_tets.astype(np.int64), None, material, {}, None, None, 0.0, 8)

    for name, (rest, tets, pin, material, physics, density, stiffness, ground_y, steps) in cases.items():
        pinned = None if pin is None else torch.from_numpy(pin)
        builder = model_module.TetModelBuilder(
            torch.from_numpy(rest),
            torch.from_numpy(tets),
            pinned=pinned,
            tet_density=density,
            tet_stiffness_scale=stiffness,
        )
        model = builder.build(config_module.TetMaterial(**material), config_module.PhysicsConfig(**physics))
        x = model.rest.numpy().copy()
        velocity = np.zeros_like(x)
        body = None
        if ground_y is not None:
            points = x[:, None, :].copy()
            points[:, 0, 1] = ground_y
            normals = np.zeros_like(points)
            normals[:, 0, 1] = 1.0
            body = (points, np.zeros_like(points), normals)
            velocity[:, 1] = -0.5
            surface = np.unique(model.faces.numpy())
            vt, ee = all_candidate_pairs(model.faces.numpy(), model.edges.numpy(), len(x))
            vt = vt[np.isin(vt[:, 0], surface)]
            pairs = reference_step.Pairs(vt, ee)
            config = reference_step.StepConfig(
                iterations=15, query_radius=0.005, gamma=0.85, initialization="adaptive", reuse_contacts=True
            )
        else:
            vt = ee = np.zeros((0, 2), np.int32)
            pairs = reference_step.Pairs(vt, ee)
            config = reference_step.StepConfig(iterations=15, initialization="adaptive", dat=False)

        def make_solver(model=model, pairs=pairs, config=config, body=body):
            return reference_step.ReferenceSolver(model, net, lambda _p: pairs, config, body=body)

        solver = make_solver()
        pin_targets = None if pin is None else x[pin]
        state, trajectory, pre = run_reference_steps(solver, x, velocity, steps, pin_targets, cfg["initial_scale"])
        final_log_scale = solver.history.log_scale[0, 0].numpy()
        forced, free, log_sensitivity = step_sensitivity(
            make_solver, x, velocity, pre, trajectory, final_log_scale, pin_targets, np.random.default_rng(5)
        )
        phys = model.config
        tensors = {
            "rest": rest,
            "tets": tets,
            "pinned": np.zeros(len(rest), np.int32) if pin is None else pin.astype(np.int32),
            "material": [
                material["young_modulus"],
                material["poisson_ratio"],
                float(material["lame_shift"]),
                material["density"],
            ],
            "density": np.zeros(0, np.float32) if density is None else density.numpy(),
            "stiffness_scale": np.zeros(0, np.float32) if stiffness is None else stiffness.numpy(),
            "physics": [
                phys.dt,
                phys.gravity,
                phys.damping_rate,
                phys.body_contact_stiffness,
                phys.cloth_contact_stiffness,
            ],
            "x": x,
            "velocity": velocity,
            "vt": vt,
            "ee": ee,
            "config": [
                config.iterations,
                INIT_CODES[config.initialization],
                int(config.reuse_contacts),
                int(config.dat),
            ],
            "dat": [config.query_radius, config.gamma],
            "expected.positions": np.stack(trajectory),
            "expected.velocity": state["velocity"],
            "expected.log_scale": final_log_scale,
            "sensitivity.forced": forced,
            "sensitivity.free": free,
            "sensitivity.log_scale": [log_sensitivity],
            **{f"pre.{key}": np.stack([np.asarray(v, np.float32) for v in values]) for key, values in pre.items()},
        }
        if body is not None:
            tensors["body.points"], tensors["body.displacement"], tensors["body.normals"] = body
        nta.save(out_dir / f"step_{name}.nta", tensors)
        print(f"step_{name}: 1-ulp sensitivity per step (forced) {np.array2string(forced, precision=2)}")
        print(f"step_{name}: 1-ulp sensitivity per step (free)   {np.array2string(free, precision=2)}")


def rigid_pose(angle: float, origin) -> np.ndarray:
    """Rotation about y by `angle` and a translation, as 12 floats: basis columns, then origin."""
    c, s = math.cos(angle), math.sin(angle)
    basis = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])  # rows of R
    return np.concatenate([basis[:, 0], basis[:, 1], basis[:, 2], np.asarray(origin, float)]).astype(np.float32)


def apply_pose(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    cols = pose[:9].reshape(3, 3)  # cols[k] = basis column k
    return (points @ cols + pose[9:]).astype(np.float32)


def make_mesh_contact_fixture(out_dir: Path) -> None:
    """Upstream BodyContactQuery on a two-part body (icosphere over a subdivided box, as the sphere
    scene): per-vertex contact planes for each part under a rigid motion between the two poses."""
    import trimesh

    body = module_body()
    sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.2)
    # 1 mm above the box: Godot shapes are triangle soups welded by position, so touching parts
    # would merge into one (upstream keeps them apart by topology).
    sphere.apply_translation([0.0, 0.201, 0.0])
    ground = trimesh.creation.box(extents=[1.2, 0.1, 1.2]).subdivide()
    ground.apply_translation([0.0, -0.05, 0.0])
    vertices = np.concatenate([sphere.vertices, ground.vertices]).astype(np.float32)
    faces = np.concatenate([sphere.faces, ground.faces + len(sphere.vertices)]).astype(np.int32)

    previous = rigid_pose(0.0, [0.0, 0.0, 0.0])
    current = rigid_pose(0.15, [0.01, 0.0, 0.02])
    rng = np.random.default_rng(11)
    candidates = rng.uniform([-0.5, -0.1, -0.5], [0.5, 0.5, 0.5], size=(400, 3)).astype(np.float32)
    # Inside the sphere, near its top, on the ground, just above the top; off the sphere's axis, where
    # several faces are equally close and the choice between them is arbitrary.
    special = np.array([[0.003, 0.2, 0.001], [0.013, 0.35, 0.024], [0.3, 0.001, 0.1], [0.002, 0.41, 0.001]], np.float32)
    candidates = np.concatenate([candidates, special])

    query = body.BodyContactQuery(torch.as_tensor(faces, dtype=torch.long))
    # The bounds update launches on a CUDA stream; query() does not cull, so it is skipped on CPU.
    refit = query.refit
    query.refit = lambda points, merged=True, update_bounds=True: refit(points, merged=merged, update_bounds=False)
    contact = query.query(
        torch.as_tensor(candidates),
        torch.as_tensor(apply_pose(current, vertices)),
        torch.as_tensor(apply_pose(previous, vertices)),
    )
    parts = contact.collision_points.shape[1]
    nta.save(
        out_dir / "mesh_contact.nta",
        {
            "body.vertices": vertices,
            "body.faces": faces,
            "pose.previous": previous,
            "pose.current": current,
            "candidates": candidates,
            "parts": [float(parts)],
            "expected.points": contact.collision_points.numpy().reshape(-1, 3),
            "expected.displacement": contact.collision_displacement.numpy().reshape(-1, 3),
            "expected.normals": contact.collision_normals.numpy().reshape(-1, 3),
        },
    )


def module_body():
    return upstream.module("collision.body")


def make_body_dat_fixture(out_dir: Path) -> None:
    """Steps of a sheet falling onto a static box whose triangles take part in DAT (upstream BodyDAT
    with JointBody; the body never moves, so its DAT copy and contact planes are exact)."""
    import reference_step
    import trimesh

    wp.init()
    body_module = module_body()
    topology = upstream.module("collision.topology")
    network_module = upstream.module("nn.network")
    raw = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = raw["config"]["network"]
    net = network_module.LearnedOptimizer(cfg["width"], cfg["depth"], cfg["initial_scale"])
    net.load_state_dict(raw["network"])
    net.eval()

    rest, faces = grid_mesh(9, 7, curve=0.0)
    model, _ = build_cloth_model(rest, faces)
    x = model.rest.numpy().copy()
    x[:, 1] = 0.006
    velocity = np.zeros_like(x)
    velocity[:, 1] = -0.5

    box = trimesh.creation.box(extents=[0.3, 0.02, 0.3]).subdivide()
    box.apply_translation([0.02, -0.01, 0.01])
    body_vertices = np.asarray(box.vertices, np.float32)
    body_faces = np.asarray(box.faces, np.int32)
    body_edges, _, _ = topology.mesh_topology(torch.as_tensor(body_faces, dtype=torch.long))
    body_edges = body_edges.numpy().astype(np.int32)

    n = len(x)
    ext_faces = np.concatenate([model.faces.numpy(), body_faces + n])
    ext_edges = np.concatenate([model.edges.numpy(), body_edges + n])
    vt, ee = all_candidate_pairs(ext_faces, ext_edges, n + len(body_vertices))
    nf, ne = len(model.faces), len(model.edges)
    vt = vt[(vt[:, 0] < n) | (vt[:, 1] < nf)]  # no body-body pairs
    ee = ee[ee[:, 0] < ne]
    pairs = reference_step.Pairs(vt, ee)

    query = body_module.BodyContactQuery(torch.as_tensor(body_faces, dtype=torch.long))
    refit = query.refit
    query.refit = lambda points, merged=True, update_bounds=True: refit(points, merged=merged, update_bounds=False)
    body_tensor = torch.as_tensor(body_vertices)

    def body_query(candidate):
        contact = query.query(torch.as_tensor(candidate), body_tensor, body_tensor)
        return (
            contact.collision_points.numpy(),
            contact.collision_displacement.numpy(),
            contact.collision_normals.numpy(),
        )

    config = reference_step.StepConfig(iterations=5, initialization="adaptive", reuse_contacts=True)

    def make_solver():
        return reference_step.ReferenceSolver(
            model,
            net,
            lambda _p: pairs,
            config,
            dat_body=(body_vertices, body_faces, body_edges),
            body_query=body_query,
        )

    steps = 8
    solver = make_solver()
    x_ext = solver.extend(x)
    pre_x = x_ext  # the first pre-step snapshot reference (no snapshot yet)
    _, trajectory, pre = run_reference_steps(solver, x, velocity, steps, None, cfg["initial_scale"])
    pre["snapshot"][0] = pre_x
    forced, free, _ = step_sensitivity(
        make_solver,
        x,
        velocity,
        pre,
        trajectory,
        solver.history.log_scale[0, 0].numpy(),
        None,
        np.random.default_rng(3),
    )
    nta.save(
        out_dir / "step_body_dat.nta",
        {
            "rest": model.rest,
            "faces": model.faces,
            "x": x,
            "velocity": velocity,
            "body.vertices": body_vertices,
            "body.faces": body_faces,
            "body.edges": body_edges,
            "vt": vt,
            "ee": ee,
            "config": [config.iterations, INIT_CODES[config.initialization], int(config.reuse_contacts)],
            "dat": [config.query_radius, config.gamma],
            "expected.positions": np.stack(trajectory),
            "sensitivity.forced": forced,
            "sensitivity.free": free,
            **{f"pre.{key}": np.stack([np.asarray(v, np.float32) for v in values]) for key, values in pre.items()},
        },
    )


def make_deforming_body_dat_fixture(out_dir: Path) -> None:
    """Steps of a sheet falling onto a box that rises and bulges (its vertices move separately, as a
    skinned collider's do) with its triangles in DAT: upstream BodyDAT with JointBody, the copy
    truncated vertex by vertex and its contact planes against the copy. Its centre rises 8 mm per
    step (2.4 m/s), faster than the sheet can get out of the way, so DAT holds parts of the copy back.
    Free-running only: the copy's state is not part of a SolverState."""
    import reference_step
    import trimesh

    wp.init()
    body_module = module_body()
    topology = upstream.module("collision.topology")
    net, cfg = load_network()

    rest, faces = grid_mesh(9, 7, curve=0.0)
    model, _ = build_cloth_model(rest, faces)
    x = model.rest.numpy().copy()
    x[:, 1] = 0.006
    velocity = np.zeros_like(x)
    velocity[:, 1] = -0.5

    box = trimesh.creation.box(extents=[0.3, 0.02, 0.3]).subdivide()
    box.apply_translation([0.02, -0.01, 0.01])
    body_vertices = np.asarray(box.vertices, np.float32)
    body_faces = np.asarray(box.faces, np.int32)
    body_edges, _, _ = topology.mesh_topology(torch.as_tensor(body_faces, dtype=torch.long))
    body_edges = body_edges.numpy().astype(np.int32)

    steps = 8
    local = body_vertices - np.array([0.02, 0.0, 0.01], np.float32)
    bulge = np.cos(np.pi * local[:, 0] / 0.3) * np.cos(np.pi * local[:, 2] / 0.3)
    rise = (0.002 + 0.006 * bulge).astype(np.float32)
    frames = np.stack(
        [body_vertices + np.outer(rise * s, [0.0, 1.0, 0.0]).astype(np.float32) for s in range(steps + 1)]
    )
    frames = frames.astype(np.float32)

    n = len(x)
    ext_faces = np.concatenate([model.faces.numpy(), body_faces + n])
    ext_edges = np.concatenate([model.edges.numpy(), body_edges + n])
    vt, ee = all_candidate_pairs(ext_faces, ext_edges, n + len(body_vertices))
    nf, ne = len(model.faces), len(model.edges)
    vt = vt[(vt[:, 0] < n) | (vt[:, 1] < nf)]  # no body-body pairs
    ee = ee[ee[:, 0] < ne]
    pairs = reference_step.Pairs(vt, ee)

    query = body_module.BodyContactQuery(torch.as_tensor(body_faces, dtype=torch.long))
    refit = query.refit
    query.refit = lambda points, merged=True, update_bounds=True: refit(points, merged=merged, update_bounds=False)

    def body_query(candidate, body_next, body_current):
        contact = query.query(torch.as_tensor(candidate), torch.as_tensor(body_next), torch.as_tensor(body_current))
        return (
            contact.collision_points.numpy(),
            contact.collision_displacement.numpy(),
            contact.collision_normals.numpy(),
        )

    config = reference_step.StepConfig(iterations=5, initialization="adaptive", reuse_contacts=True)

    def run(start):
        solver = reference_step.ReferenceSolver(
            model,
            net,
            lambda _p: pairs,
            config,
            dat_body=(frames[0], body_faces, body_edges),
            body_query=body_query,
        )
        state = {"positions": start.copy(), "velocity": velocity.copy()}
        cloth, copies = [], []
        for step in range(steps):
            solver.body_target = frames[step + 1]
            solver.step(state)
            cloth.append(state["positions"].copy())
            copies.append(solver.body_positions.copy())
        return cloth, copies

    trajectory, copies = run(x)
    rng = np.random.default_rng(5)
    free = np.zeros(steps, np.float32)
    for _ in range(3):
        perturbed, perturbed_copies = run(ulp_perturbed(x, rng))
        for step in range(steps):
            free[step] = max(
                free[step],
                float(np.abs(perturbed[step] - trajectory[step]).max()),
                float(np.abs(perturbed_copies[step] - copies[step]).max()),
            )
    held = [float(np.linalg.norm(c - f, axis=1).max()) for c, f in zip(copies, frames[1:], strict=True)]
    print(f"  deforming body DAT: copy behind its target by up to {max(held) * 1000:.2f} mm per step")
    nta.save(
        out_dir / "step_body_dat_deforming.nta",
        {
            "rest": model.rest,
            "faces": model.faces,
            "x": x,
            "velocity": velocity,
            "body.frames": frames,
            "body.faces": body_faces,
            "body.edges": body_edges,
            "vt": vt,
            "ee": ee,
            "config": [config.iterations, INIT_CODES[config.initialization], int(config.reuse_contacts)],
            "dat": [config.query_radius, config.gamma],
            "expected.positions": np.stack(trajectory),
            "expected.body": np.stack(copies),
            "sensitivity.free": free,
        },
    )


def make_attachment_fixture(out_dir: Path) -> None:
    """Upstream attachment_targets (nedo/scene.py): random surface triangles, barycentric points and
    offsets in the triangles' frames, and the targets upstream computes."""
    scene = upstream.module("scene")
    rng = np.random.default_rng(11)
    surface = rng.uniform(-0.3, 0.3, (40, 3)).astype(np.float32)
    corners = np.stack([rng.choice(len(surface), 3, replace=False) for _ in range(64)]).astype(np.int64)
    weights = rng.uniform(0.0, 1.0, (64, 3)).astype(np.float32)
    weights /= weights.sum(1, keepdims=True)
    offsets = rng.uniform(-0.02, 0.02, (64, 3)).astype(np.float32)
    expected = scene.attachment_targets(
        torch.as_tensor(surface), torch.as_tensor(corners), torch.as_tensor(weights), torch.as_tensor(offsets)
    )
    nta.save(
        out_dir / "attachment_targets.nta",
        {
            "surface": surface,
            "corners": corners.astype(np.int32),
            "barycentric": weights,
            "offsets": offsets,
            "expected": expected.numpy(),
        },
    )


def stitched_panels():
    """Two 5 x 4 panels side by side, 10 cm apart, and stitches from the first's right column to
    the second's left column: end-point stitches (ratio 0 and 1, one chaining three vertices into
    a group) and stitches inside edges."""
    rest_a, faces_a = grid_mesh(5, 4, size=0.3)
    rest = torch.cat((rest_a, rest_a + torch.tensor([0.4, 0.0, 0.0])))
    faces = torch.cat((faces_a, faces_a + len(rest_a)))
    b = len(rest_a)
    stitches = [
        (4, b + 0, b + 5),  # ratio 0: onto b + 0
        (9, b + 0, b + 5),  # ratio 1: onto b + 5
        (14, b + 5, b + 10),  # inside the edge (b + 5, b + 10)
        (19, b + 10, b + 15),  # inside the edge (b + 10, b + 15)
        (b + 1, 4, 3),  # ratio 0: chains b + 1 into the group of 4 and b + 0
        (b + 16, 18, 19),  # inside an edge of the first panel
    ]
    ratios = [0.0, 1.0, 0.5, 0.3, 0.0, 0.75]
    return rest, faces, np.array(stitches, np.int64), np.array(ratios, np.float32)


def make_stitch_fixture(out_dir: Path) -> None:
    """Upstream StitchEnergy (energy/stitch.py) on stitched panels moved at random, and upstream
    stitch_contact_filter_keys (collision/topology.py) for 1 and 2 rings."""
    wp.init()
    stitch = upstream.module("energy.stitch")
    topology = upstream.module("collision.topology")
    rest, faces, stitches, ratios = stitched_panels()
    model, _ = build_cloth_model(rest, faces)
    rng = np.random.default_rng(23)
    x = (model.rest.numpy() + rng.normal(0, 0.05, model.rest.shape)).astype(np.float32)
    # A few more stitches at random ratios for the energy only.
    extra = np.stack([rng.choice(len(x), 3, replace=False) for _ in range(12)]).astype(np.int64)
    energy_stitches = np.concatenate((stitches, extra))
    energy_ratios = np.concatenate((ratios, rng.uniform(0, 1, len(extra)).astype(np.float32)))
    stiffness = 100.0
    values = wp.zeros(2, dtype=float, device=DEVICE)
    gradient = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
    wp.launch(
        stitch._stitch_constraints,
        len(energy_stitches),
        device=DEVICE,
        inputs=[
            _wp(x, wp.vec3),
            wp.array(energy_stitches, dtype=wp.int64, device=DEVICE),
            _wp(energy_ratios),
            stiffness,
            wp.zeros(0, dtype=wp.int64, device=DEVICE),
            wp.zeros(0, dtype=wp.vec3, device=DEVICE),
            0.0,
            values,
            gradient,
        ],
    )
    filters = {}
    edge_count = len(model.edges)
    for rings in (1, 2):
        vt, ee = topology.stitch_contact_filter_keys(
            model.faces, model.edges, len(model.rest), rings, torch.as_tensor(stitches), torch.as_tensor(ratios)
        )
        a, b = (ee // edge_count).numpy(), (ee % edge_count).numpy()
        canonical = np.unique(np.minimum(a, b) * edge_count + np.maximum(a, b))
        filters[f"filter{rings}.vt"] = np.stack((vt.numpy() // 2**31, vt.numpy() % 2**31), 1)
        filters[f"filter{rings}.ee"] = np.stack((canonical // 2**31, canonical % 2**31), 1)
    nta.save(
        out_dir / "stitches.nta",
        {
            **filters,
            "rest": model.rest,
            "faces": model.faces,
            "stitches": stitches.astype(np.int32),
            "ratios": ratios,
            "energy.stitches": energy_stitches.astype(np.int32),
            "energy.ratios": energy_ratios,
            "energy.stiffness": [stiffness],
            "energy.x": x,
            "expected.value": values.numpy()[:1],
            "expected.gradient": gradient.numpy(),
        },
    )


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "tests" / "fixtures"
    torch.manual_seed(0)
    make_network_fixtures(out_dir)
    make_cloth_fixtures(out_dir)
    make_contact_fixture(out_dir)
    make_dat_fixtures(out_dir)
    make_step_fixtures(out_dir)
    make_tet_fixtures(out_dir)
    make_tet_step_fixtures(out_dir)
    make_mesh_contact_fixture(out_dir)
    make_body_dat_fixture(out_dir)
    make_deforming_body_dat_fixture(out_dir)
    make_attachment_fixture(out_dir)
    make_stitch_fixture(out_dir)
    for path in sorted(out_dir.glob("*.nta")):
        print(f"{path.relative_to(REPO_ROOT)}  {path.stat().st_size} bytes")


if __name__ == "__main__":
    main()
