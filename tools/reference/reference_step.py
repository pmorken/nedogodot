"""CPU reference of upstream ``Solver.step`` (non-CUDA-graph path, DAT enabled).

Upstream's Solver needs CUDA + Triton, so this module re-composes the same step from upstream
pieces that do run on CPU: the PyTorch network, the Warp energy kernels and the Warp DAT kernels.
The composition mirrors nedo/solver/solver.py (prepare / iterate / evaluate_update / accept /
finish) line by line. Contact detection is injected: callers pass a function returning the pair
set, so the C++ port can be compared on identical snapshots.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import upstream
import warp as wp

DEVICE = "cpu"
INIT_MODES = {"inertial": 0, "adaptive": 1, "gravity": 2}


def _wp(array, dtype=None):
    array = np.ascontiguousarray(array.detach().cpu().numpy() if hasattr(array, "detach") else array)
    return wp.array(array, dtype=dtype, device=DEVICE) if dtype else wp.array(array, device=DEVICE)


@dataclass
class Pairs:
    vt: np.ndarray  # (P, 2) int32 (vertex, face)
    ee: np.ndarray  # (Q, 2) int32 (edge_a, edge_b)


@dataclass
class StepConfig:
    iterations: int = 5
    query_radius: float = 0.02
    gamma: float = 0.85
    initialization: str = "adaptive"
    reuse_contacts: bool = True
    dat: bool = True  # False: upstream's DAT-less path (needs cloth contact stiffness 0)


class ReferenceSolver:
    def __init__(self, model, network, detect, config: StepConfig, body=None, dat_body=None, body_query=None):
        self.model = model
        self.network = network
        self.detect = detect  # positions(np) -> Pairs (over the extended mesh with a dat_body)
        self.config = config
        self.body = body  # (points, displacement, normals) each (V, S, 3), or None
        # A collider's triangles in DAT (upstream BodyDAT with JointBody): (vertices, faces, edges)
        # appended after the cloth's. Static: body_query(candidate) -> body planes, queried once per
        # step after the start projection (JointBody._contact while the body does not move).
        # Deforming (body_target set before each step, the body's vertices at its end): DAT moves a
        # copy of the body towards it, vertex by vertex, and body_query(candidate, copy, copy at the
        # step's start) is queried after the start projection and after every iteration in which
        # the copy moved (JointBody). Unlike JointBody, the copy also proposes its target in the
        # start projection (as the C++ solver, whose convergence gate may skip every iteration).
        self.dat_body = dat_body
        self.body_query = body_query
        self.body_positions = None if dat_body is None else np.asarray(dat_body[0], np.float32).copy()
        self.body_target = None
        self.frame_body = None  # the copy at the step's start (deforming)
        self.body_moved = False
        self.cross = None  # (VT, EE) cross pairs of the snapshot, with a dat_body
        self.kernels = upstream.module("energy.kernels")
        self.physical = upstream.module("energy.physical")
        self.dat = upstream.module("collision.dat")
        self.network_module = upstream.module("nn.network")
        self.state_module = upstream.module("state")
        self.tet = upstream.module("energy.tet") if model.tets is not None else None
        if not config.dat and model.config.cloth_contact_stiffness != 0.0:
            raise ValueError("the DAT-less reference path needs cloth_contact_stiffness = 0")
        loops = torch.arange(len(model.rest)).expand(2, -1)
        graph_edges = model.edges if model.graph_edges is None else model.graph_edges
        edges = torch.cat((graph_edges.T, graph_edges.T.flip(0), loops), dim=1)
        self.graph = self.network_module.MeshGraph.build(edges, len(model.rest))
        self.pin_indices = model.pinned.nonzero().flatten().numpy()
        self.faces = _wp(model.faces.numpy().astype(np.int32), wp.int32)
        self.edges = _wp(model.edges.numpy().astype(np.int32), wp.int32)
        self.dat_faces, self.dat_edges = self.faces, self.edges
        self.dat_face_count, self.dat_edge_count = len(model.faces), len(model.edges)
        if dat_body is not None:
            n = len(model.rest)
            body_vertices, body_faces, body_edges = dat_body
            faces = np.concatenate([model.faces.numpy(), body_faces + n]).astype(np.int32)
            edges = np.concatenate([model.edges.numpy(), body_edges + n]).astype(np.int32)
            self.dat_faces, self.dat_edges = _wp(faces, wp.int32), _wp(edges, wp.int32)
            self.dat_face_count, self.dat_edge_count = len(faces), len(edges)
        self.snapshot = None  # (reference positions, Pairs)
        self.history = None

    # -- energy ---------------------------------------------------------------------------------
    def gradient(self, x, inertial, current, pairs: Pairs):
        k, model = self.kernels, self.model
        phys, material = model.config, model.material
        bulk, slope = self.physical._stretching_coefficients(material)
        epsilon = phys.friction_eps * phys.dt
        if self.body is None:
            points = displacement = normals = _wp(np.zeros((0, 0, 3), np.float32), wp.vec3)
        else:
            points, displacement, normals = (_wp(b.astype(np.float32), wp.vec3) for b in self.body)
        x_wp, inertial_wp, current_wp = (_wp(v, wp.vec3) for v in (x, inertial, current))
        grad = wp.zeros(len(x), dtype=wp.vec3, device=DEVICE)
        wp.launch(
            k.vertex_gradient,
            len(x),
            device=DEVICE,
            inputs=[x_wp, inertial_wp, current_wp, _wp(model.vertex_mass), phys.dt, phys.gravity]
            + [points, displacement, normals, phys.body_contact_radius, phys.body_contact_stiffness]
            + [material.friction, epsilon, grad],
        )
        if model.tets is None:  # Energy.has_cloth_elasticity
            wp.launch(
                k.elasticity_gradient,
                max(len(model.faces), len(model.bending_indices)),
                device=DEVICE,
                inputs=[x_wp, self.faces, _wp(model.dm_inverse), _wp(model.face_area)]
                + [_wp(model.bending_indices.int(), wp.int32), _wp(model.bending_weight), material.tri_ke, bulk, slope]
                + [grad],
            )
        if phys.cloth_contact_stiffness != 0.0 and (len(pairs.vt) or len(pairs.ee)):
            face_spheres = wp.zeros(len(model.faces), dtype=wp.vec4, device=DEVICE)
            edge_spheres = wp.zeros(len(model.edges), dtype=wp.vec4, device=DEVICE)
            wp.launch(
                k.build_primitive_spheres,
                max(len(model.faces), len(model.edges)),
                device=DEVICE,
                inputs=[x_wp, self.faces, self.edges, face_spheres, edge_spheres],
            )
            no_counts = _wp(np.zeros(0, np.int32), wp.int32)
            friction = material.friction if material.cloth_friction is None else material.cloth_friction
            radius, stiffness = phys.cloth_contact_radius, phys.cloth_contact_stiffness
            if len(pairs.vt):
                v, f = _wp(pairs.vt[:, 0].copy(), wp.int32), _wp(pairs.vt[:, 1].copy(), wp.int32)
                wp.launch(
                    k.cloth_vt_gradient,
                    len(pairs.vt),
                    device=DEVICE,
                    inputs=[x_wp, current_wp, self.faces, face_spheres, v, f, radius, stiffness, friction, epsilon]
                    + [no_counts, len(pairs.vt), grad],
                )
            if len(pairs.ee):
                a, b = _wp(pairs.ee[:, 0].copy(), wp.int32), _wp(pairs.ee[:, 1].copy(), wp.int32)
                wp.launch(
                    k.cloth_ee_gradient,
                    len(pairs.ee),
                    device=DEVICE,
                    inputs=[x_wp, current_wp, self.edges, edge_spheres, a, b, radius, stiffness, friction, epsilon]
                    + [1e-5, no_counts, len(pairs.ee), grad],
                )
        if self.dat_body is not None and self.cross is not None:
            # JointBody._pressure: collider-vertex / cloth-face and cloth / collider edge pairs, with
            # the collider contact radius and stiffness (pair_contact_stiffness), after the base gradient.
            contact = upstream.module("energy.contact")
            vt, ee = self.cross
            wp.launch(
                contact._cross_contact_gradient,
                len(vt) + len(ee),
                device=DEVICE,
                inputs=[
                    _wp(self.extend(x), wp.vec3),
                    _wp(self.extend(current, self.frame_body), wp.vec3),
                    self.dat_faces,
                    self.dat_edges,
                ]
                + [_wp(vt[:, 0].copy(), wp.int32), _wp(vt[:, 1].copy(), wp.int32)]
                + [_wp(ee[:, 0].copy(), wp.int32), _wp(ee[:, 1].copy(), wp.int32), len(x)]
                + [phys.body_contact_radius, phys.body_contact_stiffness, material.friction, epsilon, 1e-5, grad],
            )
        if self.tet is not None:  # TetEnergy.gradient adds the tet term after the base gradient
            mu, lam = model.tet_material.lame
            weight = model.tet_volume
            if model.tet_stiffness_scale is not None:
                weight = weight * model.tet_stiffness_scale
            wp.launch(
                self.tet._tet_gradient,
                len(model.tets),
                device=DEVICE,
                inputs=[x_wp, _wp(model.tets.numpy().astype(np.int32), wp.int32), _wp(model.tet_dm_inverse, wp.mat33)]
                + [_wp(weight), mu, lam, grad],
            )
        return grad.numpy()

    # -- DAT ------------------------------------------------------------------------------------
    def extend(self, positions, body=None):
        """Cloth positions followed by the DAT body's vertices (its copy, or `body`)."""
        if self.dat_body is None or len(positions) > len(self.model.rest):
            return positions
        return np.concatenate([positions, self.body_positions if body is None else body]).astype(np.float32)

    def energy_pairs(self, pairs: Pairs) -> Pairs:
        """The snapshot's cloth-cloth pairs (upstream BodyDAT.cloth_snapshot)."""
        if self.dat_body is None:
            return pairs
        n, nf, ne = len(self.model.rest), len(self.model.faces), len(self.model.edges)
        vt = pairs.vt[(pairs.vt[:, 0] < n) & (pairs.vt[:, 1] < nf)] if len(pairs.vt) else pairs.vt
        ee = pairs.ee[pairs.ee[:, 1] < ne] if len(pairs.ee) else pairs.ee
        return Pairs(vt, ee)

    def project(self, proposed, current):
        """Upstream DAT.project; returns (positions, needs_refresh). A static DAT body stays put; a
        deforming one's copy moves towards body_target."""
        n_cloth = len(current)
        proposed, current = self.extend(proposed, self.body_target), self.extend(current)
        d, n = self.dat, len(current)
        reference, pairs = self.snapshot
        gamma = self.config.gamma
        radius = gamma * self.config.query_radius * 0.5
        nf, ne = self.dat_face_count, self.dat_edge_count
        origin = _wp(current, wp.vec3)
        disp = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
        vbounds = wp.zeros((n, 2), dtype=wp.vec3, device=DEVICE)
        fractions = wp.zeros(n, dtype=float, device=DEVICE)
        refresh = wp.zeros(1, dtype=wp.int32, device=DEVICE)
        fbounds = wp.zeros((nf, 2), dtype=wp.vec3, device=DEVICE)
        ebounds = wp.zeros((ne, 2), dtype=wp.vec3, device=DEVICE)
        no_counts = _wp(np.zeros(0, np.int32), wp.int32)
        out = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
        wp.launch(
            d._init_projection, n, [_wp(proposed, wp.vec3), origin, disp, vbounds, fractions, refresh], device=DEVICE
        )
        if len(pairs.vt) or len(pairs.ee):
            wp.launch(
                d._build_prim_bounds,
                max(nf, ne),
                [origin, disp, self.dat_faces, self.dat_edges, fbounds, ebounds],
                device=DEVICE,
            )
        if len(pairs.vt):
            v, f = _wp(pairs.vt[:, 0].copy(), wp.int32), _wp(pairs.vt[:, 1].copy(), wp.int32)
            args = [origin, disp, vbounds, fbounds, self.dat_faces, v, f, no_counts, len(pairs.vt), gamma, fractions]
            wp.launch(d._vt_truncate, len(pairs.vt), args, device=DEVICE)
        if len(pairs.ee):
            a, b = _wp(pairs.ee[:, 0].copy(), wp.int32), _wp(pairs.ee[:, 1].copy(), wp.int32)
            args = [origin, disp, ebounds, self.dat_edges, a, b, no_counts, len(pairs.ee), gamma, fractions]
            wp.launch(d._ee_truncate, len(pairs.ee), args, device=DEVICE)
        args = [_wp(reference, wp.vec3), origin, disp, fractions, radius, out, radius * (1 - 1e-6), -1, refresh]
        wp.launch(d._apply_truncation, n, args, device=DEVICE)
        result = out.numpy()
        if self.body_target is not None:
            body = result[n_cloth:].astype(np.float32)
            self.body_moved = self.body_moved or bool((body != self.body_positions).any())
            self.body_positions = body
        return result[:n_cloth], bool(refresh.numpy()[0])

    def query_body(self, candidate):
        if self.body_target is None:
            return self.body_query(candidate)
        return self.body_query(candidate, self.body_positions, self.frame_body)

    def take_snapshot(self, positions):
        extended = self.extend(positions)
        self.snapshot = (extended.copy(), self.detect(extended))
        if self.dat_body is not None:
            n, nf, ne = len(self.model.rest), len(self.model.faces), len(self.model.edges)
            pairs = self.snapshot[1]
            vt = pairs.vt[(pairs.vt[:, 0] >= n) & (pairs.vt[:, 1] < nf)] if len(pairs.vt) else pairs.vt
            ee = pairs.ee[(pairs.ee[:, 0] < ne) & (pairs.ee[:, 1] >= ne)] if len(pairs.ee) else pairs.ee
            self.cross = (vt.astype(np.int32), ee.astype(np.int32))

    def truncate(self, proposed, current):
        projected, refresh = self.project(proposed, current)
        if refresh:
            self.take_snapshot(projected)
        return projected

    # -- step -----------------------------------------------------------------------------------
    def predict(self, positions, velocity, previous_velocity, pin_targets):
        phys = self.model.config
        dt = phys.dt
        damping = math.exp(-phys.damping_rate * dt) if phys.damping_rate else 1.0
        vel_scale = np.float32(dt * damping)
        gravity_step = np.float32(phys.gravity * dt * dt)
        mode = INIT_MODES[self.config.initialization]
        inertial = (positions + vel_scale * velocity).astype(np.float32)
        if mode == 0 or gravity_step == 0.0:
            target = inertial
        elif mode == 2:
            target = inertial.copy()
            target[:, 1] -= gravity_step
        else:
            target = inertial.copy()
            dy = np.clip((previous_velocity[:, 1] - velocity[:, 1]) * np.float32(dt), 0.0, gravity_step)
            target[:, 1] = inertial[:, 1] - dy.astype(np.float32)
        if len(self.pin_indices):
            inertial[self.pin_indices] = pin_targets
            if target is not inertial:
                target[self.pin_indices] = pin_targets
        return inertial, target

    def step(self, state: dict, pin_targets=None):
        """state: positions, velocity, previous_velocity (np float32 arrays). Mutated in place."""
        positions, velocity = state["positions"], state["velocity"]
        previous_velocity = state.get("previous_velocity")
        if previous_velocity is None:
            previous_velocity = velocity.copy()
        inertial, target = self.predict(positions, velocity, previous_velocity, pin_targets)
        if self.body_target is not None:
            self.frame_body = self.body_positions.copy()
        if not self.config.dat:
            # Solver.prepare without DAT and with zero cloth contact stiffness: no pairs.
            self.snapshot = (positions.copy(), Pairs(np.zeros((0, 2), np.int32), np.zeros((0, 2), np.int32)))
            candidate = target.copy()
        else:
            if not self.config.reuse_contacts or self.snapshot is None:
                self.take_snapshot(positions)
            if target is not inertial:
                candidate = positions.copy()
                for _ in range(8):
                    candidate, refresh = self.project(target, candidate)
                    if not refresh:
                        break
                    self.take_snapshot(candidate)
            else:
                candidate = self.truncate(inertial, positions)
        if self.body_query is not None:
            self.body = self.query_body(candidate)
        if self.history is None:
            self.history = self.network.initial_history(torch.from_numpy(positions)[None])

        for _ in range(self.config.iterations):
            grad = self.gradient(candidate, inertial, positions, self.energy_pairs(self.snapshot[1]))
            with torch.no_grad():
                update, history = self.network(
                    gradient=torch.from_numpy(grad)[None],
                    history=self.history,
                    pinned=self.model.pinned,
                    graph=self.graph,
                )
            proposal = candidate + update[0].numpy()
            if len(self.pin_indices):
                proposal[self.pin_indices] = pin_targets
            if self.config.dat:
                self.body_moved = False
                proposal = self.truncate(proposal, candidate)
                if self.body_target is not None and self.body_moved:
                    self.body = self.query_body(proposal)
            # Solver.clamp_log_scale: with DAT the stored log scale is capped at DAT's step budget.
            log_scale = history.log_scale
            if self.config.dat:
                log_scale = log_scale.clamp_max(math.log(0.5 * self.config.gamma * self.config.query_radius))
            self.history = self.state_module.History(
                history.last_gradient, torch.from_numpy(proposal - candidate)[None], log_scale
            )
            candidate = proposal

        dt = np.float32(self.model.config.dt)
        state["previous_velocity"] = velocity.copy()
        state["velocity"] = ((candidate - positions) / dt).astype(np.float32)
        state["positions"] = candidate.astype(np.float32)
        if not self.config.reuse_contacts:
            self.snapshot = None
