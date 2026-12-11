"""F, the simulator: rigid bodies on a floor, many rollouts at once, on the CPU (MuJoCo).

The engine under `physcoder.scene.Scene`, which is its interface (the method never imports this module):

    sim = Simulator(Bodies("clevrer", labels, shapes, sizes))       # build once per set of bodies and sizes
    raw = sim.run(q0, qd0, materials, owner, nstep)                 # (N, nstep + 1, nstate) MuJoCo states
    q, qd = sim.states(raw[:, steps])                               # back in the vision conventions

Each candidate (one set of materials) gets its own copy of the model; rollout n uses candidate owner[n]'s
copy, so several rollouts (multiple shooting's segments) can share a candidate's materials. A rollout's
result depends only on its start state and its materials, bit for bit, and is repeatable.

The model is MuJoCo's, built in memory from the Bodies: each body a free rigid body, a primitive or a mesh
collided as its convex pieces; a static plane (z = 0 of the world, the ground) an
infinite plane; and any other static object fixed shapes (a box, or convex hulls; several Surfaces with one label share its material row). The Scene's module docstring states how each
parameter enters it.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .. import config
from .types import MATERIAL_PARAMETERS, Materials, Surface, collision_pieces

MAX_DISTANCE = 100.0
"""A candidate with any body farther than this (m) from the origin is marked invalid."""

SETTINGS = {
    # name: (unit, meaning)
    "step": ("s", "simulation time step; every rollout time must be a multiple of it"),
    "gravity": ("m/s^2", "gravity, world frame; a scene that gives its direction (`Bodies.down`) turns it to that"),
    "cone": ("-", "friction cone: elliptic or pyramidal"),
    "condim": ("-", "contact dimension: 3 sliding friction; 4 adds torsional; 6 adds rolling"),
    "combine": ("-", "how a contact combines its two shapes' values: mean, or mujoco (MuJoCo's own rule)"),
    "impratio": ("-", "ratio of frictional to normal constraint impedance"),
    "iterations": ("-", "constraint solver iterations"),
    "tolerance": ("-", "constraint solver tolerance"),
    "noslip_iterations": ("-", "no-slip solver iterations (0 = off)"),
    "multiccd": ("-", "several contact points between flat convex faces"),
    "collision_threshold": ("-", "concavity tolerance of a mesh's convex pieces (CoACD), relative to its size"),
    "density": ("kg/m^3", "density of the surrounding medium (drag; 0 = none)"),
    "viscosity": ("Pa s", "viscosity of the surrounding medium (0 = none)"),
}
"""Every simulator-level setting: (unit, meaning). Their values are `physcoder.config.SIMULATOR`'s defaults."""

SHAPES = ("sphere", "box", "cylinder", "mesh")
_COMBINE_ONLY = {"solmix": "mujoco", "priority": "mujoco"}
"""Parameters that exist only under one combination rule."""


# --------------------------------------------------------------------------- #
# The scene: what is simulated
# --------------------------------------------------------------------------- #

@dataclass
class Bodies:
    """The bodies as simulated: per body (Z order) its label, shape and size, and the static objects.

    shapes: "sphere", "box", "cylinder" or "mesh". sizes (B, 3): the scale along the body's axes as
    simulated: a sphere's radius on every axis; a cylinder's radius on x and y and half-height on z
    (its axis); a box's three half-extents; a mesh's per-axis scale of its unit mesh. pieces:
    {label: [vertices (n, 3), ...]} each mesh body's convex pieces in its unit frame (what collides,
    `convex_pieces`). ground: the label of the static plane z = 0, or None for none. surfaces: the other static
    objects (`Surface`s, each with its own material row). down: the direction gravity pulls (3,), world frame, or None
    for the settings' gravity as it is. step: the simulation time step (s), the reconstruction's choice, or None for the
    simulator's default.
    """
    dataset: str
    bodies: list[str]
    shapes: list[str]
    sizes: np.ndarray
    ground: str | None = None
    pieces: dict = field(default_factory=dict)
    surfaces: list = field(default_factory=list)
    down: np.ndarray | None = None
    step: float | None = None

    def __post_init__(self):
        if self.step is not None and not (np.isfinite(self.step) and self.step > 0):
            raise ValueError(f"step must be a positive number of seconds, got {self.step}")
        self.bodies, self.shapes = list(self.bodies), list(self.shapes)
        self.sizes = np.asarray(self.sizes, dtype=np.float64).reshape(len(self.bodies), 3)
        for b, shape, s in zip(self.bodies, self.shapes, self.sizes):
            if shape not in SHAPES:
                raise ValueError(f"{b}: unsupported shape {shape!r}; supported: {SHAPES}")
            if not (np.isfinite(s).all() and (s > 0).all()):
                raise ValueError(f"size of {b} must be finite and positive, got {s}")
            if shape == "mesh" and not self.pieces.get(b):
                raise ValueError(f"mesh body {b} needs its convex pieces")
        self.pieces = {b: collision_pieces(b, p) for b, p in self.pieces.items()}
        if not all(isinstance(s, Surface) for s in self.surfaces):
            raise TypeError("surfaces must be physcoder.engine.types.Surface values")
        if self.down is not None:
            down = np.asarray(self.down, dtype=np.float64).reshape(-1)
            if down.shape != (3,) or not np.isfinite(down).all() or np.linalg.norm(down) == 0:
                raise ValueError(f"down must be a finite, non-zero 3-vector, got {self.down}")
            self.down = down / np.linalg.norm(down)

    def size(self, body: str) -> np.ndarray:
        return self.sizes[self.bodies.index(body)].copy()

    def collision_pieces(self, i: int) -> list[np.ndarray]:
        """Body i's convex pieces at its size, body frame (meshes only)."""
        return [np.asarray(v, dtype=np.float64) * self.sizes[i] for v in self.pieces[self.bodies[i]]]

    def inertial(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Body i at uniform density and 1 kg: (principal moments (3,), principal axes (3, 3) as
        columns in body axes, centre of mass (3,) in the body frame). A mesh's comes from its convex
        pieces (render meshes are often open surfaces with no volume)."""
        if self.shapes[i] != "mesh":
            return unit_inertia(self.shapes[i], self.sizes[i]), np.eye(3), np.zeros(3)
        return _pieces_inertia(self.collision_pieces(i))

    def lowest_points(self, q) -> np.ndarray:
        """Height above the floor of each body's lowest point, (..., B), from poses q (..., B, 7).

        0 means touching the floor; negative means sinking into it.
        """
        q = np.asarray(q, dtype=np.float64)
        x, y, z, w = q[..., 3], q[..., 4], q[..., 5], q[..., 6]
        # Third row of the rotation matrix: the body axes' z components.
        r20, r21, r22 = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
        out = np.empty(q.shape[:-1])
        for i, (shape, (hx, hy, hz)) in enumerate(zip(self.shapes, self.sizes)):
            if shape == "mesh":
                v = np.concatenate(self.collision_pieces(i))                       # (n, 3) body frame
                out[..., i] = q[..., i, 2] + (np.stack([r20[..., i], r21[..., i], r22[..., i]], -1) @ v.T).min(-1)
                continue
            if shape == "sphere":
                reach = np.full_like(r22[..., i], hx)
            elif shape == "box":
                reach = hx * np.abs(r20[..., i]) + hy * np.abs(r21[..., i]) + hz * np.abs(r22[..., i])
            else:
                reach = hz * np.abs(r22[..., i]) + hx * np.sqrt(np.clip(1 - r22[..., i] ** 2, 0, None))
            out[..., i] = q[..., i, 2] - reach
        return out


def unit_inertia(shape: str, size) -> np.ndarray:
    """Principal moments (3,) of a 1 kg body of uniform density, about its centre along its axes."""
    hx, hy, hz = [float(v) for v in size]
    if shape == "sphere":
        return np.full(3, 0.4 * hx ** 2)
    if shape == "box":
        return np.array([hy ** 2 + hz ** 2, hx ** 2 + hz ** 2, hx ** 2 + hy ** 2]) / 3
    perp = (3 * hx ** 2 + (2 * hz) ** 2) / 12
    return np.array([perp, perp, 0.5 * hx ** 2])


def _pieces_inertia(pieces) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(principal moments, principal axes (columns), centre of mass) of 1 kg spread uniformly over the
    convex hulls of the pieces (overlaps count twice; CoACD's pieces barely overlap)."""
    import trimesh
    hulls = [trimesh.convex.convex_hull(v) for v in pieces]
    volume = np.array([h.volume for h in hulls])
    if not (volume > 0).all():
        raise ValueError("a convex piece has no volume")
    com = (volume[:, None] * np.array([h.center_mass for h in hulls])).sum(0) / volume.sum()
    tensor = np.zeros((3, 3))
    for h, v in zip(hulls, volume):                  # trimesh: density 1, so mass = volume
        d = h.center_mass - com
        tensor += h.moment_inertia + v * (d @ d * np.eye(3) - np.outer(d, d))
    moments, axes = np.linalg.eigh(tensor / volume.sum())
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return moments, axes, com


# Convex decomposition, here in the simulator alone, so that the geometry fit tests the pieces the simulator collides.

COACD = {"max_convex_hull": 32, "max_ch_vertex": 64, "preprocess_mode": "auto", "mcts_nodes": 20,
         "mcts_iterations": 150, "mcts_max_depth": 3, "merge": True, "seed": 0, "decimate": True}
"""CoACD settings besides the threshold (`collision_threshold`, in physcoder.config)."""

COACD_CACHE = config.CACHE_ROOT / "_coacd"
"""Decompositions are cached here, keyed by mesh content and settings."""


def _coacd_key(vertices, faces, settings) -> str:
    # Keyed on the face list, the vertex count and the rounded vertex mean, which survive the
    # tiny vertex rounding meshes pick up on the way through other tools.
    v = np.asarray(vertices, np.float64).reshape(-1, 3)
    f = np.asarray(faces, np.int64).reshape(-1, 3)
    blob = (f.tobytes() + str(len(v)).encode() + np.round(v.mean(0), 3).tobytes()
            + json.dumps(settings, sort_keys=True).encode())
    return hashlib.sha1(blob).hexdigest()


def decompose(vertices, faces, threshold: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Convex pieces of a mesh as (vertices, faces) pairs (CoACD), cached by content. Raises on failure."""
    import coacd
    settings = {"threshold": float(threshold), **COACD}
    path = COACD_CACHE / f"{_coacd_key(vertices, faces, settings)}.npz"
    if path.exists():
        data = np.load(path)
        n = len([k for k in data.files if k.startswith("v")])
        return [(data[f"v{i}"], data[f"f{i}"]) for i in range(n)]
    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(np.asarray(vertices, np.float64), np.asarray(faces, np.int64).reshape(-1, 3)),
                            **settings)
    pieces = [(np.asarray(v, np.float64), np.asarray(f, np.int64)) for v, f in parts]
    if not pieces or any(len(v) < 4 for v, _ in pieces):
        raise RuntimeError(f"convex decomposition failed: {len(pieces)} pieces")
    COACD_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{f"v{i}": v for i, (v, _) in enumerate(pieces)}, **{f"f{i}": f for i, (_, f) in enumerate(pieces)})
    tmp.replace(path)
    return pieces


@lru_cache(maxsize=None)
def convex_pieces(mesh_path: str, threshold: float) -> tuple[np.ndarray, ...]:
    """The vertices of each convex piece of a unit mesh file, in its unit frame."""
    import trimesh
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    return tuple(v for v, _ in decompose(mesh.vertices, mesh.faces, threshold))


# --------------------------------------------------------------------------- #
# The simulator
# --------------------------------------------------------------------------- #

def settings(dataset: str) -> dict:
    """The simulator-level settings (`SETTINGS`): always the config's defaults, the same for every dataset."""
    table = config.simulator_for(dataset)
    return {k: table[k]["default"] for k in SETTINGS}


def material_names(combine: str) -> list[str]:
    """The per-candidate parameters under a combination rule ("mean" or "mujoco")."""
    if combine not in ("mean", "mujoco"):
        raise ValueError(f"combine must be 'mean' or 'mujoco', got {combine!r}")
    return [k for k in MATERIAL_PARAMETERS if _COMBINE_ONLY.get(k, combine) == combine]


def default_materials(dataset: str, bodies, surfaces=()) -> Materials:
    """Every per-candidate parameter at the simulator's default, shared by all candidates. `surfaces`: the labels of
    the static objects, which get shape rows of their own (at the same defaults), in the simulator's order (a plane
    last)."""
    table = config.simulator_for(dataset)
    B, S = len(bodies), len(surfaces)
    values = {}
    for name in material_names(table["combine"]["default"]):
        per, width = MATERIAL_PARAMETERS[name][:2]
        rows = B + (S if per == "shape" else 0)
        d = np.asarray(table[name]["default"], dtype=np.float64)
        values[name] = np.broadcast_to(d, (rows,) if width == 1 else (rows, width)).copy()
    return Materials(list(bodies), list(surfaces), **values)


_POOLS = {}


def _pool(threads: int):
    """A persistent `mujoco.rollout` thread pool per thread count."""
    if threads not in _POOLS:
        from mujoco import rollout
        _POOLS[threads] = rollout.Rollout(nthread=threads)
    return _POOLS[threads]


class Simulator:
    """F for one set of Bodies: one MuJoCo model, copied per candidate as candidates appear."""

    def __init__(self, bodyset: Bodies, *, threads: int | None = None):
        """Build the model: the bodies on the floor, at `physcoder.config`'s settings.

        Args:
            bodyset: what to simulate.
            threads: CPU threads per run (default: one per core this process may use, `config.cores()`). Results don't depend on it.
        """
        import mujoco
        if not isinstance(bodyset, Bodies):
            raise TypeError(f"bodyset must be a physcoder.engine.sim.Bodies, got {type(bodyset).__name__}")
        self.bodyset, self.bodies = bodyset, list(bodyset.bodies)
        self.threads = int(threads or config.cores())
        self._table = config.simulator_for(bodyset.dataset)
        self.settings = settings(bodyset.dataset)
        if bodyset.step is not None:                     # the reconstruction's own time step
            self.settings["step"] = float(bodyset.step)
        self.step = float(self.settings["step"])
        self.names = material_names(self.settings["combine"])
        self.own = (list(dict.fromkeys(s.label for s in bodyset.surfaces if s.own_material))  # the static objects'
                    + ([bodyset.ground] if bodyset.ground else []))   # material rows (one per label), the plane last
        inertial = [bodyset.inertial(i) for i in range(len(bodyset.bodies))]
        self._unit_inertia = np.array([moments for moments, _, _ in inertial])   # (B, 3) principal, 1 kg
        # The mass's second moments along the principal axes (each moment is the sum of the other two axes').
        self._unit_spread = np.maximum(0.5 * (self._unit_inertia.sum(-1, keepdims=True) - 2 * self._unit_inertia), 0)
        self._axes = np.array([axes for _, axes, _ in inertial])                 # (B, 3, 3) columns, body axes
        self._com = np.array([com for _, _, com in inertial])                    # (B, 3) uniform density
        self._model = self._build().compile()
        # Each body's bounding boxes are stored in its inertial frame (when collision is on); com_offset
        # moves that frame, so `_write` shifts them: (body id, first box, box count) per body with boxes.
        m = self._model
        self._boxes = [(b, m.body_bvhadr[b], m.body_bvhnum[b]) for b in range(1, m.nbody) if m.body_bvhadr[b] >= 0]
        self._box_centres = m.bvh_aabb[:, :3].copy()
        self._compiled_ipos = m.body_ipos.copy()
        self._models = []                                # one copy per candidate, made as needed
        self._datas = []                                 # one per thread, made as needed
        self._scratch = mujoco.MjData(self._model)
        B = len(self.bodies)
        self._nstate = mujoco.mj_stateSize(self._model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self._qpos_at = mujoco.mj_stateSize(self._model, mujoco.mjtState.mjSTATE_TIME)
        assert self._model.nq == 7 * B and self._model.nv == 6 * B

    def _build(self):
        """The MjSpec: options from the settings, the floor, one free body per body, contact pairs."""
        import mujoco
        S = self.settings
        spec = mujoco.MjSpec()
        o = spec.option
        o.timestep = self.step
        g = np.asarray(S["gravity"], dtype=np.float64)
        o.gravity = (g if self.bodyset.down is None else np.linalg.norm(g) * self.bodyset.down).tolist()
        o.cone = {"elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC, "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL}[S["cone"]]
        o.impratio, o.iterations, o.tolerance = S["impratio"], S["iterations"], S["tolerance"]
        o.noslip_iterations, o.density, o.viscosity = S["noslip_iterations"], S["density"], S["viscosity"]
        o.disableflags |= mujoco.mjtDisableBit.mjDSBL_AUTORESET     # a blow-up stays visible (non-finite)
        if S["multiccd"]:
            o.enableflags |= mujoco.mjtEnableBit.mjENBL_MULTICCD
        native = S["combine"] == "mujoco"
        kinds = {"sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "box": mujoco.mjtGeom.mjGEOM_BOX,
                 "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}
        B = len(self.bodies)
        geoms = []                                      # (name, shape row, geom)
        ground = self.bodyset.ground
        if ground:                                      # the plane z = 0
            name = f"surface:{ground}"
            geoms.append((name, B + self.own.index(ground), spec.worldbody.add_geom(
                name=name, type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1])))
        pieces = {}
        for s in self.bodyset.surfaces:                 # fixed to the world, each label with its own row
            pieces[s.label] = pieces.get(s.label, -1) + 1   # a static object of several pieces: one Surface each
            name = f"surface:{s.label}" + (f"#{pieces[s.label]}" if pieces[s.label] else "")
            if not s.own_material:
                raise ValueError(f"surface {s.label!r} needs its own material row (own_material)")
            row = B + self.own.index(s.label)
            if s.kind == "box":
                geoms.append((name, row, spec.worldbody.add_geom(name=name, type=kinds["box"], size=list(s.size),
                                                               pos=list(s.pose[:3]), quat=list(s.pose[[6, 3, 4, 5]]))))
            else:
                mesh = spec.add_mesh()
                mesh.name = name
                mesh.uservert = s.vertices.ravel().tolist()
                geoms.append((name, row, spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                                                               meshname=name)))
        for i, (b, shape, s) in enumerate(zip(self.bodies, self.bodyset.shapes, self.bodyset.sizes)):
            # Compiled with the centre of mass 1 mm off where it will be: MuJoCo fixes at compile time
            # which bodies may have one off their origin (the mass matrix's structure); every rollout
            # then sets each candidate's own (com_offset).
            body = spec.worldbody.add_body(name=b, mass=1.0, inertia=list(self._unit_inertia[i]),
                                           ipos=list(self._com[i] + 1e-3), iquat=list(_quat_wxyz(self._axes[i])),
                                           explicitinertial=True)
            body.add_freejoint()
            if shape != "mesh":
                size = [s[0], 0, 0] if shape == "sphere" else (list(s) if shape == "box" else [s[0], s[2], 0])
                geoms.append((b, i, body.add_geom(name=b, type=kinds[shape], size=size)))
                continue
            for k, piece in enumerate(self.bodyset.collision_pieces(i)):
                mesh = spec.add_mesh()
                mesh.name = f"{b}#{k}"
                mesh.uservert = piece.ravel().tolist()
                geoms.append((mesh.name, i, body.add_geom(name=mesh.name, type=mujoco.mjtGeom.mjGEOM_MESH,
                                                          meshname=mesh.name)))
        for _, _, g in geoms:
            g.contype = g.conaffinity = int(native)
            g.condim = S["condim"]
        self._row_of_geom = np.array([row for _, row, _ in geoms])               # geom id -> shape row
        if not native:          # one explicit pair per pair of shapes (convex pieces) of different rows, one a body's
            for (n1, r1, _), (n2, r2, _) in itertools.combinations(geoms, 2):
                if r1 != r2 and min(r1, r2) < B:
                    spec.add_pair(geomname1=n1, geomname2=n2, condim=S["condim"])
        return spec

    # ------------------------------------------------------------------ #

    def parameters(self) -> list[dict]:
        """Every parameter: name, level ("simulator" or "candidate"), per, unit, meaning, default, free.

        Simulator-level settings have one value per simulator, from the config; per-candidate
        parameters are the `Materials` passed to each run.
        """
        out = []
        for name, (unit, meaning) in SETTINGS.items():
            out.append({"name": name, "level": "simulator", "per": "simulator", "unit": unit, "meaning": meaning,
                        **self._table[name]})
        for name in self.names:
            per, width, unit, meaning = MATERIAL_PARAMETERS[name]
            out.append({"name": name, "level": "candidate", "per": per if width == 1 else f"{per} ({width})",
                        "unit": unit, "meaning": meaning, **self._table[name]})
        return out

    def default_materials(self) -> Materials:
        """Every per-candidate parameter at its default, shared by all candidates."""
        return default_materials(self.bodyset.dataset, self.bodies, self.own)

    def run(self, q0, qd0, materials: Materials, owner, nstep: int) -> np.ndarray:
        """Simulate N rollouts for nstep steps; MuJoCo's full physics state before the first step and after each.

        Args:
            q0: (N, B, 7) start positions + quaternions (x, y, z, w), floor frame. Quaternions must be
                unit length (within 1e-3); they are normalised.
            qd0: (N, B, 6) start linear velocities + angular velocities, floor-frame axes.
            materials: `Materials` with exactly `self.names` and a candidate axis P (`Materials.batch`).
            owner: (N,) the candidate whose materials each rollout uses, in [0, P).
            nstep: steps to simulate.
        Returns:
            (N, nstep + 1, nstate): index k is the state after k steps (`states` converts it). Invalid
            inputs raise ValueError. A candidate whose parameter values MuJoCo can't simulate as physical bodies
            and contacts gets NaN states (invalid, as a blow-up), unless no candidate can be simulated, which raises.
        """
        import mujoco
        B = len(self.bodies)
        q0 = self._checked(q0, 7, "q0")
        qd0 = self._checked(qd0, 6, "qd0")
        N = len(q0)
        if qd0.shape[0] != N:
            raise ValueError(f"q0 and qd0 hold {N} and {len(qd0)} start states")
        norms = np.linalg.norm(q0[..., 3:], axis=-1)
        if np.abs(norms - 1).max(initial=0) > 1e-3:
            raise ValueError(f"start quaternions must be unit length (x, y, z, w); norms range "
                             f"{norms.min():.4f}-{norms.max():.4f}")
        q0[..., 3:] /= norms[..., None]
        owner = np.asarray(owner, dtype=int).reshape(-1)
        if not isinstance(materials, Materials):
            raise TypeError(f"materials must be a physcoder.scene.Materials, got {type(materials).__name__}")
        P = materials.candidates
        if P is None:
            raise ValueError("materials must carry a candidate axis (Materials.batch(P))")
        if len(owner) != N or (owner < 0).any() or (owner >= P).any():
            raise ValueError(f"owner must give each of the {N} rollouts a candidate in [0, {P})")
        ok = self._write(materials)
        nq, nv, at = 7 * B, 6 * B, self._qpos_at
        x0 = np.zeros((N, self._nstate))
        x0[:, at:at + nq] = np.concatenate([q0[..., :3], q0[..., 6:], q0[..., 3:6]], -1).reshape(N, nq)
        # MuJoCo's free joint: linear velocity in world axes, angular velocity in body axes.
        w_body = _rotate(_conj(q0[..., 3:]), qd0[..., 3:])
        x0[:, at + nq:at + nq + nv] = np.concatenate([qd0[..., :3], w_body], -1).reshape(N, nv)
        nstep = int(nstep)
        if nstep:
            n = min(self.threads, N)
            while len(self._datas) < n:
                self._datas.append(mujoco.MjData(self._model))
            state, _ = _pool(n).rollout([self._models[o] for o in owner], self._datas[:n], x0, nstep=nstep)
            state = np.concatenate([x0[:, None], state], 1)                 # index k: after k steps
        else:
            state = x0[:, None]
        state[~ok[owner]] = np.nan                                          # candidates MuJoCo can't simulate
        return state

    def states(self, raw) -> tuple[np.ndarray, np.ndarray]:
        """(q (..., B, 7), qd (..., B, 6)) of MuJoCo states (..., nstate), in the vision conventions:
        quaternions (x, y, z, w), angular velocity in floor-frame axes."""
        B = len(self.bodies)
        nq, nv, at = 7 * B, 6 * B, self._qpos_at
        lead = raw.shape[:-1]
        qpos = raw[..., at:at + nq].reshape(*lead, B, 7)
        qvel = raw[..., at + nq:at + nq + nv].reshape(*lead, B, 6)
        quat = np.concatenate([qpos[..., 4:], qpos[..., 3:4]], -1)
        q = np.concatenate([qpos[..., :3], quat], -1)
        with np.errstate(invalid="ignore", over="ignore"):
            qd = np.concatenate([qvel[..., :3], _rotate(quat, qvel[..., 3:])], -1)
        return q, qd

    # ------------------------------------------------------------------ #
    def _checked(self, value, width: int, name: str) -> np.ndarray:
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        a = np.array(value, dtype=np.float64)
        B = len(self.bodies)
        if a.ndim != 3 or a.shape[1:] != (B, width):
            raise ValueError(f"{name} must be (N, {B}, {width}); got {a.shape}")
        if not np.isfinite(a).all():
            raise ValueError(f"{name} has non-finite entries")
        return a

    def _write(self, materials: Materials) -> np.ndarray:
        """Check the candidates' parameters and write them into their model copies. Returns (P,): which candidates
        MuJoCo can simulate; the others' copies get the first such candidate's values. Raises ValueError if none
        can be."""
        import mujoco
        if not isinstance(materials, Materials):
            raise TypeError(f"materials must be a physcoder.scene.Materials, got {type(materials).__name__}")
        if materials.bodies != self.bodies:
            raise ValueError(f"materials are for {materials.bodies}, the simulator for {self.bodies}")
        if materials.surfaces != self.own:
            raise ValueError(f"materials have rows for the surfaces {materials.surfaces}; the simulator's surfaces with "
                             f"their own material are {self.own} (start from default_materials())")
        if set(materials.names) != set(self.names):
            missing, extra = sorted(set(self.names) - set(materials.names)), sorted(set(materials.names) - set(self.names))
            raise ValueError(f"materials must have exactly this simulator's parameters; missing {missing}, "
                             f"unexpected {extra} (start from default_materials())")
        m = materials.batch(materials.candidates)
        ok, reasons = _physical(m)
        if not ok.any():
            raise ValueError("; ".join(reasons))
        for name in m.names:
            m.values[name][~ok] = m.values[name][int(np.argmax(ok))]
        P = m.candidates
        while len(self._models) < P:
            self._models.append(copy.copy(self._model))
        mass = m.mass                                                        # (P, B)
        spread = self._unit_spread * m.mass_spread                           # (P, B, 3), 1 kg
        inertia = mass[..., None] * (spread.sum(-1, keepdims=True) - spread)  # (P, B, 3), principal, about the COM
        c = self._com + m.com_offset                                          # (P, B, 3) body frame
        # Diagonal of the inertia about the body origin, in body axes: what each rotational DoF's damping scales.
        about_origin = (np.einsum("bik,pbk,bik->pbi", self._axes, inertia, self._axes)
                        + mass[..., None] * ((c ** 2).sum(-1, keepdims=True) - c ** 2))
        damping = np.concatenate([m.linear_damping[..., None] * mass[..., None] * np.ones(3),
                                  m.angular_damping[..., None] * about_origin], -1).reshape(P, -1)
        if self.settings["combine"] == "mean":
            # Each compiled pair's shape rows, from its own geoms: MuJoCo sorts pairs by body, not in the order added.
            i, j = self._row_of_geom[self._model.pair_geom1], self._row_of_geom[self._model.pair_geom2]
            mean = lambda a: 0.5 * (a[:, i] + a[:, j])
            friction = mean(m.friction)[..., [0, 0, 1, 2, 2]]                # pair friction: slide, slide, spin, roll, roll
            solref = mean(m.solref)
            solimp, margin, gap = mean(m.solimp), mean(m.margin), mean(m.gap)
        else:
            g = self._row_of_geom
            friction = m.friction[:, g]
            solref = m.solref[:, g]
            solimp, margin, gap = m.solimp[:, g], m.margin[:, g], m.gap[:, g]
            solmix, priority = m.solmix[:, g], m.priority[:, g].astype(np.int32)
        for p, model in enumerate(self._models[:P]):
            model.body_mass[1:] = mass[p]
            model.body_inertia[1:] = inertia[p]
            model.body_ipos[1:] = c[p]
            for b, first, n in self._boxes:
                shift = self._axes[b - 1].T @ (model.body_ipos[b] - self._compiled_ipos[b])
                model.bvh_aabb[first:first + n, :3] = self._box_centres[first:first + n] - shift
            model.dof_damping[:] = damping[p]
            if self.settings["combine"] == "mean":
                model.pair_friction[:] = friction[p]
                model.pair_solref[:] = solref[p]
                model.pair_solimp[:] = solimp[p]
                model.pair_margin[:] = margin[p]
                model.pair_gap[:] = gap[p]
            else:
                model.geom_friction[:] = friction[p]
                model.geom_solref[:] = solref[p]
                model.geom_solimp[:] = solimp[p]
                model.geom_margin[:] = margin[p]
                model.geom_gap[:] = gap[p]
                model.geom_solmix[:] = solmix[p]
                model.geom_priority[:] = priority[p]
            mujoco.mj_setConst(model, self._scratch)     # mass-derived constants the contacts use
        return ok


def _physical(m: Materials) -> tuple[np.ndarray, list[str]]:
    """(ok (P,), reasons): which of the P candidates (every parameter with a candidate axis) MuJoCo can simulate as
    physical bodies and contacts, and what is wrong with the others."""
    P = m.candidates
    ok, reasons = np.ones(P, dtype=bool), []

    def need(name, good, why):
        good = np.asarray(good).reshape(P, -1).all(1)
        if not good.all():
            reasons.append(f"materials.{name}: {why} ({int((~good).sum())} of {P} candidates)")
        ok[:] &= good

    with np.errstate(invalid="ignore"):
        for name in m.names:
            need(name, np.isfinite(getattr(m, name)), "non-finite values")
        need("mass", m.mass > 0, "must be > 0")
        need("mass_spread", m.mass_spread > 0, "must be > 0")
        for name in ("linear_damping", "angular_damping", "friction", "margin", "gap"):
            need(name, getattr(m, name) >= 0, "must be >= 0")
        need("gap", m.gap <= m.margin, "must not exceed margin (a contact would never act)")
        need("solref", m.solref > 0, "must be > 0")
        s = m.solimp
        need("solimp", (s[..., 0] > 0) & (s[..., 0] < 1) & (s[..., 1] > 0) & (s[..., 1] < 1),
             "dmin and dmax must be in (0, 1)")
        need("solimp", (s[..., 2] >= 0) & (s[..., 3] > 0) & (s[..., 3] < 1) & (s[..., 4] >= 1),
             "width must be >= 0, midpoint in (0, 1) and power >= 1")
        if "solmix" in m.names:
            need("solmix", m.solmix >= 0, "must be >= 0")
        if "priority" in m.names:
            need("priority", m.priority == np.round(m.priority), "must be whole numbers")
    return ok, reasons


def _conj(q: np.ndarray) -> np.ndarray:
    return np.concatenate([-q[..., :3], q[..., 3:]], -1)


def _rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors v (..., 3) by unit quaternions q (..., 4), (x, y, z, w)."""
    u, w = q[..., :3], q[..., 3:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _quat_wxyz(axes: np.ndarray) -> np.ndarray:
    """The unit quaternion (w, x, y, z) of a rotation matrix whose columns are the given axes."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    return np.array([w, x, y, z])


# --------------------------------------------------------------------------- #
# Simulating objects from start states: what physcoder.scene.SceneModel calls
# --------------------------------------------------------------------------- #

def build(dataset: str, dynamic, static, scale, down=None, step=None) -> "Simulator":
    """A simulator for `physcoder.scene.Shape`s at these scales (B,), gravity pulling along `down` (None: the settings'), at
    time step `step` (s; None: the simulator's default).
    A dynamic object collides as its one exact primitive or as its hulls; a static one as its hulls (one material row
    for all of them), or as the plane z = 0 (at most one)."""
    kinds, sizes, pieces = [], [], {}
    for s, k in zip(dynamic, np.asarray(scale, dtype=np.float64)):
        exact = [p for p in s.collision if p.kind != "hull"]
        if exact and len(s.collision) > 1:
            raise NotImplementedError(f"{s.label}: the simulator takes one exact primitive, or only hulls")
        if exact:
            kinds.append(exact[0].kind)
            sizes.append(k * _primitive_size(exact[0]))
        else:
            kinds.append("mesh")
            sizes.append(np.full(3, k))
            pieces[s.label] = [p.points for p in s.collision]
    surfaces, planes = [], [s.label for s in static if any(p.kind == "plane" for p in s.collision)]
    if len(planes) > 1:
        raise NotImplementedError(f"the simulator takes at most one plane; got {planes}")
    for s in static:
        for pc in s.collision:
            if pc.kind == "plane" and not np.allclose(pc.points, [0, 0, 1, 0], atol=1e-6):
                raise ValueError(f"the simulator takes the ground as the plane z = 0, got n.x <= c {np.round(pc.points, 4)}: "
                                 "fix the world frame first (gravity.world)")
    for s in static:
        if s.label in planes:
            continue
        if not s.collision or any(p.kind != "hull" for p in s.collision):
            raise NotImplementedError(f"{s.label}: the simulator takes a static object as hulls, or as the plane")
        surfaces += [Surface(s.label, "hull", vertices=p.points, own_material=True) for p in s.collision]
    return Simulator(Bodies(dataset, [s.label for s in dynamic], kinds, np.array(sizes), pieces=pieces,
                            surfaces=surfaces, ground=planes[0] if planes else None, down=down, step=step))


def rollout(sim: "Simulator", starts: dict, materials: Materials, times):
    """Simulate from start states and report the states at `times` (s).

    starts: {start time: (q (B, 7) or (P, B, 7), qd (B, 6) or (P, B, 6))}; one start is single shooting, several are
    multiple shooting, each segment running from its start to the next. Start times must be whole steps. materials:
    with P candidates or shared. A time between two steps reports the state interpolated between them (positions and
    velocities linearly, orientations by normalised linear interpolation).

    Returns (q (..., T, B, 7), qd (..., T, B, 6), valid (...), ends): ends {start time: (q, qd)} is the state the
    segment before each later start ended in; valid is False where a candidate's states stopped being finite (its
    materials can't be simulated, or it blew up) or an object went beyond MAX_DISTANCE. Without a candidate axis on
    any input, the outputs have none.
    """
    items = sorted(((float(t), v) for t, v in starts.items()), key=lambda kv: kv[0])
    start_times = np.array([t for t, _ in items])
    start_steps = _whole_steps(start_times, sim.step, "start times")
    if (np.diff(start_steps) <= 0).any():
        raise ValueError(f"start times must be distinct steps of the simulator; got {start_times.tolist()}")
    # Each time as a simulator step, and how far it lies between that step and the next (0 exactly on a step).
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    on_step = np.abs(np.round(times / sim.step) * sim.step - times) <= 1e-6
    steps = np.where(on_step, np.round(times / sim.step), np.floor(times / sim.step)).astype(int)
    frac = np.where(on_step, 0.0, times / sim.step - steps)
    if (steps < start_steps[0]).any():
        raise ValueError(f"every time must come at or after the first start ({start_times[0]} s)")
    # The candidates: P if any state or the materials carry a candidate axis, else 1.
    arrays = [(np.asarray(q, dtype=np.float64), np.asarray(qd, dtype=np.float64)) for _, (q, qd) in items]
    counts = {a.shape[0] for q, qd in arrays for a in (q, qd) if a.ndim == 3}
    if materials.candidates is not None:
        counts.add(materials.candidates)
    if len(counts) > 1:
        raise ValueError(f"the states and materials have different numbers of candidates: {sorted(counts)}")
    batched, P, B, K = bool(counts), (counts.pop() if counts else 1), len(sim.bodies), len(items)
    q0 = np.stack([_candidates(q, P, B, 7, "q") for q, _ in arrays], 1)              # (P, K, B, 7)
    qd0 = np.stack([_candidates(qd, P, B, 6, "qd") for _, qd in arrays], 1)
    # Each time belongs to the segment whose start most recently precedes it, `local` steps in.
    segment = np.searchsorted(start_steps, steps, side="right") - 1
    local = steps - start_steps[segment]
    length = np.diff(start_steps)                        # each segment's steps, up to the next start
    nstep = int(max((local + ~on_step).max(initial=0), length.max(initial=0)))
    # One rollout per (candidate, segment), all at once; candidate p's segments use p's materials.
    raw = sim.run(q0.reshape(P * K, B, 7), qd0.reshape(P * K, B, 6), materials.batch(P),
                  np.repeat(np.arange(P), K), nstep).reshape(P, K, nstep + 1, -1)
    q, qd = sim.states(raw[:, segment, local])                                        # (P, T, B, 7), (P, T, B, 6)
    if not on_step.all():                                # times between two steps: interpolate
        q, qd = _between(q, qd, *sim.states(raw[:, segment, local + ~on_step]), frac, ~on_step)
    ends = {float(start_times[k + 1]): sim.states(raw[:, k, length[k]]) for k in range(K - 1)}
    valid = np.ones(P, dtype=bool)
    for a, b in [(q, qd)] + list(ends.values()):
        valid &= np.isfinite(a).reshape(P, -1).all(1) & np.isfinite(b).reshape(P, -1).all(1)
        with np.errstate(invalid="ignore"):
            valid &= ~(np.abs(a[..., :3]) > MAX_DISTANCE).reshape(P, -1).any(1)
    if not batched:
        return q[0], qd[0], bool(valid[0]), {t: (a[0], b[0]) for t, (a, b) in ends.items()}
    return q, qd, valid, ends


def _primitive_size(p) -> np.ndarray:
    """A primitive piece's size as `Bodies` takes it, three numbers along the object's axes: a sphere's radius on all
    three, a box's half-extents, a cylinder's radius on x and y and half-height on z."""
    if p.kind == "sphere":
        return np.repeat(p.size, 3)
    if p.kind == "box":
        return p.size
    return p.size[[0, 0, 1]]


def _between(q0, qd0, q1, qd1, frac, where):
    """The states `frac` (T,) of the way from (q0, qd0) to (q1, qd1), each (P, T, B, ...), at the times `where` (T,);
    elsewhere (q0, qd0) unchanged. Orientations go the shorter way round."""
    w = frac[None, :, None, None]
    a, b = q0[..., 3:], q1[..., 3:]
    b = np.where((a * b).sum(-1, keepdims=True) < 0, -b, b)
    quat = a * (1 - w) + b * w
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    q = np.concatenate([q0[..., :3] * (1 - w) + q1[..., :3] * w, quat], -1)
    mask = where[None, :, None, None]
    return np.where(mask, q, q0), np.where(mask, qd0 * (1 - w) + qd1 * w, qd0)


def _whole_steps(t: np.ndarray, step: float, what: str) -> np.ndarray:
    """Times (s) as whole numbers of steps; an error if any isn't one."""
    steps = np.round(t / step).astype(int)
    if (steps < 0).any() or np.abs(steps * step - t).max(initial=0) > 1e-6:
        raise ValueError(f"{what} must be >= 0 and whole multiples of the simulator's step ({step} s); got {t.tolist()}")
    return steps


def _candidates(a: np.ndarray, P: int, B: int, width: int, name: str) -> np.ndarray:
    """A state array as (P, B, width), repeated for every candidate if it has no candidate axis."""
    if a.shape == (B, width):
        return np.repeat(a[None], P, 0)
    if a.shape != (P, B, width):
        raise ValueError(f"{name} must be ({B}, {width}) or ({P}, {B}, {width}); got {a.shape}")
    return a
