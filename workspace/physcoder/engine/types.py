"""The simulator's own value types: its parameter table (`Materials`), static surfaces as it builds them, and the
validation of collision pieces. Internal to the engine; the scene module (`physcoder.scene`) is the interface."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _f64(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)



MATERIAL_PARAMETERS = {
    # name: (per, width, unit, meaning)
    "mass": ("body", 1, "kg", "body mass; only ratios between bodies are observable"),
    "mass_spread": ("body", 3, "-", "the mass's second moments along the principal axes relative to the shape's at "
                                    "uniform density (how far it spreads; any positive values are a body that can exist)"),
    "com_offset": ("body", 3, "m", "centre of mass relative to the shape's centre, in body axes"),
    "linear_damping": ("body", 1, "1/s", "decay rate of the linear velocity"),
    "angular_damping": ("body", 1, "1/s", "decay rate of the angular velocity"),
    "friction": ("shape", 3, "-, m, m", "sliding, torsional and rolling friction (MuJoCo geom_friction); torsional "
                 "acts with contact dimension 4 or 6, rolling with 6"),
    "solref": ("shape", 2, "s, -", "the contact's spring-damper (MuJoCo geom_solref): time constant and damping ratio; "
               "a damping ratio below 1 bounces"),
    "solimp": ("shape", 5, "-, -, m, -, -", "impedance curve: dmin, dmax, width, midpoint, power"),
    "margin": ("shape", 1, "m", "distance at which contacts are detected"),
    "gap": ("shape", 1, "m", "part of the margin where a detected contact is inactive"),
    "solmix": ("shape", 1, "-", "weight of this shape's solref and solimp in a contact"),
    "priority": ("shape", 1, "-", "a contact takes the values of its higher-priority shape (an integer)"),
}
"""Every per-candidate dynamics parameter: (per, width, unit, meaning).

`per` is "body" (one row per body, Z order) or "shape" (one row per body, then one
per static object, by its label). `width` is 1 for a scalar
per row, else the length of each row's vector. `solmix` and `priority` exist only under the simulator's
`combine = "mujoco"` rule. Defaults and statuses are `physcoder.config.simulator_for(dataset)`'s;
The Scene's module docstring (`physcoder/scene.py`) explains how each enters the model.
"""


class Materials:
    """The per-candidate dynamics parameters of a scene, by name, in physical units.

        m = Materials.default(shapes, dataset)   # every parameter the simulator takes, at its default
        m.friction                               # (B + S, 3) one row per body, then one per static object
        m.get("mass", "cyan_metal_cube")         # one row
        m = m.with_value("friction", "floor", [0.02, 0.005, 0.0001])

    Each parameter is an array whose rows follow `MATERIAL_PARAMETERS`: one
    per body (Z order) for "body" parameters; one per body, then one per static
    object (`surfaces`, by label) for "shape" parameters. A vector parameter (`mass_spread`,
    `com_offset`, `solimp`) has a trailing axis of its width. Any parameter may
    carry a leading candidate axis P: (P, rows[, width]) for P candidates, or
    (rows[, width]) for one set shared by every candidate. Read and write them
    as attributes (`m.friction`, `m.friction = ...`) or through `get` / `with_value`.
    """

    def __init__(self, bodies, surfaces=(), **values):
        object.__setattr__(self, "bodies", list(bodies))
        object.__setattr__(self, "surfaces", list(surfaces))
        object.__setattr__(self, "values", {})
        for name, value in values.items():
            self.values[name] = self._checked(name, value)
        self._candidate_count()

    # ------------------------------------------------------------------ #
    def _checked(self, name: str, value) -> np.ndarray:
        if name not in MATERIAL_PARAMETERS:
            raise KeyError(f"unknown parameter {name!r}; known: {list(MATERIAL_PARAMETERS)}")
        tail = self._tail(name)
        a = _f64(value)
        if a.ndim not in (len(tail), len(tail) + 1) or a.shape[a.ndim - len(tail):] != tail:
            per = MATERIAL_PARAMETERS[name][0]
            raise ValueError(f"Materials.{name} must be {tail} or (P, *{tail}) "
                             f"({'bodies' if per == 'body' else 'bodies + static objects'}), got shape {a.shape}")
        return a

    def _tail(self, name: str) -> tuple:
        per, width = MATERIAL_PARAMETERS[name][:2]
        rows = len(self.bodies) + (len(self.surfaces) if per == "shape" else 0)
        return (rows,) if width == 1 else (rows, width)

    def _batched(self, name: str) -> bool:
        return self.values[name].ndim > len(self._tail(name))

    def _candidate_count(self) -> int | None:
        counts = {v.shape[0] for k, v in self.values.items() if self._batched(k)}
        if len(counts) > 1:
            raise ValueError(f"Materials parameters have different candidate counts: {sorted(counts)}")
        return counts.pop() if counts else None

    def __getattr__(self, name):
        values = self.__dict__.get("values")
        if values is not None and name in values:
            return values[name]
        raise AttributeError(f"Materials has no parameter {name!r}" if name in MATERIAL_PARAMETERS
                             else f"'Materials' object has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name not in MATERIAL_PARAMETERS:
            raise AttributeError(f"unknown parameter {name!r}; known: {list(MATERIAL_PARAMETERS)}")
        self.values[name] = self._checked(name, value)
        self._candidate_count()

    def __repr__(self):
        lead = "" if self.candidates is None else f", {self.candidates} candidates"
        return f"Materials({len(self.bodies)} bodies{lead}: {', '.join(self.names)})"

    # ------------------------------------------------------------------ #
    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self.values)

    @property
    def shape_rows(self) -> list[str]:
        return self.bodies + self.surfaces

    def rows(self, name: str) -> list[str]:
        """Row labels of a parameter: the bodies, or the bodies then the static objects."""
        return self.bodies if MATERIAL_PARAMETERS[name][0] == "body" else self.shape_rows

    @property
    def candidates(self) -> int | None:
        """P when any parameter has a candidate axis, else None (shared)."""
        return self._candidate_count()

    def row(self, name: str, label: str) -> int:
        rows = self.rows(name)
        if label not in rows:
            raise KeyError(f"{name} has no row {label!r}; rows are {rows}")
        return rows.index(label)

    def get(self, name: str, label: str) -> np.ndarray:
        """One row: a float (or a vector), with a leading (P,) when there is a candidate axis."""
        a = getattr(self, name)
        i = self.row(name, label)
        return a[..., i] if MATERIAL_PARAMETERS[name][1] == 1 else a[..., i, :]

    def with_value(self, name: str, label: str, value) -> "Materials":
        """A copy with one row set: one value (a scalar, or a vector) shared, or one per candidate."""
        out = self.copy()
        width = MATERIAL_PARAMETERS[name][1]
        value = _f64(value)
        per_candidate = value.ndim == (width > 1) + 1
        if per_candidate and out.candidates is None:
            out = out.batch(len(value))
        arr = getattr(out, name)
        if per_candidate and arr.ndim == len(self._tail(name)):
            arr = np.repeat(arr[None], len(value), axis=0)
        i = self.row(name, label)
        if width == 1:
            arr[..., i] = value
        else:
            arr[..., i, :] = value
        setattr(out, name, arr)
        return out

    def batch(self, P: int) -> "Materials":
        """The same materials with an explicit candidate axis of size P."""
        if self.candidates not in (None, P):
            raise ValueError(f"materials have {self.candidates} candidates, not {P}")
        return Materials(self.bodies, self.surfaces, **{k: np.broadcast_to(v, (P,) + self._tail(k)).copy()
                                         for k, v in self.values.items()})

    @staticmethod
    def default(shapes, dataset: str) -> "Materials":
        """The simulator's default materials for these shapes (`physcoder.scene.Shape`s): a row for each dynamic object, then
        each static one (a plane last, as the simulator orders them)."""
        from .sim import default_materials
        static = [s for s in shapes if s.static]
        plane = lambda s: any(p.kind == "plane" for p in s.collision)
        return default_materials(dataset, [s.label for s in shapes if not s.static],
                                 [s.label for s in static if not plane(s)] + [s.label for s in static if plane(s)])

    def copy(self) -> "Materials":
        return Materials(self.bodies, self.surfaces, **{k: v.copy() for k, v in self.values.items()})

    def subset(self, bodies) -> "Materials":
        """The rows of these bodies (in this order), and the static objects'."""
        out = {}
        fixed = list(range(len(self.bodies), len(self.bodies) + len(self.surfaces)))
        for name, v in self.values.items():
            rows = [self.row(name, b) for b in bodies] + (fixed if self.rows(name) != self.bodies else [])
            out[name] = v[..., rows] if MATERIAL_PARAMETERS[name][1] == 1 else v[..., rows, :]
        return Materials(list(bodies), self.surfaces, **out)

    def as_dict(self) -> dict:
        """{parameter: {row label: value}} (one candidate only); values are floats or lists."""
        if self.candidates is not None:
            raise ValueError("as_dict needs a single candidate; index one first")
        return {k: dict(zip(self.rows(k), v.tolist())) for k, v in self.values.items()}

    @classmethod
    def from_dict(cls, bodies, d: dict, surfaces=()) -> "Materials":
        """The inverse of `as_dict` (`surfaces`: the surfaces with their own rows, in order)."""
        m = cls(bodies, surfaces)
        for name, rows in d.items():
            setattr(m, name, [rows[r] for r in m.rows(name)])
        return m

    def __getitem__(self, p: int) -> "Materials":
        """Candidate p (when there is a candidate axis)."""
        return Materials(self.bodies, self.surfaces,
                         **{k: (v[p] if self._batched(k) else v) for k, v in self.values.items()})


SURFACE_KINDS = ("box", "hull")


@dataclass
class Surface:
    """A static surface: a convex shape held still for the whole clip (a ramp, a board, a table top), floor frame.

    kind "box": `pose` (7,) is its centre's position (m) + quaternion (x, y, z, w), and `size` (3,) its
    half-extents along its own axes; a thin box is a plane. kind "hull": `vertices` (V, 3) in the floor frame, and
    the surface is their convex hull (at least 4 points, not all in one plane). A surface collides with the bodies
    using the `Materials` row of its label, for every per-shape parameter (friction, solref, ...): `own_material`
    must be set. It is drawn as an occluder: it hides what is behind it and has no channel of its own.
    """
    label: str
    kind: str
    pose: np.ndarray | None = None
    size: np.ndarray | None = None
    vertices: np.ndarray | None = None
    own_material: bool = False

    def __post_init__(self):
        if self.kind not in SURFACE_KINDS:
            raise ValueError(f"surface {self.label!r}: kind must be one of {SURFACE_KINDS}, got {self.kind!r}")
        if self.kind == "box":
            if self.pose is None or self.size is None:
                raise ValueError(f"surface {self.label!r}: a box needs a pose (7,) and a size (3,)")
            self.pose, self.size = _f64(self.pose).reshape(7), _f64(self.size).reshape(3)
            if not (np.isfinite(self.pose).all() and np.isfinite(self.size).all() and (self.size > 0).all()):
                raise ValueError(f"surface {self.label!r}: pose must be finite and size finite and positive")
            if abs(np.linalg.norm(self.pose[3:]) - 1) > 1e-3:
                raise ValueError(f"surface {self.label!r}: the quaternion must have unit length (x, y, z, w)")
            self.vertices = None
        else:
            if self.vertices is None:
                raise ValueError(f"surface {self.label!r}: a hull needs its vertices (V, 3)")
            self.vertices = _f64(self.vertices).reshape(-1, 3)
            if len(self.vertices) < 4 or not np.isfinite(self.vertices).all():
                raise ValueError(f"surface {self.label!r}: a hull needs at least 4 finite vertices")
            centred = self.vertices - self.vertices.mean(0)
            if np.linalg.matrix_rank(centred, tol=1e-9 * max(1.0, np.abs(centred).max())) < 3:
                raise ValueError(f"surface {self.label!r}: the hull's vertices all lie in one plane (it has no volume)")
            self.pose = self.size = None

    def as_dict(self) -> dict:
        """JSON-able: {"label", "kind", "pose", "size", "own_material"} for a box, {"label", "kind", "vertices",
        "own_material"} for a hull."""
        shape = ({"pose": self.pose.tolist(), "size": self.size.tolist()} if self.kind == "box"
                 else {"vertices": self.vertices.tolist()})
        return {"label": self.label, "kind": self.kind, **shape, "own_material": bool(self.own_material)}

    @classmethod
    def from_dict(cls, d: dict) -> "Surface":
        return cls(d["label"], d["kind"], d.get("pose"), d.get("size"), d.get("vertices"),
                   bool(d.get("own_material", False)))


MAX_PIECES = 64
"""The most convex pieces a body may collide as."""


def collision_pieces(label: str, pieces) -> list[np.ndarray]:
    """A body's collision shape as given, checked: convex pieces, each (n, 3) points in its unit mesh's frame (the
    piece is their convex hull, scaled with the body), at most MAX_PIECES."""
    out = [_f64(p).reshape(-1, 3) for p in pieces]
    if not 1 <= len(out) <= MAX_PIECES:
        raise ValueError(f"collision of {label}: give 1 to {MAX_PIECES} convex pieces, got {len(out)}")
    for k, p in enumerate(out):
        if len(p) < 4 or not np.isfinite(p).all():
            raise ValueError(f"collision of {label}: piece {k} needs at least 4 finite points")
        centred = p - p.mean(0)
        if np.linalg.matrix_rank(centred, tol=1e-9 * max(1.0, np.abs(centred).max())) < 3:
            raise ValueError(f"collision of {label}: piece {k}'s points all lie in one plane (it has no volume)")
    return out


