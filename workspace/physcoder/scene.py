"""The scene: the types a reconstruction (S, C) is made of, and SceneModel, which simulates the scene and draws it.

A reconstruction is in the world frame, which the gravity step fixes from the ground (usually the floor): the ground is
the plane z = 0, and +z points out of it. Gravity pulls along a scene's `down`, a unit vector in that frame: -z by
default. Positions are in the world's unit (metres once the gravity step has rescaled it); orientations are unit quaternions (x, y, z, w); linear velocities are in m/s and angular velocities in
rad/s, both along the world axes. A camera's extrinsics map world coordinates to camera coordinates, with the camera's
x to the right, y down and z forward (OpenCV's convention). Masks and images are stored with their rows top to
bottom.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from .engine import render as _render
from .engine import sim as _sim
from .engine.types import Materials


# --------------------------------------------------------------------------- #
# The types of (S, C)
# --------------------------------------------------------------------------- #

@dataclass
class Piece:
    """One piece of an object's collision geometry. An object collides as the union of its pieces.

    kind is one of:
    - "hull": the convex hull of `points` (n, 3), in the object's frame;
    - "sphere", "box", "cylinder": an exact primitive centred on the object's origin and aligned with its axes, of
      `size`: a sphere's radius (1,), a box's half-extents (3,), or a cylinder's radius and half-height along z (2,);
    - "plane": an unbounded plane, everything behind it solid: `points` (4,) its unit normal n and offset c, the solid
      n . x <= c (default (0, 0, 1, 0): z = 0, everything below it). The ground. The simulator takes only z = 0, the
      plane once the world frame is fixed with z along its normal.

    Exact primitives matter for simulation: a sphere made of triangles rolls on its facets, an exact one doesn't.
    """
    kind: str
    points: np.ndarray | None = None
    size: np.ndarray | None = None

    def __post_init__(self):
        widths = {"sphere": 1, "box": 3, "cylinder": 2}
        if self.kind == "hull":
            self.points = np.asarray(self.points, dtype=np.float64).reshape(-1, 3)
            if len(self.points) < 4:
                raise ValueError(f"a hull needs at least 4 points, got {len(self.points)}")
        elif self.kind in widths:
            self.size = np.asarray(self.size, dtype=np.float64).reshape(widths[self.kind])
        elif self.kind == "plane":
            p = np.array([0.0, 0.0, 1.0, 0.0] if self.points is None else self.points, dtype=np.float64).reshape(4)
            p /= np.linalg.norm(p[:3])
            self.points = p
        else:
            raise ValueError(f"unknown piece kind {self.kind!r}: hull, sphere, box, cylinder or plane")


@dataclass(eq=False)
class Shape:
    """One object: how it looks and how it collides.

    visual: (vertices (V, 3), faces (F, 3)), the triangle mesh that is drawn.
    collision: a list of `Piece`s, the geometry the simulator collides.
    static: whether the object never moves (scenery: a floor, a ramp, a wall, a table).

    A dynamic object's geometry is in its own unit frame: its relative dimensions are the mesh's, and a single scale
    per object sets its size. A static object's geometry is already in the world frame, at its real size; `fixed`
    makes one from a dynamic object placed once.
    """
    label: str
    visual: tuple
    collision: list
    static: bool = False

    def __post_init__(self):
        vertices, faces = self.visual
        self.visual = (np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64))
        self.collision = list(self.collision)
        if any(p.kind == "plane" for p in self.collision) and not self.static:
            raise ValueError(f"{self.label}: only a static object can be a plane")

    def fixed(self, scale: float, pose) -> "Shape":
        """This dynamic object held still: a static Shape with the same label, its mesh and collision pieces moved into
        the world frame at `scale` and `pose` (7,) (position, quaternion x, y, z, w). A static object collides as hulls,
        so an exact primitive becomes one (`hull_points`): a box exactly, a sphere or cylinder as a fine polygon. A plane
        can't be fixed."""
        if self.static:
            raise ValueError(f"{self.label} is static already")
        pose = np.asarray(pose, dtype=np.float64).reshape(7)
        R = Rotation.from_quat(pose[3:] / np.linalg.norm(pose[3:])).as_matrix()
        place = lambda v: float(scale) * np.asarray(v, dtype=np.float64) @ R.T + pose[:3]
        return Shape(self.label, (place(self.visual[0]), self.visual[1]),
                     [Piece("hull", points=place(hull_points(p))) for p in self.collision], static=True)


def hull_points(piece: Piece, segments: int = 64) -> np.ndarray:
    """(n, 3) points, in the object's frame, whose convex hull is the piece: a hull's own points, a box's 8 corners, a
    cylinder's two rims of `segments` points, a sphere's icosphere of 642 points. Raise `segments` for a closer
    polygon."""
    if piece.kind == "hull":
        return piece.points
    if piece.kind == "box":
        return np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64) * piece.size
    if piece.kind == "cylinder":
        r, h = piece.size
        a = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        rim = np.stack([r * np.cos(a), r * np.sin(a)], 1)
        return np.concatenate([np.c_[rim, np.full(segments, -h)], np.c_[rim, np.full(segments, h)]])
    if piece.kind == "sphere":
        import trimesh
        return trimesh.creation.icosphere(subdivisions=3).vertices * float(piece.size[0])
    raise ValueError(f"a {piece.kind} piece can't be held still")


@dataclass
class Camera:
    """One camera per observation: intrinsics (T, 3, 3), extrinsics (T, 4, 4) mapping world to camera coordinates,
    and the size of the image it draws.

    A camera also remembers how it was made from Z's, so that `Z.observe` can cut Z's observations the same way:
    `frames`, which of Z's observations each row is; `factor`, how many times smaller its image is than Z's; and
    `corners`, each row's window as its top-left pixel (row, column) at this camera's resolution, or None for the
    whole image. Z's own camera has every observation, factor 1 and no window.
    """
    intrinsics: np.ndarray
    extrinsics: np.ndarray
    height: int
    width: int
    frames: np.ndarray | None = None
    factor: int = 1
    corners: np.ndarray | None = None

    def __post_init__(self):
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float64).reshape(-1, 3, 3)
        self.extrinsics = np.asarray(self.extrinsics, dtype=np.float64).reshape(-1, 4, 4)
        if len(self.intrinsics) != len(self.extrinsics):
            raise ValueError("intrinsics and extrinsics must have one entry per observation each")
        self.height, self.width, self.factor = int(self.height), int(self.width), int(self.factor)
        self.frames = np.arange(len(self)) if self.frames is None else np.asarray(self.frames, dtype=int)
        if self.corners is not None:
            self.corners = np.asarray(self.corners, dtype=int).reshape(len(self), 2)

    def __len__(self) -> int:
        return len(self.extrinsics)

    def at(self, frames) -> "Camera":
        """The cameras of these rows only. Indices may repeat, e.g. to give each candidate of a search its own
        observation."""
        f = np.asarray(frames, dtype=int)
        return Camera(self.intrinsics[f], self.extrinsics[f], self.height, self.width, self.frames[f], self.factor,
                      None if self.corners is None else self.corners[f])

    def scaled(self, factor: int) -> "Camera":
        """The same cameras drawing an image `factor` times smaller on each side, for cheaper drawing."""
        K = self.intrinsics.copy()
        K[:, :2] /= factor                                   # focal lengths and principal point, in pixels
        return Camera(K, self.extrinsics, self.height // factor, self.width // factor, self.frames,
                      self.factor * factor, None if self.corners is None else self.corners // factor)

    def cropped(self, corners, size) -> "Camera":
        """The same cameras drawing only a window of `size` (h, w) pixels. corners (T, 2): each row's window's
        top-left pixel, as (row, column), in this camera's image. Drawing a small window around one object is much
        cheaper than drawing the whole image."""
        corners = np.asarray(corners, dtype=int).reshape(len(self), 2)
        K = self.intrinsics.copy()
        K[:, 0, 2] -= corners[:, 1]                          # the principal point, measured from the window's corner
        K[:, 1, 2] -= corners[:, 0]
        return Camera(K, self.extrinsics, size[0], size[1], self.frames, self.factor,
                      corners if self.corners is None else self.corners + corners)


@dataclass
class Reconstruction:
    """(S, C): everything E needs to simulate the scene and draw it.

    shapes: every object; scales: {label: float} for each dynamic object; states: {label: (q (7,), qd (6,))}, each
    dynamic object's pose and velocity at t = 0; materials: the simulator's parameters; camera: one per observation;
    dataset: the video's dataset (recorded; every dataset has the same simulator settings); down: the unit vector
    gravity pulls along, world frame (None: -z); step: the simulation time step (s) the scene is simulated at, by E
    too (None: the simulator's default).
    """
    shapes: list
    scales: dict
    states: dict
    materials: Materials
    camera: Camera
    dataset: str
    down: tuple = (0.0, 0.0, -1.0)
    step: float | None = None

    def model(self, times) -> "SceneModel":
        """The model E runs: every object simulated from its state at t = 0 and reported at `times`."""
        labels = [s.label for s in self.shapes if not s.static]
        q = np.stack([self.states[b][0] for b in labels])
        qd = np.stack([self.states[b][1] for b in labels])
        return SceneModel(self.shapes, self.scales, self.camera, states={0.0: (q, qd)}, materials=self.materials,
                          times=times, dataset=self.dataset, down=self.down, step=self.step)

    def save(self, path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path) -> "Reconstruction":
        return pickle.loads(Path(path).read_bytes())


def convex_pieces(vertices, faces, threshold: float) -> list[Piece]:
    """A triangle mesh broken into convex hull pieces by CoACD. A smaller `threshold` gives more, finer pieces that
    follow the mesh more closely; a coarse one can fill hollows (a sofa's seat). Results are cached on disk."""
    return [Piece("hull", points=v) for v, _ in _sim.decompose(np.asarray(vertices), np.asarray(faces), float(threshold))]


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #

class SceneModel:
    """A set of objects as a function from their parameters to what the camera would see and what the simulator
    would do.

    It is built from shapes, a scale per dynamic object, a camera, and one of two things:
    - poses: where each dynamic object is at each observation. Nothing is simulated; the poses are the parameters.
    - states, materials, times and dataset: the objects' states at one or more start times. The simulator runs from
      them, gravity pulling along `down`, and reports the states at `times`. One start, at t = 0, is single shooting;
      several starts are multiple shooting, each segment simulated from its own start.

    The objects it holds are exactly the shapes it is given: pass one object to draw it alone, or every object to
    draw them together. Static objects hide what is behind them but get no mask of their own.

    model.params holds the parameters, as physical quantities:
    - "position" (T, B, 3) and "quaternion" (T, B, 4), when built from poses;
    - "states" {start time: (q (B, 7), qd (B, 6))} and "materials", when built from states;
    - "scale" (B,), "K" (T, 3, 3) and "E" (T, 4, 4), always.
    Here T is the number of observations and B the number of dynamic objects, in the order they were given.

    Calling the model evaluates it: `model(**override)` uses model.params, with any of them replaced by the keyword
    arguments, and changes nothing stored. A replacement can have an extra leading axis of P candidates, and then
    every output has it too: that is how a search evaluates a whole population in one call. Replacing "K" and "E"
    with other rows changes which observations are drawn, so each candidate can be drawn at its own observation.
    Replacements that are torch tensors requiring gradients give outputs with gradients, so poses, scales and
    cameras can be fitted by gradient descent; the simulator has no gradients.

    Limits: a dynamic object collides as one exact primitive or as hulls, and a static one as hulls or as the
    plane z = 0 (at most one); the simulated mode takes one set of scales per call.
    """

    def __init__(self, shapes, scales, camera: Camera, *, poses=None, states=None, materials=None, times=None,
                 dataset: str | None = None, down=None, step=None):
        """
        Args:
            shapes: the objects. The dynamic ones, in this order, are the B bodies of every array.
            scales: {label: float}, each dynamic object's scale.
            camera: the T observations to draw.
            poses: {label: (T, 7)}, each dynamic object's position and quaternion at each observation.
            states: {start time (s): (q (B, 7), qd (B, 6))}, the dynamic objects' states at each start.
            materials: the simulator's parameters (`Materials`), with a row for every object.
            times: (T,) the time of each observation (s).
            dataset: whose simulator settings to use.
            down: (3,) the direction gravity pulls, world frame; None: -z.
            step: the simulation time step (s); None: the simulator's default.
        """
        if (poses is None) == (states is None):
            raise ValueError("build a SceneModel from poses or from states, one of them")
        self.shapes = list(shapes)
        self.dynamic = [s for s in self.shapes if not s.static]
        self.static = [s for s in self.shapes if s.static]
        self.labels = [s.label for s in self.dynamic]
        self.camera = camera
        T = len(camera)
        self.params = {"scale": np.array([float(scales[b]) for b in self.labels]),
                       "K": camera.intrinsics, "E": camera.extrinsics}
        if poses is not None:
            P = np.stack([np.asarray(poses[b], dtype=np.float64).reshape(T, 7) for b in self.labels], 1)
            self.params.update(position=P[..., :3], quaternion=P[..., 3:])
        else:
            if materials is None or times is None or dataset is None:
                raise ValueError("a SceneModel built from states needs materials, times and the dataset too")
            self.times = np.asarray(times, dtype=np.float64).reshape(T)
            self.dataset = dataset
            self.down = None if down is None else np.asarray(down, dtype=np.float64)
            self.step = None if step is None else float(step)
            self.params.update(states={float(t): (np.asarray(q, dtype=np.float64), np.asarray(qd, dtype=np.float64))
                                       for t, (q, qd) in states.items()}, materials=materials)
        self._meshes = None                                  # the visual meshes on the GPU, uploaded on first draw
        self._simulators = {}                                # one simulator per set of scales, built on first use

    @property
    def simulated(self) -> bool:
        return "states" in self.params

    def __call__(self, *, soft: bool = True, depth: bool = True, **override) -> dict:
        """Evaluate the model. Returns `trajectory`'s "q", "qd", "valid" and "ends", and:
        - "masks" (..., T, B, h, w), torch: how much of each pixel each dynamic object covers where it can be seen,
          in [0, 1]: an object hidden behind another, or behind a static object, covers nothing there;
        - "depth" (..., T, h, w), torch: the distance along the camera's z axis to the nearest surface drawn, 0
          where nothing is drawn (None with depth=False);
        - "origin" (..., T, B), torch: the same distance to each dynamic object's origin.
        soft: antialiased coverage, which has gradients; False gives hard 0 or 1 coverage, cheaper for a search
        without gradients.
        """
        p = {**self.params, **override}
        out = self.trajectory(**override)
        if self._meshes is None:
            self._meshes = _render.upload([s.visual for s in self.dynamic + self.static])
        masks, drawn, origin = _render.draw(self._meshes, out["q"], p["scale"], p["K"], p["E"], self.camera.height,
                                            self.camera.width, static=len(self.static), soft=soft, depth=depth)
        return {**out, "masks": masks, "depth": drawn, "origin": origin}

    def trajectory(self, **override) -> dict:
        """The states, with the parameters overridden as in a call, without drawing:
        - "q" (..., T, B, 7): each dynamic object's position and quaternion at each observation;
        - "qd" (..., T, B, 6): its linear and angular velocity (None when built from poses);
        - "valid" (...): False for a simulated candidate that blew up, sent an object beyond 100 m, or has materials
          MuJoCo can't simulate (when no candidate can be, the call raises);
        - "ends": for multiple shooting, {start time: (q, qd)}, the state the segment before each start ended in.
        """
        p = {**self.params, **override}
        if self.simulated:
            if np.ndim(p["scale"]) > 1:
                raise ValueError("a simulated model takes one set of scales per call, not one per candidate")
            key = tuple(np.round(np.asarray(p["scale"], dtype=np.float64), 12))
            if key not in self._simulators:                  # building one compiles a MuJoCo model: keep it
                self._simulators[key] = _sim.build(self.dataset, self.dynamic, self.static, key, self.down, self.step)
            q, qd, valid, ends = _sim.rollout(self._simulators[key], p["states"], p["materials"], self.times)
            return {"q": q, "qd": qd, "valid": valid, "ends": ends}
        if torch.is_tensor(p["position"]) or torch.is_tensor(p["quaternion"]):
            pos = torch.as_tensor(p["position"], dtype=torch.float32, device="cuda")
            quat = torch.nn.functional.normalize(torch.as_tensor(p["quaternion"], dtype=torch.float32, device="cuda"),
                                                 dim=-1)
            lead = torch.broadcast_shapes(pos.shape[:-1], quat.shape[:-1])     # a candidate axis on either one
            q = torch.cat([pos.expand(*lead, 3), quat.expand(*lead, 4)], -1)
        else:
            pos, quat = np.asarray(p["position"], dtype=np.float64), np.asarray(p["quaternion"], dtype=np.float64)
            quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
            lead = np.broadcast_shapes(pos.shape[:-1], quat.shape[:-1])
            q = np.concatenate([np.broadcast_to(pos, lead + (3,)), np.broadcast_to(quat, lead + (4,))], -1)
        return {"q": q, "qd": None, "valid": True, "ends": {}}

    def image(self, t: int, path, colours: dict | None = None, **override) -> Path:
        """Draw the objects at observation t, with the parameters overridden as in a call (without a candidate axis),
        and save it as a PNG. Each object, dynamic or static, is flat-shaded in its colour ({label: RGB in [0, 1]};
        an object without one, a palette colour if dynamic, stone if static). Returns the path."""
        p = {**self.params, **override}
        numpy = lambda a: np.asarray(a.detach().cpu() if torch.is_tensor(a) else a, dtype=np.float64)
        palette = [(0.89, 0.29, 0.2), (0.25, 0.55, 0.85), (0.35, 0.7, 0.35), (0.95, 0.75, 0.2), (0.6, 0.4, 0.75),
                   (0.95, 0.5, 0.65), (0.4, 0.75, 0.8), (0.65, 0.5, 0.35)]
        colours = {**{b: palette[i % len(palette)] for i, b in enumerate(self.labels)}, **(colours or {})}
        image = _render.shaded([s.visual for s in self.dynamic],
                               [(*s.visual, colours.get(s.label, (0.62, 0.6, 0.56))) for s in self.static],
                               numpy(self.trajectory(**override)["q"])[t], numpy(p["scale"]), numpy(p["K"])[t],
                               numpy(p["E"])[t], [colours[b] for b in self.labels], self.camera.height,
                               self.camera.width)
        Image.fromarray(image).save(path)
        return Path(path)
