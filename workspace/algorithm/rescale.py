"""The scene's scale. EDITABLE. Plain helpers, no steps.

Z's unit of length is unknown: a monocular front end doesn't know how big the scene is. A scene and its cameras'
positions multiplied by one factor image exactly as before (the masks, the images, the intrinsics and the times don't
change, only lengths do), so the method sets the scale twice:

1. `normalise(Z)`, before the steps: Z rescaled so its median depth is 1, as VGGT and DUSt3R normalise their point
   maps. The steps up to gravity measure lengths in scene depths, so every setting that is a length (the camera's shift
   bound, the clearance, the slabs' thickness, the weights of the depth, smoothness and overlap terms) is a share of
   the scene's depth and means the same in any scene.
2. `world(...)`, after gravity: Z and everything the steps made multiplied by the scale gravity measured from free falls
   (`gravity.direction`, `flight.scale`), so dynamics works in metres, as the simulator's gravity does.

`ScaledZ(Z, s)` is Z with its point map and its camera's positions multiplied by s (a `ZView`; Z itself is read-only).
The step record keys Z by its folder, so the view pickles as (Z, s): steps on it never reuse a result of the original.
"""
import types

import numpy as np

from physcoder.data import Z as _ZClass
from physcoder.scene import Camera, Piece, Shape


class ZView:
    """A view of Z that changes some of its arrays (a wrapper; Z itself is read-only). Z's methods run on the view, so
    `observe` and the rest see what the view changes; everything else is the wrapped Z's. Views nest. A view pickles as
    its wrapped Z and its own settings (`_settings`), so the step record never reuses a result of the original."""

    _own = ("base",)

    def _root_type(self):
        z = self
        while isinstance(z, ZView):
            z = z.base
        return type(z)

    def __getattr__(self, name):
        if name in type(self)._own or name.startswith("_cache"):
            raise AttributeError(name)
        attribute = getattr(self._root_type(), name, None)
        if isinstance(attribute, types.FunctionType):    # Z's methods, run on the view
            return types.MethodType(attribute, self)
        return getattr(self.base, name)

    def __getstate__(self):
        return {k: getattr(self, k) for k in type(self)._own}

    def __setstate__(self, state):
        self.__dict__.update(state)


class ScaledZ(ZView):
    """Z with every length multiplied by `scale_factor`: its point map and its camera's positions."""

    _own = ("base", "scale_factor")

    def __init__(self, base, s: float):
        while isinstance(base, ScaledZ):                 # a rescaled ScaledZ: one wrapper, the factors multiplied
            s, base = s * base.scale_factor, base.base
        self.base, self.scale_factor = base, float(s)

    @property
    def points(self):
        if "_cache_points" not in self.__dict__:
            p = np.asarray(self.base.points, dtype=np.float32) * np.float32(self.scale_factor)
            p.flags.writeable = False
            self._cache_points = p
        return self._cache_points

    @property
    def camera(self):
        if "_cache_camera" not in self.__dict__:
            self._cache_camera = camera(self.base.camera, self.scale_factor)
        return self._cache_camera


def scene_depth(Z) -> float:
    """The median camera depth of Z's points at its first observation, in Z's units."""
    E = np.asarray(Z.camera.extrinsics)[0]
    d = np.asarray(Z.points[0], dtype=np.float64) @ E[2, :3] + E[2, 3]
    ok = np.isfinite(d) & (d > 0) & (np.asarray(Z.points_conf[0]) > 0)
    return float(np.median(d[ok]))


def normalise(Z):
    """Z rescaled so its median depth is 1."""
    return ScaledZ(Z, 1.0 / scene_depth(Z))


def camera(cam: Camera, s: float) -> Camera:
    """The same cameras with their positions (the world-to-camera translations) multiplied by s."""
    E = np.array(cam.extrinsics, dtype=np.float64)
    E[:, :3, 3] *= s
    return Camera(cam.intrinsics, E, cam.height, cam.width, cam.frames, cam.factor, cam.corners)


def _piece(p: Piece, s: float, static: bool) -> Piece:
    if not static:                                       # a dynamic shape is in its unit frame
        return p
    if p.kind == "plane":                                # n . x <= c about the origin: c scales
        return Piece("plane", points=[*p.points[:3], float(p.points[3]) * s])
    if p.kind == "hull":
        return Piece("hull", points=p.points * s)
    return Piece(p.kind, size=p.size * s)


def shape(sh: Shape, s: float) -> Shape:
    """A static shape (in the world frame at its real size) rescaled about the world's origin; a dynamic one unchanged
    (its size is its scale)."""
    if not sh.static:
        return sh
    return Shape(sh.label, (sh.visual[0] * s, sh.visual[1]), [_piece(p, s, True) for p in sh.collision], static=True)


def poses(q: dict, s: float) -> dict:
    """{label: (T, 7) position and quaternion}: positions multiplied by s."""
    out = {}
    for label, v in q.items():
        v = np.array(v, dtype=np.float64)
        v[..., :3] *= s
        out[label] = v
    return out


def world(Z, s, statics, shapes, scales, camera_, filled, refined):
    """Everything the steps up to gravity made, rescaled by s: (Z, statics, shapes, scales, camera, filled, refined)."""
    if s == 1.0:
        return Z, statics, shapes, scales, camera_, filled, refined
    return (ScaledZ(Z, s), [shape(x, s) for x in statics], [shape(x, s) for x in shapes],
            {b: float(v) * s for b, v in scales.items()}, camera(camera_, s), poses(filled, s), poses(refined, s))


assert not issubclass(ZView, _ZClass)                  # the step record must not key it by Z's folder alone
