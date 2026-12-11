"""Step 7, gravity: which way gravity pulls, the scale to metres, and the world frame.

By default gravity pulls against the ground's normal n (the `surfaces` step's plane, n . x <= c). Where a body flies
free, nothing but gravity acts on it, so its centre of mass moves on a parabola that bends the way gravity pulls.

1. Flights (`clearances`, `flights`): a body is clear at an observation when every other object, static or not, is
   farther than CLEARANCE from it, in extrapolate's poses at vis_ref_glob's scales (`gap`: a lower bound on the
   distance between the convex hulls of two objects' collision pieces). A run of at least MIN_FLIGHT observations in a
   row where a body is clear and vis_ref_glob posed it is a flight. Its centre of mass, from vis_ref_glob's poses, is
   fitted over Z's observation times with a parabola. The flight counts when its path bends away from a straight line
   by at least MIN_BEND of the body's size, and the parabola fits it to within MAX_MISS of its size (rms): a body at
   rest or gliding along something the scene lacks doesn't bend, and one pushed along a curve isn't on a parabola.
   Bodies Z marks as static scenery (`Z.body(label).role`) aren't searched for flights; they are still obstacles.
2. The flight direction (`flight_direction`): one constant acceleration fitted to every counted flight together by
   least squares, each flight with its own start position and velocity; its direction.
3. The choice (SOURCE): "ground", -n, against the ground's normal; or "flight", the flight direction, and -n where no
   flight counts.
4. The scale (`flight.scale`): free falls fitted to the masks give the factor that brings the world to metres.
5. The world frame (`world`, called after `direction`): z along the ground's normal (-down by default), the origin on the
   ground plane at the middle of its points' extent; the camera, the static shapes and the poses move into it, and the
   ground becomes the plane z = 0, which the simulator takes.

The step is `direction(Z, shapes, scales, filled, refined, camera, max_tilt_deg=flight.THETA_MAX_DEG)`: collision's
shapes, vis_ref_glob's scales, extrapolate's poses (`filled`), vis_ref_glob's (`refined`) and its camera; `max_tilt_deg`
decides which fall segments are kept as falls (`flight`'s module docstring says what it does and when to change it).
Returns (down, scale): down ((3,), a unit vector in the current frame, Z's: the direction gravity pulls), and scale, the factor the world
is multiplied by to be in metres (`rescale.world`); 1 when no fall counts, which leaves the scene's median depth at
1 m.

Diagnostics: "down", the direction written, where it came from, and its `tilt_deg` from -n; "flight", the flight
direction, its `tilt_deg` from -n, how many flights and observations it rests on, and its fit's rms (m); "flights", per
body, each flight's first and last observation, its own direction's `tilt_deg`, its `bend` and `miss` (shares of the
body's size) and whether it counted; "clear", per body, how many observations it is clear in; "scale", the factor
returned and how many fall segments were fitted and counted; "flights_2d", `flight.scale`'s report per segment.
"""
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from physcoder.record import note, step

from . import flight
from .geometry import gap, hull, outline, placed

SOURCE = "ground"
"""Where `down` comes from: "ground" (-n, against the ground's normal) or "flight" (the flight direction; -n without one)."""

CLEARANCE = 0.004
"""A body is clear of another object when they are farther apart than this (scene depths)."""

MIN_FLIGHT = 5
"""A flight is at least this many observations in a row."""

MIN_BEND, MAX_MISS = 0.01, 0.02
"""A flight counts when its path bends away from a straight line by at least MIN_BEND of the body's size, and a parabola
fits it to within MAX_MISS of its size (rms)."""

MINUS_Z = np.array([0.0, 0.0, -1.0])


def ground_of(shapes):
    """(n (3,), c, origin (3,)) of the ground's plane among `shapes` (its "plane" piece, n . x <= c; the origin, the
    middle of its drawn square), or None without a ground."""
    for s in shapes:
        for p in s.collision:
            if s.static and p.kind == "plane":
                return np.asarray(p.points[:3]), float(p.points[3]), np.asarray(s.visual[0], dtype=np.float64).mean(0)
    return None


# 1. Flights

def clearances(shapes, scales, poses):
    """{body: (T,)} each body's distance from the nearest other object at each observation (a lower bound, m; negative:
    overlapping), at `poses` ({body: (T, 7)}, world)."""
    bodies = [s for s in shapes if not s.static]
    ground = [s.label for s in shapes if s.static and any(p.kind == "plane" for p in s.collision)]
    own = {s.label: hull(outline(s)) for s in shapes if s.label not in ground}
    hulls = {s.label: placed(s, scales[s.label], poses[s.label]) for s in bodies}    # each observation's hull, world
    out = {}
    for s in bodies:
        mine = hulls[s.label]
        near = np.full(len(mine), np.inf)
        for other in shapes:
            if other.label == s.label:
                continue
            for t, at in enumerate(mine):
                if other.label in ground:
                    n, c, _ = ground_of([other])
                    g = (at[0] @ n - c).min()
                else:
                    g = gap(at, own[other.label] if other.static else hulls[other.label][t])
                near[t] = min(near[t], g)
        out[s.label] = near
    return out


def centre_of_mass(shape):
    """(3,) the centre of mass of a body's collision pieces at uniform density, in its unit frame (a primitive is
    centred on the origin)."""
    pieces = [trimesh.convex.convex_hull(p.points) for p in shape.collision if p.kind == "hull"]
    if not pieces:
        return np.zeros(3)
    volumes = np.array([h.volume for h in pieces])
    return (volumes[:, None] * np.array([h.center_mass for h in pieces])).sum(0) / volumes.sum()


def flights(times, refined, clear, shape, scale):
    """A body's flights: runs of at least MIN_FLIGHT observations where it is posed (`refined` (T, 7), NaN where not)
    and `clear` (T,). Each is {"observations", "tau" (s from its first), "centre" (its centre of mass, world),
    "direction" (its own parabola's), "bend" (how far the parabola strays from a straight line), "miss" (the parabola's
    rms), both shares of the body's size, and "counts"}."""
    com, outer = centre_of_mass(shape), outline(shape)
    size = scale * float((outer.max(0) - outer.min(0)).max())
    q = np.asarray(refined, dtype=np.float64)
    usable = np.isfinite(q).all(1) & np.asarray(clear)
    out, t = [], 0
    while t < len(usable):
        end = t
        while end < len(usable) and usable[end]:
            end += 1
        if end - t >= MIN_FLIGHT:
            k = np.arange(t, end)
            centre = q[k, :3] + scale * Rotation.from_quat(q[k, 3:]).as_matrix() @ com
            tau = times[k] - times[k[0]]
            parabola = np.stack([np.ones_like(tau), tau, tau ** 2 / 2], 1)
            c = np.linalg.lstsq(parabola, centre, rcond=None)[0]
            bend = float(np.linalg.norm(c[2]) * tau[-1] ** 2 / 8 / size)         # its middle, off the chord
            miss = float(np.sqrt(np.mean(np.sum((parabola @ c - centre) ** 2, 1))) / size)
            out.append({"observations": k, "tau": tau, "centre": centre, "bend": bend, "miss": miss,
                        "counts": bend >= MIN_BEND and miss <= MAX_MISS,
                        "direction": c[2] / np.linalg.norm(c[2]) if np.linalg.norm(c[2]) > 0 else np.full(3, np.nan)})
        t = max(end, t + 1)
    return out


# 2. The flight direction

def flight_direction(found):
    """(the direction (3,) of one constant acceleration fitted to every flight in `found` together, each with its own
    start position and velocity, and the fit's rms (m)); (None, None) without a flight."""
    if not found:
        return None, None
    A = np.zeros((sum(len(f["tau"]) for f in found), 1 + 2 * len(found)))
    row = 0
    for k, f in enumerate(found):
        n = len(f["tau"])
        A[row:row + n, 0] = f["tau"] ** 2 / 2
        A[row:row + n, 1 + 2 * k] = 1.0
        A[row:row + n, 2 + 2 * k] = f["tau"]
        row += n
    Y = np.concatenate([f["centre"] for f in found])
    c = np.linalg.lstsq(A, Y, rcond=None)[0]
    return c[0] / np.linalg.norm(c[0]), float(np.sqrt(np.mean(np.sum((A @ c - Y) ** 2, 1))))


def tilt(direction, down=MINUS_Z):
    """The angle (deg) between a direction and `down` (-n)."""
    return round(float(np.degrees(np.arccos(np.clip(np.asarray(direction) @ down, -1, 1)))), 2)


@step
def direction(Z, shapes, scales, filled, refined, camera, max_tilt_deg=flight.THETA_MAX_DEG):
    """(down, scale): the direction gravity pulls (world) and the factor to metres (module docstring)."""
    if SOURCE not in ("ground", "flight"):
        raise ValueError(f"SOURCE must be 'ground' or 'flight', not {SOURCE!r}")
    times = np.asarray(Z.observation_times, dtype=np.float64)
    ground = ground_of(shapes)
    against = MINUS_Z if ground is None else -ground[0]                 # against the ground's normal
    near = clearances(shapes, scales, filled)
    counted = []
    report = {}
    for s in shapes:
        if not s.static and Z.body(s.label).role != "static":
            found = flights(times, refined[s.label], near[s.label] > CLEARANCE, s, scales[s.label])
            counted += [f for f in found if f["counts"]]
            report[s.label] = [{"observations": [int(f["observations"][0]), int(f["observations"][-1])],
                                "tilt_deg": tilt(f["direction"], against), "bend": round(f["bend"], 3),
                                "miss": round(f["miss"], 4), "counted": f["counts"]} for f in found]
    bend, rms = flight_direction(counted)
    if SOURCE == "flight" and bend is not None:
        down, source = bend, "flight"
    else:
        down, source = against, "ground" if SOURCE == "ground" else "ground: no flight counts"
    fitted, flights_2d = flight.scale(Z, shapes, scales, refined, camera, near, down, max_tilt_deg)
    scale = 1.0 if fitted is None else fitted
    note("down", {"source": source, "vector": np.round(down, 4).tolist(), "tilt_deg": tilt(down, against)})
    note("flight", "none counts" if bend is None else
         {"direction": np.round(bend, 4).tolist(), "tilt_deg": tilt(bend, against), "flights": len(counted),
          "observations": sum(len(f["tau"]) for f in counted), "rms_m": round(rms, 4)})
    note("scale", {"applied": round(scale, 4),
                   "segments": sum(len(v) for v in flights_2d.values()),
                   "counted": sum(r["counts"] for v in flights_2d.values() for r in v)})
    note("flights_2d", flights_2d)
    note("flights", report)
    note("clear", {b: int((d > CLEARANCE).sum()) for b, d in near.items()})
    return down, scale


# 5. The world frame

def frame(shapes):
    """(4, 4) the current frame -> the world frame: z along the ground's normal, the origin the middle of the ground."""
    from .surfaces import plane_axes
    n, _, o = ground_of(shapes)
    F = np.eye(4)                                          # the world frame, in the current one
    F[:3, :3], F[:3, 3] = plane_axes(n), o
    return np.linalg.inv(F)


def _moved(shape, T):
    """A static shape (current frame) in the world frame; the ground's plane becomes z = 0."""
    from physcoder.scene import Piece, Shape
    R, t = T[:3, :3], T[:3, 3]
    pieces = []
    for p in shape.collision:
        if p.kind == "plane":
            n = R @ p.points[:3]
            pieces.append(Piece("plane", points=[*n, float(p.points[3] + n @ t)]))
        elif p.kind == "hull":
            pieces.append(Piece("hull", points=p.points @ R.T + t))
        else:
            raise ValueError(f"{shape.label}: a static {p.kind} can't be moved; give static shapes as hulls")
    return Shape(shape.label, (np.asarray(shape.visual[0]) @ R.T + t, shape.visual[1]), pieces, static=True)


def world(statics, shapes, camera, filled, refined, down):
    """Everything made so far in the world frame (module docstring, 5): (statics, shapes, camera, filled, refined, down).
    A dynamic shape is in its own unit frame and stays as it is."""
    from scipy.spatial.transform import Rotation
    from physcoder.scene import Camera
    T = frame(statics)
    R = T[:3, :3]
    move = lambda s: _moved(s, T) if s.static else s

    def poses(q):
        out = {}
        for b, v in q.items():
            v = np.array(v, dtype=np.float64)
            ok = np.isfinite(v).all(-1)
            v[ok, :3] = v[ok, :3] @ R.T + T[:3, 3]
            v[ok, 3:] = (Rotation.from_matrix(R) * Rotation.from_quat(v[ok, 3:])).as_quat()
            out[b] = v
        return out

    E = np.asarray(camera.extrinsics, dtype=np.float64) @ np.linalg.inv(T)
    return ([move(s) for s in statics], [move(s) for s in shapes],
            Camera(camera.intrinsics, E, camera.height, camera.width, camera.frames, camera.factor, camera.corners),
            poses(filled), poses(refined), R @ np.asarray(down, dtype=np.float64))
