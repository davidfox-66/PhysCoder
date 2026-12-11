"""Step 8, dynamics: every body's initial state and the free material values, fitted by simulating.

Single shooting by CMA-ES: each candidate, an initial state for every searched body and values for the materials (the
static objects' too), is simulated from t = 0, gravity pulling along the gravity step's `down`, and drawn through the
camera's first view, as E draws it.
FREE_MATERIALS says which material values are searched (by default the mass, the sliding friction and the contact's
damping ratio); MATERIAL_SEEDS where each starts, MATERIAL_BOUNDS how far it may go, and MATERIAL_PRIORS what it is pulled
towards. Every other value stays at the simulator's default.

1. Initialisation: each body's pose at the first observation (extrapolate's) and its velocities by finite
   differences of its first two poses (`seeds`), or an earlier fit's result (`start`); the state step sizes, from how
   much the trajectories move between observations (`steps`); the simulator's default materials with MATERIAL_SEEDS
   applied (`seed_materials`), or the start's; and which bodies are round, so their orientation can't be seen
   (`is_round`).
2. Loss (`loss`):
   - w_pixel times the pixel loss (`losses.pixel`) of the rollout, every searched body drawn together: every
     frame_step-th observation up to the horizon (`scored_frames`), drawn at 1/draw_scale resolution. With w_pixel 0
     nothing is drawn: the candidates are only simulated, which is much cheaper;
   - w_pose times the pose term (`losses.pose_distance`) to vis_ref_glob's poses, over the observations where it
     has them: (|dp| / the body's size)^2 + angle^2, the size its longest side, the angle left out for round bodies;
   - W_PRIOR times each prior's squared z-score (`prior`).
   A candidate the simulator flags as invalid (it blew up, a body left the scene, or its materials can't be
   simulated) gets INVALID_LOSS.
3. Search (`search`): CMA-ES over each searched body's position, rotation, linear and angular velocity, in units of
   the steps, and the free material values that have an effect (`space`, `decode`); the best candidate seen wins.

Known behaviour: the pixel loss charges a body drawn nowhere less than one drawn in the wrong place, so a body whose
motion the simulation can't match can be pushed out of view; the pose term resists that. A body seen in few of the
scored observations, or only as a sliver, barely moves the loss, so its state is weakly constrained. A material value
the video doesn't constrain wanders within its bounds: it shows in "at_bounds", or as a value that changes between
runs; give it a prior or tighter bounds.

The steps:
- `fit(Z, shapes, scales, camera, down, filled, refined, ...)`: collision's shapes; vis_ref_glob's scales, camera and
  poses (`refined`); gravity's down; extrapolate's poses (`filled`). Returns (states ({body: (q (7,), qd (6,))} for
  every dynamic body, world, at t = 0), materials (physcoder.scene.Materials, a row for every object)). Its other arguments
  make one call one phase of a fit (their defaults are the settings below):
  - `start`: (states, materials), an earlier call's result, to start from instead of extrapolate's poses and the
    seeded materials. A new CMA-ES run starts there, `sigma0` deciding how far it reaches; it doesn't resume the
    earlier run's search distribution.
  - `bodies`: search only these dynamic bodies (a subproblem). The model then holds only them and the static
    objects; the other bodies occlude where they are seen nearer (`Z.observe`'s "occluders"), and their states and rows
    are returned as they started.
  - `rows`: the objects whose material rows are searched. None: every row when every body is searched, else only
    `bodies`' own, so that two subproblems never both move a static object's friction.
  - `horizon`: score only the observations at most this many seconds after the first.
  - `w_pixel`: the pixel loss's weight; 0 fits the poses alone (with w_pose above 0), simulating without drawing.
  - `generations`, `population`, `sigma0`, `seed`, `time_limit_s`, `free`, `w_pose`, `frame_step`, `draw_scale`:
    the search's and the loss's settings for this call.
- `groups(Z, shapes, scales, filled, clearance=GROUP_CLEARANCE)`: the dynamic bodies in groups that never come near
  each other: two bodies are in one group when, in extrapolate's poses, they come within `clearance` (m) of each other
  at any observation (a lower bound on the distance between their hulls, `geometry.gap`). Static objects join
  nothing: they never move, so two bodies only interact if they touch each other. Returns a list of lists of labels,
  in shapes' order.
- `merge(groups, parts)`, plain code: the `fit` results of separate groups as one result: each group's states and its
  own material rows from its part; every other row from the first part.

Masses are searched relative to the first searched body's, which stays where it starts: one factor on every mass
changes nothing.

Diagnostics of `fit`: "seeds", each searched body's starting speed (m/s), and "rotation_free"; "phase", what this
call searched (bodies, material rows, horizon, observations scored, whether it started from `start`); "search", the
loss at the start and at the end (under this call's loss: losses of calls with different settings don't compare; E
does), how many values were searched, the share of candidates the simulator flagged, and the values with no effect
under the simulator's settings; "materials", every value found; "at_bounds", the values that ended at a bound;
"trace", the best loss per generation. A trace still falling at the end wants more generations; one flat from early on
points at the seed or the search space. E scores the result when the reconstruction is submitted (feedback_table.tsv
in the run's folder). Of `groups`: "closest", each pair's closest approach (m), and "groups".
"""
import itertools
import time

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits

from physcoder import config
from physcoder.record import note, step
from physcoder.scene import Camera, Materials, SceneModel

from .geometry import gap, placed
from . import losses
from . import pose as pose_step

W_POSE = 0.1
"""Weight of the pose term against the pixel loss (`fit`'s `w_pose` default)."""

DEPTH_WEIGHT = 10.0
"""The pixel loss's depth weight here (`losses.pixel`'s `depth_weight`), with depth in metres."""

FREE_MATERIALS = ("mass", "friction[0]", "solref[1]")
"""The material values searched (`fit`'s `free` default), of those whose parameter is free in the simulator's table
(`physcoder.config.simulator_for`) and that the simulator's settings give an effect (`acting`): a parameter's name means
every value of each row; `name[i]` one element of a vector parameter. Every value in MATERIAL_BOUNDS can be searched,
e.g. ("mass", "mass_spread", "com_offset", "linear_damping", "angular_damping", "friction[0]", "friction[1]",
"friction[2]", "solref[0]", "solref[1]", "solimp[0]", ..., "solimp[4]", "margin", "gap"). solmix and priority, which
only choose how two shapes' values combine when combine is "mujoco", aren't searched."""

MATERIAL_SEEDS = {}
"""{value: start} replacing the simulator's default for every row, in the units of MATERIAL_BOUNDS' values. Unused by a
call given `start`, which starts from its materials."""

MATERIAL_BOUNDS = {
    "mass": (0.05, 20.0), "mass_spread": (0.25, 4.0), "com_offset": (-0.25, 0.25),
    "linear_damping": (0.0, 2.0), "angular_damping": (1e-4, 5.0),
    "friction[0]": (1e-4, 2.0), "friction[1]": (1e-6, 0.05), "friction[2]": (1e-7, 0.01),
    "solref[0]": (None, 0.5), "solref[1]": (None, 4.0),
    "solimp[0]": (0.01, 0.9999), "solimp[1]": (0.01, 0.9999), "solimp[2]": (1e-5, 0.05), "solimp[3]": (0.01, 0.99),
    "solimp[4]": (1.0, 6.0),
    "margin": (0.0, 0.1), "gap": (0.0, 0.1),
}
"""Search bounds, physical units except the lengths in SCALED. A value whose lower bound is above 0 is searched in
log space, the others linearly. solref[0]'s lower bound None is twice the simulator's step; solref[1]'s, the smallest
damping ratio whose contact spans 15 of the simulator's steps (`damping_floor`), which `decode` also applies to each
candidate's own time constant and impedance."""

SCALED = ("com_offset", "margin", "gap")
"""Lengths whose bounds and priors are fractions of a scale: com_offset of its body's, margin and gap of the smallest
body's."""

MATERIAL_PRIORS = {}
"""{value: (centre, sd)}: a Gaussian pull on the value, in the units of its bounds; sd in natural-log units for a
value searched in log space. None by default: every searched value is free within its bounds."""

W_PRIOR = 0.01
"""Weight of each prior's squared z-score against the pixel loss."""

POPULATION, GENERATIONS, SEED, TIME_LIMIT_S = 64, 300, 0, None
"""CMA-ES's population, most generations and seed; the search stops after TIME_LIMIT_S seconds if not None (`fit`'s
defaults). The simulator runs a generation's candidates on a pool of one thread per CPU core (`physcoder.session status` says how many),
so a generation's time stays about the same up to that many candidates, and grows in proportion to the population beyond it."""

SIGMA0, SIGMA_MATERIALS, SIGMA_LINEAR = 0.5, 2.0, 0.5
"""CMA-ES's first step (`fit`'s `sigma0` default), in units of the state steps (`steps`), of SIGMA_MATERIALS (natural
log) for material values searched in log space, and of SIGMA_LINEAR times their bounds' range for those searched
linearly."""

FRAME_STEP, DRAW_SCALE = 4, 2
"""The search scores every FRAME_STEP-th observation, drawn at 1/DRAW_SCALE resolution (`fit`'s defaults)."""

GROUP_CLEARANCE = 0.05
"""`groups`: two bodies that come within this distance (m) of each other at any observation are in one group."""

ROUND_TOLERANCE = 0.02
"""A mesh counts as round (its orientation can't be seen) when the distances of points on its surface from its centre
vary by less than this fraction (their standard deviation over their mean)."""

INVALID_LOSS = 1e6
"""The loss of a candidate the simulator flags. CMA-ES ranks candidates, so it only has to be above every valid loss,
which can be large when the seed is far off."""


# 1. Initialisation

def is_round(shape):
    """Whether the body's mesh is a sphere: points sampled on its surface are all about the same distance from its
    centre (ROUND_TOLERANCE). Its vertices alone won't do: a cube's corners are all the same distance."""
    mesh = trimesh.Trimesh(*shape.visual, process=False)
    points = np.asarray(trimesh.sample.sample_surface(mesh, 2000, seed=0)[0])
    r = np.linalg.norm(points - mesh.bounds.mean(axis=0), axis=1)
    return bool(r.std() / r.mean() < ROUND_TOLERANCE)


def seeds(Z, filled, bodies):
    """(q (B, 7), qd (B, 6)): each of `bodies`' pose at the first observation, and its linear and angular velocity
    from its first two poses (world)."""
    dt = float(Z.observation_times[1] - Z.observation_times[0])
    q, qd = np.zeros((len(bodies), 7)), np.zeros((len(bodies), 6))
    for i, b in enumerate(bodies):
        P = np.asarray(filled[b], dtype=np.float64)
        q[i] = P[0]
        q[i, 3:] /= np.linalg.norm(q[i, 3:])
        qd[i, :3] = (P[1, :3] - P[0, :3]) / dt
        qd[i, 3:] = (Rotation.from_quat(P[1, 3:]) * Rotation.from_quat(P[0, 3:]).inv()).as_rotvec() / dt
    return q, qd


def steps(Z, filled, bodies):
    """The state steps: the mean change between neighbouring observations over each of `bodies`' trajectories, with
    floors that keep a still body searchable."""
    t = np.asarray(Z.observation_times, dtype=np.float64)
    dpos, drot, dlin, dang = [], [], [], []
    for b in bodies:
        P = np.asarray(filled[b], dtype=np.float64)
        rot = Rotation.from_quat(P[:, 3:])
        rel = (rot[1:] * rot[:-1].inv()).as_rotvec()
        lin = np.gradient(P[:, :3], t, axis=0)
        ang = np.vstack([rel / np.diff(t)[:, None], rel[-1:] / (t[-1] - t[-2])])
        dpos += list(np.linalg.norm(np.diff(P[:, :3], axis=0), axis=1))
        drot += list(np.linalg.norm(rel, axis=1))
        dlin += list(np.linalg.norm(np.diff(lin, axis=0), axis=1))
        dang += list(np.linalg.norm(np.diff(ang, axis=0), axis=1))
    return {"position": max(float(np.mean(dpos)), 1e-3), "rotation": max(float(np.mean(drot)), 1e-2),
            "velocity": max(float(np.mean(dlin)), 1e-2), "angular_velocity": max(float(np.mean(dang)), 1e-1)}


def acting(text, table):
    """Whether a material value has an effect under the simulator's settings (`table`, `physcoder.config.simulator_for`):
    friction's torsional value needs condim 4 or 6, its rolling value condim 6."""
    name, element = _selector(text)
    condim = table["condim"]["default"]
    return name != "friction" or element in (None, 0) or (element == 1 and condim >= 4) or condim == 6


def damping_floor(m, step):
    """The smallest damping ratio of each row whose contact, with its time constant and dmax, spans 15 steps."""
    return 15.0 * step / (2 * np.pi * m.solimp[..., 1] * m.solref[..., 0])


def seed_materials(Z, shapes):
    """(the simulator's default materials with MATERIAL_SEEDS applied, the bounds with None resolved, the simulator's
    step): solref[0]'s lower bound None becomes twice the step; solref[1]'s, the seed's `damping_floor`."""
    m = Materials.default(shapes, Z.dataset)
    for text, value in MATERIAL_SEEDS.items():
        name, element = _selector(text)
        values = getattr(m, name).copy()
        if element is None:
            values[...] = value
        else:
            values[..., element] = value
        setattr(m, name, values)
    step = config.simulator_for(Z.dataset)["step"]["default"]
    bounds = dict(MATERIAL_BOUNDS)
    if bounds.get("solref[0]", (0, 0))[0] is None:
        bounds["solref[0]"] = (2 * step, bounds["solref[0]"][1])
    if bounds.get("solref[1]", (0, 0))[0] is None:
        bounds["solref[1]"] = (float(damping_floor(m, step).min()), bounds["solref[1]"][1])
    return m, bounds, step


def space(bodies, q_seed, qd_seed, m_seed, free, bounds, unit_steps, scales, step, rows=None):
    """The search space: a search vector X holds, per body, position (3), a rotation vector applied to the seed
    orientation (3), linear velocity (3) and angular velocity (3), in units of the state steps; then each free material
    value of the objects `rows` (None: every row): its natural log in units of SIGMA_MATERIALS if its lower bound is
    above 0, else the value itself in units of SIGMA_LINEAR times its bounds' range, within its bounds. The first
    searched body's mass isn't searched. X = 0 is the seed, clipped into the bounds."""
    m = m_seed.copy()
    slots, limits = [], [(-1e3, 1e3)] * (12 * len(bodies))
    searched = lambda label: rows is None or label in rows
    first_mass = next((b for b in m.rows("mass") if searched(b)), None) if "mass" in m.names else None
    for text in free:
        name, element = _selector(text)
        values = getattr(m, name)
        width = values.shape[1] if values.ndim > 1 else 1
        elements = [element] if element is not None else ([None] if width == 1 else range(width))
        for r, label in enumerate(m.rows(name)):
            if not searched(label) or (name == "mass" and label == first_mass):
                continue
            scale = (scales[label] if name == "com_offset" else min(scales.values())) if name in SCALED else 1.0
            low, high = (v * scale for v in bounds[text])
            for e in elements:
                seed = float(np.clip(_material(m, name, r, e), low, high))
                _put(m, name, r, e, seed)
                log = low > 0
                unit, at = (SIGMA_MATERIALS, np.log(seed)) if log else (SIGMA_LINEAR * (high - low), seed)
                ends = (np.log(low), np.log(high)) if log else (low, high)
                centre_sd = MATERIAL_PRIORS.get(text)
                if centre_sd is not None:
                    centre, sd = centre_sd
                    centre_sd = (np.log(centre), sd) if log else (centre * scale, sd * scale)
                slots.append({"text": text, "name": name, "row": r, "label": label, "element": e, "log": log,
                              "unit": unit, "at": at, "prior": centre_sd})
                limits.append(((ends[0] - at) / unit, (ends[1] - at) / unit))
    unit = np.array([unit_steps["position"]] * 3 + [unit_steps["rotation"]] * 3 + [unit_steps["velocity"]] * 3
                    + [unit_steps["angular_velocity"]] * 3)
    return {"bodies": list(bodies), "q": q_seed, "qd": qd_seed, "materials": m, "unit": unit, "step": step,
            "slots": slots, "bounds": np.array(limits, dtype=np.float64).reshape(-1, 2)}


def decode(space, X):
    """Search vectors X (P, dim) -> (q (P, B, 7), qd (P, B, 6), Materials with P candidates). A gap above its
    margin is lowered to it (it would never let the contact act), and each damping ratio raised to its row's
    `damping_floor`."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    P, B = len(X), len(space["bodies"])
    q, qd = np.repeat(space["q"][None], P, 0), np.repeat(space["qd"][None], P, 0)
    rot_seed = Rotation.from_quat(space["q"][:, 3:])
    for i in range(B):
        z = X[:, 12 * i:12 * i + 12] * space["unit"]
        q[:, i, :3] = space["q"][i, :3] + z[:, 0:3]
        q[:, i, 3:] = (Rotation.from_rotvec(z[:, 3:6]) * rot_seed[i]).as_quat()
        qd[:, i, :3] = space["qd"][i, :3] + z[:, 6:9]
        qd[:, i, 3:] = space["qd"][i, 3:] + z[:, 9:12]
    m = space["materials"].batch(P)
    for j, s in enumerate(space["slots"]):
        u = s["at"] + X[:, 12 * B + j] * s["unit"]
        _put(m, s["name"], s["row"], s["element"], np.exp(u) if s["log"] else u, batched=True)
    m.gap = np.minimum(m.gap, m.margin)
    m.solref[..., 1] = np.maximum(m.solref[..., 1], damping_floor(m, space["step"]))
    return q, qd, m


def movers(shapes):
    """The labels of the dynamic objects, in order: the bodies whose states are searched. Static ones (the surfaces,
    and Z's static bodies when the collision step holds them still) never move; their materials are still searched."""
    return [s.label for s in shapes if not s.static]


# 2. Loss

def scored_frames(Z, frame_step, horizon=None):
    """The observations the loss scores: every `frame_step`-th, up to `horizon` seconds after the first."""
    frames = np.arange(0, Z.n_obs, frame_step)
    if horizon is not None:
        t = np.asarray(Z.observation_times, dtype=np.float64)
        frames = frames[t[frames] - t[0] <= horizon + 1e-9]
    if len(frames) < 2:
        raise ValueError(f"horizon {horizon} s with frame_step {frame_step} scores {len(frames)} observation(s); "
                         "the loss needs at least 2")
    return frames


def prepare(Z, shapes, scales, camera, down, refined, rotation_free, q_seed, qd_seed, m_seed, frames, draw_scale,
            draw=True):
    """What the search simulates, draws and compares: the model (the objects `shapes`, simulated from the seeds,
    reported at the observations `frames` and drawn through the camera's first view at 1/draw_scale resolution), the
    observations it is compared with (the pixels of bodies the model doesn't hold left out), and the pose term's target
    (vis_ref_glob's poses there, NaN where unposed), rotation weights and each body's size. Without `draw`, no observations (the
    loss draws nothing)."""
    first = Camera(np.repeat(camera.intrinsics[:1], len(frames), 0), np.repeat(camera.extrinsics[:1], len(frames), 0),
                   camera.height, camera.width, frames=frames).scaled(draw_scale)
    model = SceneModel(shapes, scales, first, states={0.0: (q_seed, qd_seed)}, materials=m_seed,
                       times=np.asarray(Z.observation_times, dtype=np.float64)[frames], dataset=Z.dataset, down=down)
    held = [s.label for s in model.static if s.label in Z.bodies]
    return {"model": model, "obs": Z.observe(model.labels, first, static=held) if draw else None,
            "target": np.stack([np.asarray(refined[b], dtype=np.float64)[frames] for b in model.labels], 1),
            "rot_weight": np.array([0.0 if b in rotation_free else 1.0 for b in model.labels]),
            "length": np.array([pose_step.size_of(s, scales[s.label]) for s in model.dynamic])}


def loss(prep, q, qd, m, w_pose, w_pixel=1.0):
    """(P,) w_pixel x the pixel loss plus w_pose x the pose term, for P candidates' initial states q (P, B, 7),
    qd (P, B, 6) and materials m; INVALID_LOSS for a candidate the simulator flags. With w_pixel 0 nothing is drawn."""
    if w_pixel:
        pred = prep["model"](states={0.0: (q, qd)}, materials=m)
        L = w_pixel * losses.pixel(pred, prep["obs"], depth_weight=DEPTH_WEIGHT).cpu().numpy().astype(np.float64)
    else:
        pred = prep["model"].trajectory(states={0.0: (q, qd)}, materials=m)
        L = np.zeros(len(q))
    if w_pose:
        L = L + w_pose * losses.pose_distance(pred["q"], prep["target"], prep["length"],
                                              prep["rot_weight"]).cpu().numpy()
    L[~np.asarray(pred["valid"])] = INVALID_LOSS
    return np.nan_to_num(L, nan=INVALID_LOSS)


def prior(space, X):
    """(P,) W_PRIOR times the sum of the priors' squared z-scores (MATERIAL_PRIORS), for search vectors X."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    out, B = np.zeros(len(X)), len(space["bodies"])
    for j, s in enumerate(space["slots"]):
        if s["prior"] is not None:
            centre, sd = s["prior"]
            out += ((s["at"] + X[:, 12 * B + j] * s["unit"] - centre) / sd) ** 2
    return W_PRIOR * out


# 3. Search

def search(Z, shapes, scales, camera, down, filled, refined, rotation_free, q_seed, qd_seed, m_seed, rows, frames,
           generations, population, sigma0, seed, time_limit_s, free, w_pose, draw_scale, w_pixel=1.0):
    """CMA-ES over the initial state of every dynamic body in `shapes` and every material value with an effect of the
    objects `rows` (None: all), from q_seed, qd_seed and m_seed (rows as Materials.default(shapes) has them); the best
    candidate seen wins.

    Returns {"states" ({body: (q, qd)}), "materials" (Materials), "found" ({value: {row: value(s)}}), "at_bounds"
    (the values found at a bound), "seed_loss", "loss" (priors included), "trace" (the best loss per generation),
    "generations", "seconds", "searched" (how many values), "invalid" (the share of candidates the simulator flagged),
    "free_materials", "no_effect"}.
    """
    from cmaes import CMA

    started = time.time()
    table = config.simulator_for(Z.dataset)
    _, bounds, step = seed_materials(Z, shapes)
    free = [s for s in free if _selector(s)[0] in m_seed.names and table[_selector(s)[0]]["free"]]
    no_effect = [s for s in free if not acting(s, table)]
    free = [s for s in free if s not in no_effect]
    bodies = movers(shapes)
    vectors = space(bodies, q_seed, qd_seed, m_seed, free, bounds, steps(Z, filled, bodies), scales, step, rows)
    prep = prepare(Z, shapes, scales, camera, down, refined, rotation_free, q_seed, qd_seed, vectors["materials"],
                   frames, draw_scale, draw=bool(w_pixel))
    objective = lambda X: loss(prep, *decode(vectors, X), w_pose, w_pixel) + prior(vectors, X)

    dim = len(vectors["bounds"])
    # A candidate outside the bounds is clipped into them, not redrawn: with values seeded at a bound (a damping or
    # margin of 0), a draw inside every bound is rare, and redrawing costs more than the simulation.
    opt = CMA(mean=np.zeros(dim), sigma=sigma0, bounds=vectors["bounds"], population_size=population, seed=seed,
              n_max_resampling=1)
    best_x = np.zeros(dim)
    best = seed_loss = float(objective(np.zeros((1, dim)))[0])
    trace, done, invalid = [], 0, 0
    for done in range(1, generations + 1):
        with threadpool_limits(1):           # each draw is a small matrix product: BLAS threads cost more than they save
            X = np.array([opt.ask() for _ in range(population)])
        L = objective(X)
        invalid += int((L >= INVALID_LOSS).sum())
        opt.tell(list(zip(X, L)))
        k = int(np.argmin(L))
        if L[k] < best:
            best, best_x = float(L[k]), X[k].copy()
        trace.append(round(best, 5))
        if time_limit_s is not None and time.time() - started > time_limit_s:
            break
    q, qd, m = decode(vectors, best_x[None])
    found, at_bounds, B = {}, [], len(bodies)
    for j, s in enumerate(vectors["slots"]):
        found.setdefault(s["text"], {}).setdefault(s["label"], []).append(
            round(_material(m[0], s["name"], s["row"], s["element"]), 6))
        low, high = vectors["bounds"][12 * B + j]
        if min(best_x[12 * B + j] - low, high - best_x[12 * B + j]) < 0.01 * (high - low):
            element = "" if s["element"] is None else f"[{s['element']}]"
            at_bounds.append(f"{s['name']}{element} {s['label']}")
    found = {t: {r: v[0] if len(v) == 1 else v for r, v in rows_.items()} for t, rows_ in found.items()}
    return {"states": {b: (q[0, i], qd[0, i]) for i, b in enumerate(bodies)}, "materials": m[0], "found": found,
            "at_bounds": at_bounds, "seed_loss": round(seed_loss, 5), "loss": round(best, 5), "trace": trace,
            "generations": done, "seconds": round(time.time() - started, 1), "searched": len(vectors["slots"]),
            "invalid": round(invalid / max(done * population, 1), 4), "free_materials": free, "no_effect": no_effect}


def _selector(text):
    """("friction", 0) for "friction[0]"; ("mass", None) for "mass"."""
    if text.endswith("]") and "[" in text:
        name, index = text[:-1].split("[")
        return name, int(index)
    return text, None


def _material(materials, name, row, element):
    v = getattr(materials, name)[row]
    return float(v if element is None else v[element])


def _put(materials, name, row, element, value, batched=False):
    """Set one material value (row, element), for every candidate if `batched`."""
    values = getattr(materials, name)
    at = (slice(None), row) if batched else (row,)
    values[at if element is None else at + (element,)] = value


def _take_rows(into, source, labels):
    """`into` with the rows of `labels` (every parameter that has them) set from `source`."""
    out = into.copy()
    for name in out.names:
        for label in labels:
            if label in out.rows(name) and label in source.rows(name):
                out = out.with_value(name, label, source.get(name, label))
    return out


@step
def fit(Z, shapes, scales, camera, down, filled, refined, start=None, bodies=None, rows=None, horizon=None,
        generations=GENERATIONS, population=POPULATION, sigma0=SIGMA0, seed=SEED, time_limit_s=TIME_LIMIT_S,
        free=FREE_MATERIALS, w_pose=W_POSE, w_pixel=1.0, frame_step=FRAME_STEP, draw_scale=DRAW_SCALE):
    """(states, materials): every dynamic body's state at t = 0, and the materials. `filled` are extrapolate's poses,
    `refined` vis_ref_glob's. The other arguments make the call one phase of a fit (the module's docstring)."""
    if not (w_pixel or w_pose):
        raise ValueError("w_pixel and w_pose are both 0: the loss would be the priors alone")
    everyone = movers(shapes)
    if bodies is None:
        group = everyone
    else:
        unknown = [b for b in bodies if b not in everyone]
        if unknown:
            raise ValueError(f"bodies {unknown} aren't dynamic bodies of the shapes; they are {everyone}")
        group = [b for b in everyone if b in bodies]
    if rows is None and group != everyone:
        rows = list(group)
    sub = [s for s in shapes if s.static or s.label in group]
    if start is None:
        q_all, qd_all = seeds(Z, filled, everyone)
        states = {b: (q_all[i], qd_all[i]) for i, b in enumerate(everyone)}
        materials = seed_materials(Z, shapes)[0]
    else:
        states, materials = start
        missing = [b for b in everyone if b not in states]
        if missing:
            raise ValueError(f"start has no state for {missing}")
        states, materials = dict(states), materials.copy()
    q = np.stack([np.asarray(states[b][0], dtype=np.float64) for b in group])
    qd = np.stack([np.asarray(states[b][1], dtype=np.float64) for b in group])
    rotation_free = [s.label for s in sub if not s.static and is_round(s)]
    frames = scored_frames(Z, frame_step, horizon)
    note("seeds", {b: {"speed": round(float(np.linalg.norm(qd[i, :3])), 3)} for i, b in enumerate(group)})
    note("rotation_free", rotation_free)
    note("phase", {"bodies": group, "rows": "all" if rows is None else list(rows), "horizon": horizon,
                   "observations": len(frames), "from_start": start is not None, "w_pixel": w_pixel, "w_pose": w_pose})
    found = search(Z, sub, scales, camera, down, filled, refined, rotation_free, q, qd, materials.subset(group), rows,
                   frames, generations, population, sigma0, seed, time_limit_s, free, w_pose, draw_scale, w_pixel)
    note("search", {k: found[k] for k in ("seed_loss", "loss", "generations", "seconds", "searched", "invalid",
                                        "free_materials", "no_effect")})
    note("materials", found["found"])
    note("at_bounds", found["at_bounds"])
    note("trace", found["trace"])
    states.update(found["states"])
    changed = found["materials"]
    return states, _take_rows(materials, changed, changed.shape_rows if rows is None else list(rows))


def pairwise_gaps(shapes, scales, poses):
    """{(a, b): (T,)} a lower bound on the distance between each pair of dynamic bodies at each observation (m;
    negative: overlapping), at `poses` ({body: (T, 7)}, world)."""
    bodies = [s for s in shapes if not s.static]
    hulls = {s.label: placed(s, scales[s.label], poses[s.label]) for s in bodies}
    return {(a.label, b.label): np.array([gap(x, y) for x, y in zip(hulls[a.label], hulls[b.label])])
            for a, b in itertools.combinations(bodies, 2)}


@step
def groups(Z, shapes, scales, filled, clearance=GROUP_CLEARANCE):
    """The dynamic bodies in groups that never come within `clearance` of each other (lists of labels, shapes' order).
    `filled` are extrapolate's poses."""
    labels = movers(shapes)
    gaps = pairwise_gaps(shapes, scales, filled)
    parent = {b: b for b in labels}

    def root(b):
        while parent[b] != b:
            b = parent[b]
        return b

    for (a, b), g in gaps.items():
        if np.nanmin(g) < clearance:
            parent[root(b)] = root(a)
    out = {}
    for b in labels:
        out.setdefault(root(b), []).append(b)
    found = list(out.values())
    note("closest", {f"{a} {b}": round(float(np.nanmin(g)), 4) for (a, b), g in gaps.items()})
    note("groups", found)
    return found


def merge(groups, parts):
    """One (states, materials) from the `fit` results `parts` of `groups` (in the same order): each group's bodies'
    states and their own material rows from its part, every other row from the first part."""
    if len(groups) != len(parts) or not parts:
        raise ValueError(f"{len(groups)} groups and {len(parts)} parts: give one part per group")
    states, materials = dict(parts[0][0]), parts[0][1].copy()
    for group, (s, m) in zip(groups, parts):
        states.update({b: s[b] for b in group})
        materials = _take_rows(materials, m, group)
    return states, materials
