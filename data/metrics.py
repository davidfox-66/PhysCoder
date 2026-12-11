"""A run against ground truth: the metrics of an evaluation (data/eval.py), never shown to an agent.

    python data/metrics.py <gt folder> <reconstruction.pkl> [--out metrics.tsv]      # one run

The reconstruction simulates from its initial state over the whole clip, as a Rollout, which can be kept. A metric is a function of
a rollout and the truth, registered with `@metric`, so a new one needs no new runs. Each is reported over its windows: t = 0, the
observations the method saw ("seen"), or the whole clip ("clip"). RMSEs are in metres and m/s, and also divided by each body's size
(its largest extent); ASSD is in pixels, and also divided by the image's diagonal. The bodies are Z's movers, matched to the truth by
label.

Alignment. A metric scale isn't assumed: a world 4.7 times too large is a valid answer. The reconstruction's world goes to its
camera, scaled about the camera, then from the true camera to the true world. So a wrong camera rotation still counts against it,
and a scene of one body can be scored, which a similarity fit couldn't. The one scale is fitted to the movers at t = 0, and reported;
the unscaled errors are reported too. Contacts are read in the reconstruction's own world, at distances scaled to match.

PHYSCODER_HARNESS names the folder of the `physcoder` that loads and simulates a scene, since a scene is a pickle of its classes and names its
simulator's settings: a sandbox's repo/, for its own runs. By default, this checkout's.
"""
import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("PHYSCODER_HARNESS") or str(ROOT / "workspace"))

CONTACT_M = 0.01
RELEASE_M = 0.03
BOUNCE_S = 0.1
DELTAS = (0.1, 0.25, 0.5)                # F1@delta: a collision's time may be off by this (s)
IOUS = (0.25, 0.5, 0.75)
CHUNK = 30                               # observations drawn at a time
T0, SEEN, CLIP = "t0", "seen", "clip"


@dataclass
class Truth:
    gt: dict
    arrays: dict
    roles: dict | None = None

    known: set[str] | None = None          # with a mapping, the objects of Z that stand for a truth object; contacts count only these
    missed: tuple[str, ...] = ()           # with a mapping, the truth's movers that no object of Z stands for
    folder: Path | None = None

    @classmethod
    def load(cls, folder: Path) -> "Truth":
        folder = Path(folder)
        z = folder.parents[1] / "cache" / folder.name / "Z" / "z.json"
        roles = {b["label"]: b["role"] for b in json.loads(z.read_text())["bodies"]} if z.exists() else None
        truth = cls(json.loads((folder / "gt.json").read_text()), dict(np.load(folder / "gt.npz")), roles, folder=folder)
        mapping = folder / "agent_mapping.json"
        return truth.renamed(json.loads(mapping.read_text())["agent_to_truth"]) if mapping.exists() else truth

    def renamed(self, agent_to_truth: dict) -> "Truth":
        """The truth in the names of a Z whose objects aren't named as the truth's (a front end's own), by agent_mapping.json: each
        object of Z stands for one or more truth objects (several touching static pieces as one). The truth's movers that no object
        stands for are left out of the per-body metrics and kept in `missed`; collisions with them stay, so they count as missed. Z's
        objects that stand for nothing are left out of the contacts, as the truth can't name them."""
        name = {t: a for a, m in agent_to_truth.items() for t in m["truth"]}
        keep = [i for i, b in enumerate(self.gt["bodies"]) if b in name]
        gt = dict(self.gt)
        gt["bodies"] = [name[self.gt["bodies"][i]] for i in keep]
        gt["sizes"] = {name[b]: v for b, v in self.gt["sizes"].items() if b in name}
        gt["labels"] = [name.get(b, b) for b in self.gt["labels"]]
        gt["support"] = name.get(self.gt.get("support"), self.gt.get("support"))
        collisions, last = [], {}
        for c in sorted(self.gt["collisions"], key=lambda c: c["t"]):
            pair = tuple(sorted(name.get(b, b) for b in c["pair"]))
            if pair[0] == pair[1] or (pair in last and c["t"] - last[pair] < BOUNCE_S):
                continue                    # pieces of one object of Z, or the same contact with another of its pieces
            last[pair] = c["t"]
            collisions.append({**c, "pair": list(pair)})
        gt["collisions"] = collisions
        arrays = {k: (v[:, keep] if k in ("centres", "quats", "velocities") else v) for k, v in self.arrays.items()}
        missed = tuple(b for b in self.gt["bodies"] if b not in name)
        return replace(self, gt=gt, arrays=arrays, known=set(agent_to_truth), missed=missed)

    @property
    def statics(self) -> list[str] | None:
        """The static bodies Z gives, the only static objects the truth's collisions name; None if Z isn't beside the truth."""
        return None if self.roles is None else [label for label, role in self.roles.items() if role == "static"]

    @property
    def bodies(self) -> list[str]:
        return self.gt["bodies"]

    @property
    def sizes(self) -> np.ndarray:
        return np.array([self.gt["sizes"][b] for b in self.bodies])

    def frames(self, window: str) -> int:
        return {T0: 1, SEEN: self.gt["n_obs"], CLIP: self.gt["n_frames"]}[window]


@dataclass
class Rollout:
    """A reconstruction simulated over the whole clip. q (T, N, 7) and qd (T, N, 6) are of `labels`, in its own world; `drawn` (T, B,
    H, W) is of the truth's movers, in their order; `extrinsics` is its camera's first view, world to camera."""
    q: np.ndarray
    qd: np.ndarray
    labels: list
    contacts: list
    drawn: np.ndarray | None
    extrinsics: np.ndarray
    valid: bool

    def save(self, path: Path) -> None:
        arrays = {} if self.drawn is None else {"drawn": np.packbits(self.drawn), "drawn_shape": np.array(self.drawn.shape)}
        np.savez_compressed(path, q=self.q, qd=self.qd, extrinsics=self.extrinsics, **arrays,
                            meta=np.array(json.dumps({"labels": self.labels, "contacts": self.contacts, "valid": self.valid})))

    @classmethod
    def load(cls, path: Path) -> "Rollout":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        drawn = None
        if "drawn" in z:
            shape = z["drawn_shape"]
            drawn = np.unpackbits(z["drawn"], count=int(np.prod(shape))).reshape(shape).astype(bool)
        return cls(z["q"], z["qd"], meta["labels"], meta["contacts"], drawn, z["extrinsics"], meta["valid"])


# --------------------------------------------------------------------------- #
# The reconstruction's world, in the truth's
# --------------------------------------------------------------------------- #

@dataclass
class Aligned:
    """A rollout's movers in the true world, with the one scale, and without it."""
    p: np.ndarray
    v: np.ndarray
    p_unscaled: np.ndarray
    v_unscaled: np.ndarray
    scale: float


def fit_scale(p0: np.ndarray, extrinsics: np.ndarray, g0: np.ndarray, true_extrinsics: np.ndarray) -> float:
    """The scale about the camera that best brings positions p0 (B, 3) in the reconstruction's camera to g0 in the true one, at t = 0.
    Least squares has it in closed form. Falls back on 1 when it isn't positive and finite: nothing is known of the size then."""
    a = p0 @ extrinsics[:3, :3].T + extrinsics[:3, 3]
    b = g0 @ true_extrinsics[:3, :3].T + true_extrinsics[:3, 3]
    denominator = float((a * a).sum())
    s = float((a * b).sum()) / denominator if denominator > 0 else 1.0
    return s if np.isfinite(s) and s > 0 else 1.0


def align(r: Rollout, t: Truth) -> Aligned:
    at = [r.labels.index(b) for b in t.bodies]
    p, v = r.q[:, at, :3], r.qd[:, at, :3]
    E, G = r.extrinsics, np.array(t.gt["extrinsics"])
    s = fit_scale(p[0], E, t.arrays["centres"][0], G)
    R = G[:3, :3].T @ E[:3, :3]                                  # the reconstruction's world axes -> the true world's
    camera = p @ E[:3, :3].T + E[:3, 3]
    world = lambda scale: (scale * camera - G[:3, 3]) @ G[:3, :3]
    return Aligned(world(s), s * (v @ R.T), world(1.0), v @ R.T, s)


# --------------------------------------------------------------------------- #
# The metrics
# --------------------------------------------------------------------------- #

METRICS = []
"""(function, its windows). A metric takes the aligned rollout, the rollout, the truth and a window's number of frames, and returns
{name: value}; a value of None (no such thing to measure: one body has no layout) isn't reported."""


def metric(*windows):
    def register(function):
        METRICS.append((function, windows))
        return function
    return register


def _rmse(a: np.ndarray, b: np.ndarray, sizes: np.ndarray) -> tuple[float, float]:
    e = np.linalg.norm(a - b, axis=-1)
    return float(np.sqrt((e ** 2).mean())), float(np.sqrt(((e / sizes) ** 2).mean()))


@metric(T0, SEEN, CLIP)
def position(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    m, per = _rmse(a.p[:n], t.arrays["centres"][:n], t.sizes)
    m0, per0 = _rmse(a.p_unscaled[:n], t.arrays["centres"][:n], t.sizes)
    return {"position_rmse_m": m, "position_rmse_per_size": per, "position_rmse_m_unscaled": m0, "position_rmse_per_size_unscaled": per0}


@metric(T0, SEEN, CLIP)
def velocity(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    m, per = _rmse(a.v[:n], t.arrays["velocities"][:n], t.sizes)
    m0, per0 = _rmse(a.v_unscaled[:n], t.arrays["velocities"][:n], t.sizes)
    return {"velocity_rmse_ms": m, "velocity_rmse_per_size": per, "velocity_rmse_ms_unscaled": m0, "velocity_rmse_per_size_unscaled": per0}


def octant(dx: float, dy: float) -> int:
    return int(np.floor((np.arctan2(dy, dx) + np.pi / 8) / (np.pi / 4))) % 8


def height(dz: float, eps: float = 0.05) -> int:
    return 0 if abs(dz) < eps else int(np.sign(dz))


def layout_accuracy(p: np.ndarray, g: np.ndarray) -> float | None:
    """The pairs of bodies whose relative direction at t = 0 has the right compass octant and the right above, level or below."""
    n = len(p)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    if not pairs:
        return None
    right = [(octant(*(p[j] - p[i])[:2]), height((p[j] - p[i])[2])) == (octant(*(g[j] - g[i])[:2]), height((g[j] - g[i])[2]))
             for i, j in pairs]
    return float(np.mean(right))


@metric(T0)
def layout(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    return {"layout_accuracy": layout_accuracy(a.p[0], t.arrays["centres"][0])}


@metric(T0)
def scene_scale(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    return {"world_scale": a.scale}


@metric(CLIP)
def simulation(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    return {"simulation_valid": float(r.valid)}


def f1(tp: int, fp: int, fn: int) -> float | None:
    return None if tp + fp + fn == 0 else 2 * tp / max(2 * tp + fp + fn, 1)


def collisions_f1(pred: list[dict], true: list[dict], delta: float | None) -> float | None:
    """Matched one to one, by the pair, earliest first; with `delta`, only within that time."""
    left, tp = list(pred), 0
    for e in sorted(true, key=lambda x: x["t"]):
        hit = [x for x in left if sorted(x["pair"]) == sorted(e["pair"]) and (delta is None or abs(x["t"] - e["t"]) <= delta)]
        if hit:
            left.remove(min(hit, key=lambda x: abs(x["t"] - e["t"])))
            tp += 1
    return f1(tp, len(left), len(true) - tp)


@metric(SEEN, CLIP)
def collisions(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    """An onset is a contact beginning: objects already touching at the first frame (a stacked wall) haven't collided."""
    fps = t.gt["fps"]
    pred = [c for c in r.contacts if 0 < c["t"] and c["t"] * fps < n]
    true = [c for c in t.gt["collisions"] if 0 < c["t"] and c["t"] * fps < n]
    return {"collisions_true": float(len(true)), "collisions_predicted": float(len(pred)), "collision_f1": collisions_f1(pred, true, None),
            **{f"collision_f1@{d}": collisions_f1(pred, true, d) for d in DELTAS}}


def surface_distance(a: np.ndarray, b: np.ndarray) -> float:
    """The average symmetric surface distance of two non-empty masks (pixels)."""
    rows, cols = np.flatnonzero((a | b).any(1)), np.flatnonzero((a | b).any(0))
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))             # the distances stay inside it
    a, b = np.pad(a[box], 1), np.pad(b[box], 1)
    ea, eb = a & ~ndimage.binary_erosion(a), b & ~ndimage.binary_erosion(b)
    da, db = ndimage.distance_transform_edt(~ea), ndimage.distance_transform_edt(~eb)
    return float((db[ea].sum() + da[eb].sum()) / (ea.sum() + eb.sum()))


def mask_scores(drawn: np.ndarray, owner: np.ndarray, labels: list[str], bodies: list[str], support: str | None = None) -> dict:
    """drawn (T, B, H, W) bool, for `bodies`; owner (T, H, W): which of `labels` (from 1) each pixel shows. A body's pixels that the
    truth shows as another object may be where it's hidden, so they aren't counted against it. The support isn't such an object: it's
    behind everything and covers most of the image, so a body drawn in the wrong place on it must count."""
    H, W = owner.shape[1:]
    index = {b: labels.index(b) + 1 for b in bodies}
    behind = labels.index(support) + 1 if support in labels else 0
    ious, assd = [], []
    counts = {t: [0, 0, 0] for t in IOUS}
    for t in range(len(owner)):
        for i, b in enumerate(bodies):
            true = owner[t] == index[b]
            hidden = (owner[t] > 0) & (owner[t] != behind) & ~true
            d = drawn[t, i] & ~hidden
            if not true.any() and not d.any():
                continue
            iou = float((d & true).sum() / (d | true).sum())
            ious.append(iou)
            if d.any() and true.any():
                assd.append(surface_distance(d, true))
            for th in IOUS:
                c = counts[th]
                if iou >= th:
                    c[0] += 1
                else:
                    c[1] += int(d.any())
                    c[2] += int(true.any())
    diag = float(np.hypot(H, W))
    return {"mask_iou": float(np.mean(ious)) if ious else None,
            "assd_px": float(np.mean(assd)) if assd else None,
            "assd_per_diagonal": float(np.mean(assd)) / diag if assd else None,
            **{f"mask_f1@{th}": f1(*counts[th]) for th in IOUS}}


@metric(SEEN, CLIP)
def masks(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    return {} if r.drawn is None else mask_scores(r.drawn[:n], t.arrays["owner"][:n], t.gt["labels"], t.bodies, t.gt.get("support"))


@metric(T0)
def missed(a: Aligned, r: Rollout, t: Truth, n: int) -> dict:
    """With a mapping (Truth.renamed), how many of the truth's movers no object of Z stands for."""
    return {} if t.known is None else {"movers_missed": float(len(t.missed))}


def score(r: Rollout, t: Truth) -> list[tuple[str, str, float]]:
    """Every registered metric of a rollout: (metric, window, value). Metrics that have nothing to measure are left out."""
    if not set(t.bodies) <= set(r.labels):
        raise ValueError(f"the reconstruction's objects {r.labels} don't include the movers {t.bodies}")
    aligned, rows = align(r, t), []
    for function, windows in METRICS:
        for window in windows:
            for name, value in function(aligned, r, t, t.frames(window)).items():
                if value is not None:
                    rows.append((name, window, float(value)))
    return rows


# --------------------------------------------------------------------------- #
# Simulating a reconstruction
# --------------------------------------------------------------------------- #

def simulated_contacts(model, labels: list[str], q: np.ndarray, times: np.ndarray, scale: float = 1.0,
                       statics: list[str] | None = None) -> list[dict]:
    """Contact onsets of the movers `labels`, from the states q (T, B, 7), read as the truth's are: each pair of different objects,
    at least one of them a mover, closer than CONTACT_M at a frame. Of the static objects, `statics` count (None: all but the ground
    plane): the truth counts Z's static bodies, and not the support or a surface given as masks only, which a body rests or rolls on.
    `scale` is the world's scale from the reconstruction's to the truth's, so the distances are the truth's."""
    import mujoco
    key = tuple(np.round(np.asarray(model.params["scale"], dtype=np.float64), 12))
    sim = model._simulators[key]
    m = sim._model
    m.geom_margin[:] = RELEASE_M / scale
    if m.npair:
        m.pair_margin[:] = RELEASE_M / scale
    d = mujoco.MjData(m)
    B = len(labels)
    rows = sim._row_of_geom
    names = list(labels) + list(sim.own)                      # a static object's row is B + its place in `own`
    counted = set(labels) | (set(sim.own) - {sim.bodyset.ground} if statics is None else set(statics))
    out, last, engaged = [], {}, set()
    for k, t in enumerate(times):
        for i in range(B):
            d.qpos[7 * i:7 * i + 3] = q[k, i, :3]
            d.qpos[7 * i + 3:7 * i + 7] = q[k, i, [6, 3, 4, 5]]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        touching, near = set(), set()
        for c in d.contact[:d.ncon]:
            a, b = int(rows[c.geom1]), int(rows[c.geom2])
            if a != b and min(a, b) < B and names[a] in counted and names[b] in counted:
                pair = (min(a, b), max(a, b))
                near.add(pair)
                if c.dist < CONTACT_M / scale:
                    touching.add(pair)
        engaged &= near
        for pair in touching:
            if pair not in engaged and (pair not in last or t - last[pair] >= BOUNCE_S):
                out.append({"pair": sorted((names[pair[0]], names[pair[1]])), "t": float(t)})
            engaged.add(pair)
            last[pair] = t
    return out


def held_pose(shape, z_mesh: Path | None) -> np.ndarray:
    """(7,) the pose of a static object of the reconstruction that the truth calls a mover (Z marked it static and it stayed so):
    its rotation from Z's mesh when the object's vertices are that mesh placed (Shape.fixed keeps their order), else none; its
    position the centre of its own box."""
    from scipy.spatial.transform import Rotation
    X = shape.visual[0]
    R = np.eye(3)
    if z_mesh is not None and z_mesh.exists():
        V = np.array([[float(x) for x in l.split()[1:4]] for l in z_mesh.read_text().splitlines() if l.startswith("v ")])
        if V.shape == X.shape:
            a, b = V - V.mean(0), X - X.mean(0)                  # Umeyama: X = s V R^T + p
            U, _, Wt = np.linalg.svd(b.T @ a)
            D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Wt))])
            R = U @ D @ Wt
    local = X @ R                                                # unscaled, unshifted own frame
    centre = (local.min(0) + local.max(0)) / 2 @ R.T
    return np.concatenate([centre, Rotation.from_matrix(R).as_quat()])


def held_shape(shape, pose: np.ndarray):
    """A static object as a dynamic one at `pose` and scale 1, to be drawn."""
    from scipy.spatial.transform import Rotation
    from physcoder.scene import Piece, Shape
    R = Rotation.from_quat(pose[3:]).as_matrix()
    local = lambda X: (np.asarray(X) - pose[:3]) @ R
    pieces = [Piece("hull", points=local(c.points)) for c in shape.collision if c.kind == "hull"]
    return Shape(shape.label, (local(shape.visual[0]), shape.visual[1]), pieces)


def simulate(t: Truth, rec_path: Path) -> Rollout:
    """A stored reconstruction over the whole clip, from its initial state, drawn through its camera's first view. A mover of the
    truth that the reconstruction holds still (Z marked it static) stays at its place (held_pose), at zero velocity."""
    import torch
    from physcoder.scene import Camera, Reconstruction, SceneModel
    rec = Reconstruction.load(rec_path)
    labels = [s.label for s in rec.shapes if not s.static]
    shapes = {s.label: s for s in rec.shapes}
    held = [b for b in t.bodies if b not in labels and b in shapes]
    if not set(t.bodies) <= set(labels) | set(held):
        raise ValueError(f"the reconstruction's objects {list(shapes)} don't include the movers {t.bodies}")
    T, fps = t.gt["n_frames"], t.gt["fps"]
    times = np.arange(T) / fps
    first = rec.camera.at([0])
    H, W = first.height, first.width
    still = Camera(np.repeat(first.intrinsics, T, 0), np.repeat(first.extrinsics, T, 0), H, W)
    model = replace(rec, camera=still).model(times)
    traj = model.trajectory()
    q, qd = np.array(traj["q"]), np.array(traj["qd"])
    names, qa, qda = labels, q, qd
    if held:
        z = None if t.folder is None else t.folder.parents[1] / "cache" / t.folder.name / "Z"
        mesh = {} if z is None else {b["label"]: z / b["mesh"] for b in json.loads((z / "z.json").read_text())["bodies"] if b.get("mesh")}
        poses = np.stack([held_pose(shapes[b], mesh.get(b)) for b in held])
        names = labels + held
        qa = np.concatenate([q, np.broadcast_to(poses, (T, len(held), 7))], 1)
        qda = np.concatenate([qd, np.zeros((T, len(held), 6))], 1)
    at = [names.index(b) for b in t.bodies]
    extrinsics = np.array(first.extrinsics[0])
    scale = fit_scale(qa[0, at, :3], extrinsics, t.arrays["centres"][0], np.array(t.gt["extrinsics"]))
    contacts = simulated_contacts(model, labels, q, times, scale, t.statics)
    if t.known is not None:
        contacts = [c for c in contacts if set(c["pair"]) <= t.known]
    drawn = np.zeros((T, len(at), H, W), bool)
    if held:
        drawable = ([s for s in rec.shapes if not s.static] + [held_shape(shapes[b], poses[i]) for i, b in enumerate(held)]
                    + [s for s in rec.shapes if s.static and s.label not in held])
        scales = {**rec.scales, **{b: 1.0 for b in held}}
    for k in range(0, T, CHUNK):
        camera = Camera(still.intrinsics[k:k + CHUNK], still.extrinsics[k:k + CHUNK], H, W)
        if held:
            part = SceneModel(drawable, scales, camera, poses={b: qa[k:k + CHUNK, i] for i, b in enumerate(names)})
        else:
            part = replace(rec, camera=camera).model(times[k:k + CHUNK])
        with torch.no_grad():
            drawn[k:k + CHUNK] = (part()["masks"][:, at] >= 0.5).cpu().numpy()
    return Rollout(qa, qda, names, contacts, drawn, extrinsics, bool(traj["valid"]))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("gt", type=Path)
    p.add_argument("reconstruction", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    truth = Truth.load(a.gt)
    rows = score(simulate(truth, a.reconstruction), truth)
    out = a.out.open("w", newline="") if a.out else sys.stdout
    writer = csv.writer(out, delimiter="\t")
    writer.writerow(("metric", "window", "value"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
