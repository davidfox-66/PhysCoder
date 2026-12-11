"""Step 5, extrapolate: poses in the observations where bodies aren't seen, which the dynamics' seeds come from.

Each body's tracked positions (vis_ref_glob's, in Z's frame) are fitted over time by Gaussian-process regression, one
GP per coordinate with scikit-learn's default Matern-3/2 kernel (`kernel()`: amplitude, length scale and noise all
fitted by maximising the marginal likelihood). Every unposed observation, hidden or out of view, takes the posterior
mean as its position and the nearest tracked observation's orientation. A body tracked at fewer than MIN_FOR_GP
observations is held at its nearest tracked pose instead.

The step is `fill(Z, poses, scales, camera, surfaces)`: vis_ref_glob's poses, scales and camera, and surfaces'.
Returns poses ({body: (T, 7)}, world, every observation posed).

Diagnostics, per body: `filled` (observations given a GP position), `held` (observations held whole at the nearest
pose), `max_gap_s` (the farthest filled observation from a tracked one), `sigma` (the GP's largest position deviation
at a filled observation: large, the fill is a guess), `length_scale_s` (the fitted length scales), the filled
observations' `iou` and `depth_cm` (every body drawn at the result through vis_ref_glob's camera; the feedback table's
means), and `unseen_drawn` (filled observations where the body isn't seen but is drawn: E counts them against it).
"""
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from physcoder.evaluate import feedback_table
from physcoder.record import note, step
from physcoder.scene import SceneModel

MIN_FOR_GP = 2
"""The fewest tracked observations to fit a GP to."""


def kernel():
    """scikit-learn's default kernel settings, with a Matern-3/2 correlation: every hyperparameter fitted."""
    return ConstantKernel() * Matern(nu=1.5) + WhiteKernel()


def gp(x_fit, y_fit, x_query):
    """(mean, standard deviation, fitted length scale) of the GP at `x_query`."""
    model = GaussianProcessRegressor(kernel=kernel())
    model.fit(x_fit[:, None], y_fit)
    mean, sd = model.predict(x_query[:, None], return_std=True)
    return mean, sd, float(model.kernel_.k1.k2.length_scale)


def nearest(have, query):
    """For each index in `query`, the nearest index in `have`."""
    return have[np.abs(np.asarray(query)[:, None] - have[None]).argmin(1)]


def gp_fill(times, P):
    """One body's poses P (T, 7), NaN where unposed, with every unposed observation filled. Returns (poses, notes)."""
    out, have = P.copy(), np.flatnonzero(~np.isnan(P).any(1))
    missing = np.flatnonzero(np.isnan(P).any(1))
    notes = {"filled": [], "held": [], "max_gap_s": 0.0, "sigma": None, "length_scale_s": None}
    if not len(have):
        raise ValueError("a body has no pose at any observation: nothing to fill from")
    if not len(missing):
        return out, notes
    out[missing, 3:] = P[nearest(have, missing), 3:]
    if len(have) < MIN_FOR_GP:
        out[missing, :3] = P[nearest(have, missing), :3]
        notes["held"] = [int(i) for i in missing]
        return out, notes
    x, query = times[have], times[missing]
    fitted = [gp(x, P[have, axis], query) for axis in range(3)]
    out[missing, :3] = np.stack([mean for mean, _, _ in fitted], -1)
    sigma = np.linalg.norm(np.stack([sd for _, sd, _ in fitted], -1), axis=-1)
    notes.update(filled=[int(i) for i in missing], sigma=round(float(sigma.max()), 4),
                 max_gap_s=round(float(max(np.abs(x - times[i]).min() for i in missing)), 3),
                 length_scale_s=[round(ls, 3) for _, _, ls in fitted])
    return out, notes


@step
def fill(Z, poses, scales, camera, surfaces):
    """Every body posed at every observation (module docstring): {body: (T, 7)}, world."""
    times = np.asarray(Z.observation_times, dtype=np.float64)
    out, notes = {}, {}
    for b in Z.bodies:
        out[b], notes[b] = gp_fill(times, np.asarray(poses[b], dtype=np.float64))
    table = feedback_table(SceneModel(Z.shapes() + list(surfaces), scales, camera, poses=out),
                           Z.observe(Z.bodies, camera))
    for b in Z.bodies:
        rows = table[table.body == b].set_index("observation")
        filled = rows.loc[notes[b]["filled"]]
        notes[b].update(iou=round(float(filled.iou.mean()), 4) if len(filled) else None,
                        depth_cm=round(100 * float(filled.depth_abs_err.mean()), 2) if len(filled) else None,
                        unseen_drawn=int(((filled.obs_px == 0) & (filled.drawn_px > 0)).sum()))
        note(b, notes[b])
    return out
