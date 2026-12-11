"""Look at one observation of a run: its input frame, and the scene the run scored drawn shaded, as two images.

    conda run --no-capture-output -n physcoder python -m physcoder.view <run_dir> <obs>

Writes into `<run_dir>/view/`, and prints both paths and each body's colour:

    obs_<t>_input.png    observation t as Z holds it (the input frame)
    obs_<t>_render.png   the scene the run scored, simulated from t = 0 as E simulates it, at observation t, through
                         E's camera (the first view): every body and surface flat-shaded in its median observed colour

Open both with the Read tool to compare them. It reads only the run's files and Z, and never changes a score.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from .scene import Camera
from .submit import load_scene


def body_colours(Z, labels) -> dict:
    """{label: RGB in [0, 1]}: each object's median colour over its observed masks (grey if it is never observed); an
    object Z has no mask for (a surface's extra piece) is left out."""
    images = np.asarray(Z.images)[..., :3]
    out = {}
    for b in labels:
        try:
            mask = np.asarray(Z.masks(b), dtype=bool)
        except KeyError:
            continue
        out[b] = tuple(np.clip(np.median(images[mask], axis=0), 0, 1)) if mask.any() else (0.6, 0.6, 0.6)
    return out


def view(run_dir, obs: int) -> tuple[Path, Path, dict]:
    """Write observation `obs`'s input frame and the run's scene drawn shaded at it; returns their paths and the
    colour each object is drawn in (0-255)."""
    run_dir = Path(run_dir)
    Z, rec = load_scene(run_dir)
    if not 0 <= obs < Z.n_obs:
        raise SystemExit(f"obs must be 0 to {Z.n_obs - 1}, got {obs}")
    first = rec.camera.at([0])
    still = Camera(np.repeat(first.intrinsics, Z.n_obs, 0), np.repeat(first.extrinsics, Z.n_obs, 0), Z.height, Z.width)
    model = replace(rec, camera=still).model(Z.observation_times)
    colours = body_colours(Z, model.labels + [s.label for s in model.static])
    out = run_dir / "view"
    out.mkdir(exist_ok=True)
    frame = Z.frame(obs, out / f"obs_{obs:03d}_input.png")
    drawn = model.image(obs, out / f"obs_{obs:03d}_render.png", colours=colours)
    return frame, drawn, {b: tuple(int(round(255 * c)) for c in rgb) for b, rgb in colours.items()}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", type=Path, help="a run directory, e.g. runs/007")
    ap.add_argument("obs", type=int, help="the observation's index, from 0")
    a = ap.parse_args(argv)
    frame, drawn, legend = view(a.run_dir, a.obs)
    print(f"input:  {frame}")
    print(f"render: {drawn}")
    for b, rgb in legend.items():
        print(f"  {b}: RGB {rgb}")


if __name__ == "__main__":
    main()
