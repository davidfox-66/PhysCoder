"""Unpack the example videos into the layout the code reads.

    python examples/unpack.py [--out DATA_ROOT]       # default: $PHYSCODER_DATA, else ~/physcoder_data

Each example is stored compactly in examples/<set>/: per video, Z's small files as they are, and in `packed/` the
video frames (near-lossless RGB H.264, about 49 dB PSNR), the depth (float16) and the depth confidence (8-bit, log scale). This script writes
<DATA_ROOT>/built/<set>/{cache,gt}/video_NNNNN with the frames as PNGs, Z/reconstruction/images.npy (the frames as
float32), world_points.npy (the depth unprojected through Z's camera) and world_points_conf.npy, which is the layout
the method and the evaluation read. Needs ffmpeg on the PATH.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent


def unproject(depth, K, E):
    """(T, H, W, 3) world points of a depth map (T, H, W) through intrinsics K (T, 3, 3) and world-to-camera
    extrinsics E (T, 4, 4); NaN where the depth is missing (0)."""
    T, H, W = depth.shape
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    out = np.empty((T, H, W, 3), np.float32)
    for t in range(T):
        z = depth[t].astype(np.float64)
        ray = np.stack([(u - K[t, 0, 2]) / K[t, 0, 0], (v - K[t, 1, 2]) / K[t, 1, 1], np.ones_like(z)], -1)
        cam = ray * z[..., None]
        world = (cam - E[t, :3, 3]) @ E[t, :3, :3]               # R^T (x - t), row vectors
        world[z <= 0] = np.nan
        out[t] = world
    return out


def unpack_video(src: Path, dst: Path):
    packed = src / "packed"
    shutil.copytree(src / "Z", dst / "Z", dirs_exist_ok=True)
    names = json.loads((packed / "frames.json").read_text())
    frames = dst / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(packed / "frames.mkv"), "-pix_fmt", "rgb24",
                        f"{tmp}/%05d.png"], check=True)
        decoded = sorted(Path(tmp).glob("*.png"))
        if len(decoded) != len(names):
            raise SystemExit(f"{src}: {len(decoded)} frames decoded, {len(names)} expected")
        for path, name in zip(decoded, names):
            shutil.move(str(path), frames / name)
    images = np.stack([np.asarray(Image.open(frames / n).convert("RGB"), np.float32) / 255.0 for n in names])
    rec = dst / "Z" / "reconstruction"
    rec.mkdir(parents=True, exist_ok=True)
    np.save(rec / "images.npy", images)
    camera = np.load(dst / "Z" / "camera.npz")
    depth = np.load(packed / "depth.npz")["depth"].astype(np.float32)
    np.save(rec / "world_points.npy", unproject(depth, camera["intrinsics"], camera["extrinsics"]))
    c = np.load(packed / "conf.npz")
    np.save(rec / "world_points_conf.npy", np.expm1(c["conf"].astype(np.float64) / float(c["scale"])).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("PHYSCODER_DATA", Path.home() / "physcoder_data")))
    a = ap.parse_args()
    for set_dir in sorted(p for p in HERE.iterdir() if (p / "cache").is_dir()):
        built = a.out / "built" / set_dir.name
        for video in sorted((set_dir / "cache").iterdir()):
            print(f"{set_dir.name}/{video.name}", flush=True)
            unpack_video(video, built / "cache" / video.name)
        shutil.copytree(set_dir / "gt", built / "gt", dirs_exist_ok=True)
    print(f"unpacked under {a.out / 'built'}")


if __name__ == "__main__":
    main()
