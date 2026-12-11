"""Z: one video's observations, as the front end made them.

    Z = load_Z()                                       # the experiment's video
    shapes = Z.shapes()                                # every body, as physcoder.scene Shapes
    obs = Z.observe(["red_rubber_cube"], camera)       # the masks, depth and areas, cut as `camera` draws
    corners, size = Z.window(["red_rubber_cube"])      # a window around a body, for Camera.cropped
    Z.frame(12, "frame12.png")                         # observation 12 of the video, as a PNG

Z is read-only: it never writes to its folder, and every array it returns is marked non-writeable. Large arrays (the
point map, the images) are loaded on first use.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import config
from .scene import Camera, Shape, convex_pieces

FORMAT = "physcoder-z/1"


def _ro(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class Body:
    index: int
    key: str
    label: str
    description: str
    role: str
    keyframes: tuple[int, ...]
    mesh: Path | None


class Z:
    """One video's observations: the bodies with their unit meshes and masks, the point map, the images, and the
    camera the front end estimated."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "z.json").read_text())
        if self.manifest.get("format") != FORMAT:
            raise ValueError(f"{self.root}: format {self.manifest.get('format')!r}, expected {FORMAT!r}")
        m = self.manifest
        self.video_id: int = m["video_id"]
        self.dataset: str = m["dataset"]
        self.fps: float = m["fps"]
        self.time_scale: float = m["time_scale"]
        self.height, self.width = m["image_hw"]
        self.n_obs: int = m["n_obs"]
        self.observation_times = _ro(np.asarray(m["observation_times"], dtype=np.float64))
        self.frame_indices = _ro(np.asarray(m["frame_indices"], dtype=np.int64))
        self._bodies = {b["label"]: Body(b["index"], b["key"], b["label"], b["description"], b["role"],
                                         tuple(b["keyframes"]), self.root / b["mesh"] if b.get("mesh") else None)
                        for b in m["bodies"]}

    def __repr__(self) -> str:
        return (f"Z(video {self.video_id}, {self.dataset}, {self.n_obs} obs at {self.fps} fps, "
                f"{self.height}x{self.width}, bodies {self.bodies}, support {self.support!r})")

    # ---- the objects ---------------------------------------------------------- #
    @property
    def bodies(self) -> list[str]:
        """The bodies to reconstruct, in Z's order: each has a mesh."""
        return [k for k, b in self._bodies.items() if b.role not in ("support", "surface")]

    @property
    def scored(self) -> list[str]:
        """The moving bodies, in Z's order (role "dynamic"). E scores these and, as the other half of its score, the static
        bodies (`scenery`) held still."""
        return [k for k in self.bodies if self._bodies[k].role == "dynamic"]

    @property
    def scenery(self) -> list[str]:
        """The static bodies (scenery given as a mesh), in Z's order: for `observe`, when a step draws a body alone."""
        return [k for k in self.bodies if self._bodies[k].role == "static"]

    @property
    def support(self) -> str:
        """The label of what the bodies stand on, whose masks mark the floor."""
        return next(k for k, b in self._bodies.items() if b.role == "support")

    @property
    def surfaces(self) -> list[str]:
        """The objects given as masks with no mesh, the support first: static surfaces (the support, and any other surface Z gives
        as a mask only), built from their masked points."""
        return [self.support] + [k for k, b in self._bodies.items() if b.role == "surface"]

    def body(self, label: str) -> Body:
        return self._bodies[label]

    def mesh_path(self, label: str) -> Path:
        return self._bodies[label].mesh

    def shapes(self, threshold: float | None = None) -> list[Shape]:
        """Every body as a `physcoder.scene.Shape`, in Z's order.

        A body is drawn as its unit mesh and collides as that mesh's convex pieces at CoACD's `threshold` (default:
        the simulator's collision_threshold).
        The static surfaces aren't among them: Z gives those as masks only (`surfaces`), and the surfaces step fits them.
        """
        import trimesh
        if threshold is None:
            threshold = config.simulator_for(self.dataset)["collision_threshold"]["default"]
        shapes = []
        for label in self.bodies:
            mesh = trimesh.load(self.mesh_path(label), process=False, force="mesh")
            collision = convex_pieces(mesh.vertices, mesh.faces, threshold)
            shapes.append(Shape(label, (mesh.vertices, mesh.faces), collision))
        return shapes

    # ---- the observations ------------------------------------------------------ #
    @cached_property
    def _masks(self) -> dict[str, np.ndarray]:
        with np.load(self.root / self.manifest["masks"]) as z:
            return {label: _ro(z[b.key].copy()) for label, b in self._bodies.items()}

    def masks(self, label: str) -> np.ndarray:
        """(T, H, W) bool: the object's mask at each observation, all false where it isn't seen."""
        return self._masks[label]

    def mask_area(self, label: str) -> np.ndarray:
        """(T,) the object's mask's pixels at each observation."""
        return self._masks[label].sum(axis=(1, 2))

    @cached_property
    def camera(self) -> Camera:
        """The camera the front end estimated, one per observation. Its world is the front end's own (world_raw); the
        gravity step sets the world frame from the ground."""
        with np.load(self.root / self.manifest["camera"]) as c:
            return Camera(c["intrinsics"], c["extrinsics"], self.height, self.width)

    @cached_property
    def points(self) -> np.ndarray:
        """(T, H, W, 3) float32: the point map, each pixel's 3D point in world_raw."""
        return _ro(np.load(self.root / self.manifest["point_map"]))

    @cached_property
    def points_conf(self) -> np.ndarray:
        """(T, H, W) float32: the point map's confidence at each pixel."""
        return _ro(np.load(self.root / self.manifest["point_conf"]))

    @cached_property
    def images(self) -> np.ndarray:
        """(T, H, W, 3) float32 in [0, 1]: the video's frames at the observations."""
        return _ro(np.load(self.root / self.manifest["images"]))

    @cached_property
    def _fill_sources(self) -> tuple[np.ndarray, ...]:
        """Where the depth has a gap inside an object's mask (its edge depth removed, or no point), the nearest pixel of
        the same mask that has depth: (t, row, col, source row, source col), one entry per gap pixel. Scaling the world
        changes no entry, so a rescaled Z shares them."""
        from scipy.ndimage import distance_transform_edt
        E = np.asarray(self.camera.extrinsics, dtype=np.float32)
        out = []
        for t in range(self.n_obs):
            z = np.einsum("j,hwj->hw", E[t, 2, :3], self.points[t]) + E[t, 2, 3]
            valid = np.isfinite(z) & (z > 0)
            for label in self._bodies:
                m = self.masks(label)[t]
                gaps = m & ~valid
                if not gaps.any() or not (m & valid).any():
                    continue
                rows, cols = np.flatnonzero(m.any(1))[[0, -1]], np.flatnonzero(m.any(0))[[0, -1]]
                box = (slice(rows[0], rows[1] + 1), slice(cols[0], cols[1] + 1))
                _, (sr, sc) = distance_transform_edt(~(m & valid)[box], return_indices=True)
                gy, gx = np.nonzero(gaps[box])
                out.append(np.stack([np.full(len(gy), t), gy + rows[0], gx + cols[0],
                                     sr[gy, gx] + rows[0], sc[gy, gx] + cols[0]], 1))
        return tuple(np.concatenate(out).T) if out else tuple(np.zeros((5, 0), int))

    def observe(self, labels, camera: Camera, min_confidence: float | None = None, static=(), alone: bool = False) -> dict:
        """The observations a model with the objects `labels` is compared with, cut the way `camera` draws: at its
        observations (`camera.frames`), shrunk by its factor, in its window. A camera made from Z's with `at`,
        `scaled` and `cropped` remembers all three. `static`: Z's bodies the model holds as static objects, drawn.
        `alone`: the model draws `labels` only, without the static surfaces (a step that fits one body at a time).

        The occluders are the objects seen but not drawn: Z's other bodies (not in `labels` or `static`), and with
        `alone` the ground and the other static surfaces too. Where one is seen nearer than an object is drawn, it may
        hide it (`algorithm.losses.hidden`); the test uses "filled", the depth with each gap inside a mask filled from the
        nearest pixel of the same mask that has depth (`_fill_sources`), since masks' edges have none.

        Returns, as torch tensors on the GPU:
        - "masks" (T, L, h, w): the masks of `labels`, in that order;
        - "occluders" (T, h, w): 1 where any occluder is seen;
        - "depth" (T, h, w): the camera z of the point map at each pixel, NaN where it has no point, or where its
          confidence is below `min_confidence`;
        - "filled" (T, h, w): the depth with its gaps inside masks filled, for the occlusion test only;
        - "area" (T, L): each mask's pixels.
        Shrinking keeps a mask pixel where more than half its block is covered, and averages the depth of the block's
        points.
        """
        labels = list(labels)
        frames = camera.frames
        masks = np.stack([self._cut(self.masks(b)[frames], camera) for b in labels], 1)
        occluders = [b for b in self.bodies if b not in labels and b not in static]
        if alone:
            occluders += [b for b in self.surfaces if b not in labels]
        seen = (np.stack([self.masks(b)[frames] for b in occluders]).any(0) if occluders
                else np.zeros((len(frames), self.height, self.width), bool))
        E = np.asarray(self.camera.extrinsics, dtype=np.float32)[frames]
        depth = np.einsum("tj,thwj->thw", E[:, 2, :3], self.points[frames]) + E[:, 2, 3, None, None]
        depth[~(np.isfinite(depth) & (depth > 0))] = np.nan
        filled = depth.copy()
        if occluders:
            t, r, c, sr, sc = self._fill_sources
            for k, f in enumerate(frames):
                s = t == f
                filled[k, r[s], c[s]] = depth[k, sr[s], sc[s]]
        if min_confidence is not None:
            depth[self.points_conf[frames] < min_confidence] = np.nan
        gpu = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")
        out = {"masks": gpu(masks), "occluders": gpu(self._cut(seen, camera)),
               "depth": gpu(self._cut(depth, camera, average=True)), "filled": gpu(self._cut(filled, camera, average=True))}
        out["area"] = out["masks"].sum((-2, -1))
        return out

    def window(self, labels, margin=(0.5, 16), factor: int = 1) -> tuple[np.ndarray, tuple[int, int]]:
        """A window around the objects `labels` at every observation, for `Camera.cropped`: (corners (T, 2), each
        observation's top-left pixel as (row, column); size (h, w), the same at every observation).

        The size is the objects' largest box over the video, grown by margin[0] of itself and margin[1] pixels on each
        side; each observation's window is centred on its box (on the image's centre where the objects aren't seen)
        and kept inside the image. factor: give it in the pixels of an image this many times smaller, for a camera
        that is `scaled` before it is `cropped`.
        """
        seen = np.stack([self.masks(b) for b in labels]).any(0)
        rows, cols = seen.any(2), seen.any(1)
        boxes = [(np.flatnonzero(r)[[0, -1]], np.flatnonzero(c)[[0, -1]]) if r.any() else None
                 for r, c in zip(rows, cols)]
        H, W = self.height, self.width
        extent = [max((b[k][1] - b[k][0] + 1 for b in boxes if b is not None), default=n) for k, n in ((0, H), (1, W))]
        h, w = [min(int(np.ceil(e * (1 + 2 * margin[0]))) + 2 * margin[1], n) for e, n in zip(extent, (H, W))]
        corners = np.zeros((len(boxes), 2), dtype=int)
        for t, b in enumerate(boxes):
            cy, cx = ((H - 1) / 2, (W - 1) / 2) if b is None else (b[0].mean(), b[1].mean())
            corners[t] = [int(np.clip(round(cy - h / 2), 0, H - h)), int(np.clip(round(cx - w / 2), 0, W - w))]
        return corners // factor, (h // factor, w // factor)

    def frame(self, t: int, path) -> Path:
        """Save observation t of the video as a PNG; returns the path."""
        Image.fromarray((np.asarray(self.images[t]) * 255).round().clip(0, 255).astype(np.uint8)).save(path)
        return Path(path)

    def _cut(self, a: np.ndarray, camera: Camera, average: bool = False) -> np.ndarray:
        """(T, ..., H, W) images at Z's resolution, cut the way `camera` draws: shrunk by its factor (a mask pixel kept
        where more than half its block is covered; with average=True, a block's mean over its finite values), then
        its window taken."""
        f, (h, w) = camera.factor, (camera.height, camera.width)
        if f > 1:
            H, W = a.shape[-2] // f, a.shape[-1] // f
            blocks = a[..., :H * f, :W * f].reshape(*a.shape[:-2], H, f, W, f)
            if average:
                with warnings.catch_warnings():               # a block without a finite value stays NaN
                    warnings.simplefilter("ignore", RuntimeWarning)
                    a = np.nanmean(blocks, axis=(-3, -1))
            else:
                a = blocks.mean(axis=(-3, -1)) > 0.5
        if camera.corners is None:
            if a.shape[-2:] != (h, w):
                raise ValueError(f"the camera draws {h}x{w}, but Z's images at its factor are {a.shape[-2:]}")
            return a
        rows, cols = camera.corners[:, 0], camera.corners[:, 1]
        if (rows < 0).any() or (cols < 0).any() or (rows + h > a.shape[-2]).any() or (cols + w > a.shape[-1]).any():
            raise ValueError("the camera's window reaches outside the image")
        return np.stack([a[t, ..., r:r + h, c:c + w] for t, (r, c) in enumerate(zip(rows, cols))])


def z_dir(video_id: int | None = None, cache_root: Path | None = None) -> Path:
    vid = config.DEFAULT_VIDEO_ID if video_id is None else int(video_id)
    return Path(cache_root or config.CACHE_ROOT) / f"video_{vid:05d}" / "Z"


def load_Z(video_id: int | None = None, cache_root: Path | None = None) -> Z:
    """The video's Z, from `<cache root>/video_<id>/Z` (default: the experiment's, physcoder.config)."""
    root = z_dir(video_id, cache_root)
    if not (root / "z.json").exists():
        raise FileNotFoundError(f"no Z at {root}; examples/unpack.py unpacks the examples")
    return Z(root)
