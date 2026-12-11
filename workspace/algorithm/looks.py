"""Plain helpers, no steps: the images a step leaves so its result can be looked at, one body at one observation.

A fit can get stuck in a bad local optimum (a body upside down, turned the wrong way, too big and too near, left behind
when it moves fast) that its loss and IoU don't make obvious. These images make it plain. Open them with the Read tool.

`look(Z, body, scale, pose, camera, frame, folder, name)` writes three PNGs and returns their paths and the numbers:
- map: the body's drawn silhouette against its mask, cropped around them, on the frame dimmed to grey: green where both
  are, red drawn only, blue mask only. Red hatched where something else is seen there (another body's mask or scenery)
  and seen nearer than the drawing, so the body may be hidden behind it rather than misplaced. A thin white line marks
  what other bodies and scenery cover; dark blue-grey with a dashed yellow edge, what lies outside the frame. Its header
  gives the visible IoU (both / (both + red + blue), hatched pixels left out), each colour's share, and the depth gap
  where both are (the drawn depth against the observed, as a share of it).
- inserted: the body's mesh alone, flat-shaded over the frame in the colour that stands out most against the pixels it
  covers and the ring around it (CIEDE2000, 10th percentile), outlined in black or white. It is drawn over everything,
  including where it would be hidden. The header names the colour.
- frame: the whole frame, with the map's crop boxed in yellow.

`per_frame(Z, body, scale, poses, camera)` gives the visible IoU at every observation where the body is seen, and
`flagged(ious, reference)` picks the observations to look at: those below FLAG x the reference IoU, grouped into runs
of consecutive observations, the first and the worst of each run, at most MAX_LOOKS.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial.transform import Rotation

from physcoder.scene import Camera, SceneModel
from .losses import OCCLUSION_MARGIN

FLAG = 0.8
"""An observation is flagged for a look when its visible IoU is below this fraction of the reference IoU (the body's at
its anchor). Lower it to look at fewer, only the worst; raise it to look at more."""

MAX_LOOKS = 6
"""The most observations of one body flagged for a look."""

SIDE = 440
"""The map's and the inserted image's size in pixels."""

GREEN, RED, BLUE = np.array((50, 190, 70)), np.array((235, 55, 45)), np.array((60, 110, 245))
OUTSIDE = (34, 38, 52)
_HUES = ["red", "orange", "yellow", "lime", "green", "spring green", "cyan", "azure", "blue", "violet", "magenta", "rose"]
_WHEEL = [np.clip(np.abs(((i / 12 * 6 + np.array([0, 4, 2])) % 6) - 3) - 1, 0, 1) for i in range(12)]
COLOURS = {**{h: tuple(c) for h, c in zip(_HUES, _WHEEL)}, **{f"dark {h}": tuple(0.5 * c) for h, c in zip(_HUES, _WHEEL)},
           "white": (1.0, 1.0, 1.0), "black": (0.06, 0.06, 0.06)}
"""The colours the inserted mesh may be drawn in (RGB in [0, 1])."""


def _font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def at_origin(camera):
    """The camera placed at the world's origin: poses drawn through it are body-to-camera."""
    return Camera(camera.intrinsics, np.broadcast_to(np.eye(4), camera.extrinsics.shape), camera.height, camera.width)


def _vector(pose):
    """(4, 4) body-to-camera -> (7,) position + quaternion."""
    return np.concatenate([pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()])


def _drawn(Z, body, scale, poses, camera, frames, shade_at=()):
    """The body drawn alone at `frames` through the camera at the origin (poses (len(frames), 4, 4) body-to-camera):
    masks and depth (len(frames), H, W), and its shading in white (H, W, 3, in [0, 1]) at the frames in `shade_at`."""
    shape = next(s for s in Z.shapes() if s.label == body)
    view = at_origin(camera).at(list(frames))
    model = SceneModel([shape], {body: scale}, view, poses={body: np.stack([_vector(p) for p in poses])})
    import torch
    with torch.no_grad():
        out = model(soft=False)
    masks, depth = (out["masks"][:, 0] >= 0.5).cpu().numpy(), out["depth"].cpu().numpy()
    light = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            if f in shade_at:
                light[f] = np.asarray(Image.open(model.image(i, Path(tmp) / "s.png", colours={body: (1, 1, 1)})).convert("RGB")) / 255.0
    return masks, depth, light


def _observed(Z, body, camera, frames):
    """Z's observations of the body at `frames`, full size, the body drawn alone: mask, the occluders, the observed depth,
    the edge-filled depth."""
    obs = Z.observe([body], camera.at(list(frames)), alone=True)
    get = lambda k: obs[k].cpu().numpy()
    return get("masks")[:, 0] > 0.5, get("occluders") > 0.5, get("depth"), get("filled")


def classify(mask, drawn, drawn_depth, filled, occluders):
    """Each pixel's class: both, drawn only (plain red), drawn only where an occluder is seen nearer (hatched: hidden, as
    the loss leaves it out), mask only."""
    near = np.isfinite(filled) & (filled > 0) & (filled < drawn_depth - OCCLUSION_MARGIN)
    hatch = drawn & ~mask & occluders & near
    return {"agree": mask & drawn, "red": drawn & ~mask & ~hatch, "hatch": hatch, "blue": mask & ~drawn, "occl": occluders}


def numbers(c, drawn_depth, seen_depth):
    """The visible IoU, each class's pixels, and the depth gap where both are (drawn - observed, over observed)."""
    a, r, h, b = (int(c[k].sum()) for k in ("agree", "red", "hatch", "blue"))
    ok = c["agree"] & np.isfinite(seen_depth) & (seen_depth > 0)
    gap = float(np.median((drawn_depth[ok] - seen_depth[ok]) / seen_depth[ok])) if ok.sum() > 20 else float("nan")
    return {"iou": a / max(a + r + b, 1), "agree": a, "red": r, "hatch": h, "blue": b, "gap": gap}


def per_frame(Z, body, scale, poses, camera, min_px=200):
    """{observation: visible IoU} wherever the body's mask has at least `min_px` pixels and it is posed. poses (T, 4, 4)
    body-to-camera, NaN where unposed."""
    masks = np.asarray(Z.masks(body))
    frames = [f for f in range(len(masks)) if masks[f].sum() >= min_px and np.isfinite(poses[f]).all()]
    if not frames:
        return {}
    out = {}
    for i in range(0, len(frames), 24):                       # a few observations at a time keeps memory small
        chunk = frames[i:i + 24]
        drawn, depth, _ = _drawn(Z, body, scale, poses[chunk], camera, chunk)
        om, occ, sd, fd = _observed(Z, body, camera, chunk)
        for j, f in enumerate(chunk):
            out[f] = numbers(classify(om[j], drawn[j], depth[j], fd[j], occ[j]), depth[j], sd[j])["iou"]
    return out


def flagged(ious, reference):
    """The observations to look at: those below FLAG x `reference`, in runs of consecutive observations; the first and the
    worst of each run, the worst runs first, at most MAX_LOOKS. Returns (observations, runs as [first, last])."""
    bad = sorted(f for f, v in ious.items() if v < FLAG * reference)
    runs, cur = [], []
    for f in bad:
        if cur and f > cur[-1] + 1:
            runs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        runs.append(cur)
    show = []
    for r in sorted(runs, key=lambda r: min(ious[f] for f in r)):
        for f in dict.fromkeys([r[0], min(r, key=ious.get)]):
            if len(show) < MAX_LOOKS:
                show.append(f)
    return sorted(show), [[r[0], r[-1]] for r in runs]


# drawing

def _cut(a, box, fill=0):
    y0, y1, x0, x1 = box
    H, W = a.shape[:2]
    out = np.full((y1 - y0, x1 - x0) + a.shape[2:], fill, dtype=a.dtype)
    sy0, sy1, sx0, sx1 = max(y0, 0), min(y1, H), max(x0, 0), min(x1, W)
    if sy1 > sy0 and sx1 > sx0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0:sy1, sx0:sx1]
    return out


def _outside(box, H, W):
    y0, y1, x0, x1 = box
    yy, xx = np.mgrid[y0:y1, x0:x1]
    return (yy < 0) | (yy >= H) | (xx < 0) | (xx >= W)


def _mark_outside(arr, out):
    arr[out] = OUTSIDE
    edge = ndimage.binary_dilation(out, iterations=2) & ~out
    yy, xx = np.nonzero(edge)
    dash = ((yy + xx) // 8) % 2 == 0
    arr[yy[dash], xx[dash]] = (255, 220, 0)
    return arr


def _box(c, pad=0.3):
    ys, xs = np.nonzero(c["agree"] | c["red"] | c["hatch"] | c["blue"])
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    half = max(ys.max() - ys.min(), xs.max() - xs.min(), 24) * (0.5 + pad)
    return int(cy - half), int(cy + half), int(cx - half), int(cx + half)


def _resize(arr, box, H, W, nearest):
    im = Image.fromarray(arr).resize((SIDE, SIDE), Image.NEAREST if nearest else Image.BILINEAR)
    out = np.asarray(Image.fromarray(_outside(box, H, W)).resize(im.size, Image.NEAREST))
    return np.asarray(im).copy(), out


def _map(frame, c, box):
    H, W = frame.shape[:2]
    g = _cut(frame, box).astype(float).mean(-1, keepdims=True).repeat(3, -1) * 0.38
    a = g.copy()
    for k, col in (("agree", GREEN), ("red", RED), ("blue", BLUE)):
        m = _cut(c[k], box)
        a[m] = 0.15 * g[m] + 0.85 * col
    hm = _cut(c["hatch"], box)
    yy, xx = np.mgrid[box[0]:box[1], box[2]:box[3]]
    stripes = ((xx + yy) // max(2, (box[1] - box[0]) // 90)) % 2 == 0
    a[hm] = RED * 0.85
    a[hm & stripes] = (40, 40, 40)
    arr, out = _resize(a.astype(np.uint8), box, H, W, nearest=True)
    occl = np.asarray(Image.fromarray(_cut(c["occl"], box)).resize((SIDE, SIDE), Image.NEAREST))
    arr[occl & ~ndimage.binary_erosion(occl, iterations=2)] = (255, 255, 255)
    return Image.fromarray(_mark_outside(arr, out))


def _lab(rgb):
    c = np.asarray(rgb, float) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _de2000(a, b):
    """CIEDE2000 colour difference between CIELAB arrays, broadcast (..., 3)."""
    L1, a1, b1 = np.moveaxis(np.asarray(a, float), -1, 0)
    L2, a2, b2 = np.moveaxis(np.asarray(b, float), -1, 0)
    Cm = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    G = 0.5 * (1 - np.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p, h2p = np.degrees(np.arctan2(b1, a1p)) % 360, np.degrees(np.arctan2(b2, a2p)) % 360
    dL, dC = L2 - L1, C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(C1p * C2p == 0, 0, dh)
    dH = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh / 2))
    Lm, Cmp, hs = (L1 + L2) / 2, (C1p + C2p) / 2, h1p + h2p
    hm = np.where(C1p * C2p == 0, hs, np.where(np.abs(h1p - h2p) <= 180, hs / 2, np.where(hs < 360, (hs + 360) / 2, (hs - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hm - 30)) + 0.24 * np.cos(np.radians(2 * hm)) + 0.32 * np.cos(np.radians(3 * hm + 6))
         - 0.2 * np.cos(np.radians(4 * hm - 63)))
    SL = 1 + 0.015 * (Lm - 50) ** 2 / np.sqrt(20 + (Lm - 50) ** 2)
    SC, SH = 1 + 0.045 * Cmp, 1 + 0.015 * Cmp * T
    RT = -2 * np.sqrt(Cmp ** 7 / (Cmp ** 7 + 25.0 ** 7)) * np.sin(np.radians(60 * np.exp(-(((hm - 275) / 25) ** 2))))
    return np.sqrt((dL / SL) ** 2 + (dC / SC) ** 2 + (dH / SH) ** 2 + RT * (dC / SC) * (dH / SH))


def _shown(frame, light, cover, colour):
    return 0.2 * frame[cover].astype(float) + 0.8 * 255.0 * light[cover] * np.asarray(colour)


def contrasting(frame, light, cover):
    """(name, colour, outline (RGB, name)): the colour from COLOURS that stands out most against the pixels the mesh
    covers and the ring just outside it, by the 10th percentile of the CIEDE2000 difference (the worse of the two); and
    the outline, black or white, that stands out more against the ring."""
    ys, xs = np.nonzero(cover)
    size = max(np.ptp(ys), np.ptp(xs), 1)
    ring = ndimage.binary_dilation(cover, iterations=max(3, int(0.06 * size))) & ~cover
    edge = cover & ~ndimage.binary_erosion(cover, iterations=2)
    under, around = _lab(frame[cover]), _lab(frame[ring])
    score = lambda col: min(np.percentile(_de2000(_lab(_shown(frame, light, cover, col)), under), 10),
                            np.percentile(_de2000(around, _lab(np.median(_shown(frame, light, edge, col), 0))), 10))
    name = max(COLOURS, key=lambda n: score(COLOURS[n]))
    line = max((((255, 255, 255), "white"), ((15, 15, 15), "black")),
               key=lambda o: np.percentile(_de2000(around, _lab(np.array(o[0], float))), 10))
    return name, COLOURS[name], line


def _inserted(frame, box, light, cover, colour, line):
    H, W = frame.shape[:2]
    cy, cx, half = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2, max(box[1] - box[0], box[3] - box[2]) * 0.8
    big = (int(cy - half), int(cy + half), int(cx - half), int(cx + half))
    comp = frame.astype(float).copy()
    if cover.any():
        comp[cover] = _shown(frame, light, cover, colour)
        comp[cover & ~ndimage.binary_erosion(cover, iterations=max(1, int(0.004 * max(H, W))))] = line[0]
    arr, out = _resize(_cut(comp.astype(np.uint8), big), big, H, W, nearest=False)
    return Image.fromarray(_mark_outside(arr, out))


def _header(im, lines, legend=None):
    font, bold = _font(14), _font(15, True)
    w = max(im.width, 560)
    hh = 22 + 19 * (len(lines) - 1)
    meas = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    rows, x = [[]], 8
    for col, text in legend or []:
        step = 35 + int(meas.textlength(text, font=font))
        if x + step > w and rows[-1]:
            rows.append([])
            x = 8
        rows[-1].append((col, text, x))
        x += step
    lh = 22 * len(rows) + 6 if legend else 0
    out = Image.new("RGB", (w, hh + im.height + lh), (24, 26, 28))
    out.paste(im, (0, hh))
    d = ImageDraw.Draw(out)
    d.text((8, 4), lines[0], font=bold, fill=(240, 240, 240))
    for i, t in enumerate(lines[1:]):
        d.text((8, 24 + 19 * i), t, font=font, fill=(205, 210, 215))
    for r, row in enumerate(rows if legend else []):
        y = hh + im.height + 6 + 22 * r
        for col, text, x in row:
            if isinstance(col, str) and col == "hatch":
                yy, xx = np.mgrid[:14, :14]
                a = np.zeros((14, 14, 3), np.uint8)
                a[:] = RED
                a[((xx + yy) // 3) % 2 == 0] = (40, 40, 40)
                out.paste(Image.fromarray(a), (x, y))
            elif isinstance(col, str):
                d.rectangle([x, y, x + 13, y + 13], outline=(255, 255, 255), width=2)
            else:
                d.rectangle([x, y, x + 13, y + 13], fill=tuple(int(v) for v in col))
            d.text((x + 19, y - 1), text, font=font, fill=(225, 225, 225))
    return out


def look(Z, body, scale, pose, camera, frame, folder, name, step_name, reference=None):
    """Write the map, inserted and frame images of the body at observation `frame` (pose (4, 4) body-to-camera, through
    `camera`, surfaces') into `folder`, as `<name>_map.png`, ... Returns {"map", "inserted", "frame": paths, "iou", "gap"}.
    `reference`: the IoU the header compares with (the anchor's), for a flagged observation."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    drawn, depth, light = _drawn(Z, body, scale, pose[None], camera, [frame], shade_at=(frame,))
    om, occ, sd, fd = _observed(Z, body, camera, [frame])
    c = classify(om[0], drawn[0], depth[0], fd[0], occ[0])
    s = numbers(c, depth[0], sd[0])
    rgb = (np.clip(np.asarray(Z.images[frame])[..., :3], 0, 1) * 255).astype(np.uint8)
    total = max(s["agree"] + s["red"] + s["hatch"] + s["blue"], 1)
    pct = lambda n: f"{100 * n / total:.0f}%"
    gap = "n/a" if not np.isfinite(s["gap"]) else f"drawn {abs(s['gap']) * 100:.1f}% {'farther' if s['gap'] > 0 else 'nearer'} than seen"
    title = f"{body}  ·  obs {frame}  ·  {step_name}"
    l2 = f"visible IoU {s['iou']:.2f}" + (f"  (anchor {reference:.2f}, flagged below {FLAG * reference:.2f})" if reference is not None else "")
    l3 = f"of drawn or mask: both {pct(s['agree'])}, drawn only {pct(s['red'])}, hatched {pct(s['hatch'])}, mask only {pct(s['blue'])}"
    legend = [(GREEN, "both"), (RED, "drawn only"), ("hatch", "drawn only, something nearer is seen: may be hidden"),
              (BLUE, "mask only"), ("line", "other bodies and scenery"), (OUTSIDE, "outside the frame")]
    paths = {k: folder / f"{name}_{k}.png" for k in ("map", "inserted", "frame")}
    if not (c["agree"] | c["red"] | c["hatch"] | c["blue"]).any():
        box = (0, rgb.shape[0], 0, rgb.shape[1])
    else:
        box = _box(c)
    _header(_map(rgb, c, box), [title, l2, l3, f"depth where both: {gap}"], legend).save(paths["map"], optimize=True)
    cover = drawn[0]
    if cover.any():
        colour_name, colour, line = contrasting(rgb, light[frame], cover)
        lines = [f"{body}  ·  obs {frame}  ·  mesh inserted", f"the mesh is drawn in {colour_name}, outlined in {line[1]},",
                 "over everything, including where it would be hidden"]
    else:
        colour, line = (1, 1, 1), ((255, 255, 255), "white")
        lines = [f"{body}  ·  obs {frame}  ·  mesh inserted", "the mesh is not drawn in this frame (outside it)"]
    _header(_inserted(rgb, box, light[frame], cover, colour, line), lines).save(paths["inserted"], optimize=True)
    im = Image.fromarray(rgb)
    ImageDraw.Draw(im).rectangle([max(box[2], 0), max(box[0], 0), min(box[3], im.width - 1), min(box[1], im.height - 1)],
                                 outline=(255, 230, 0), width=3)
    im = im.resize((560, round(im.height * 560 / im.width)), Image.BILINEAR)
    _header(im, [f"obs {frame}  ·  the frame", "yellow box: the map's crop"]).save(paths["frame"], optimize=True)
    return {**{k: str(p) for k, p in paths.items()}, "iou": round(s["iou"], 3),
            "gap": None if not np.isfinite(s["gap"]) else round(s["gap"], 4)}
