"""R, the renderer: soft, differentiable silhouettes (and depth) of meshes at poses, through pinhole cameras.

    from physcoder.engine import render
    meshes = [render.load_mesh(Z.mesh_path(b)) for b in bodies]      # or render.primitive("sphere"), ...
    proj = render.projection(intrinsics, height, width)              # (T, 4, 4): camera frame -> clip
    cov = render.silhouettes(meshes, poses, sizes, proj, height, width)          # (T, B, H, W) in [0, 1]
    cov, depth = render.silhouettes(meshes, poses, sizes, proj, height, width, depth=True)

One drawing path. Each mesh's vertices are scaled per axis by its size (half-extents along the
mesh's axes, for unit meshes) and placed by its body-to-camera pose (camera frame: x right,
y down, z forward). All meshes are drawn together with depth testing, so each body's channel is
the part of it that is VISIBLE: a body is not drawn where something is in front of it. The last
`occluders` meshes hide what is behind them but get no channel (the Scene draws the floor
that way). Coverage is antialiased (soft), which makes it differentiable with respect to the
poses, sizes and projection; `soft=False` gives the hard coverage instead. Rows run top to
bottom, like Z's masks.
"""
from __future__ import annotations

import numpy as np

NEAR, FAR = 0.1, 100.0
"""Clipping distances of the projection (m)."""

_CTX = []


def _glctx():
    """One rasteriser context per process."""
    if not _CTX:
        import nvdiffrast.torch as dr
        _CTX.append(dr.RasterizeCudaContext())
    return _CTX[0]


def load_mesh(path):
    """(vertices (V, 3) float32, faces (F, 3) int32) of a mesh file on the GPU, e.g. Z.mesh_path(label)."""
    import torch
    import trimesh
    mesh = trimesh.load(path, process=False)
    return (torch.tensor(mesh.vertices, dtype=torch.float32, device="cuda"),
            torch.tensor(mesh.faces, dtype=torch.int32, device="cuda"))


def primitive(shape: str):
    """The unit mesh of a primitive, "sphere", "box" or "cylinder" (axis z), half-extents 1, on the GPU."""
    import torch
    import trimesh
    if shape == "sphere":
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    elif shape == "box":
        mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    elif shape == "cylinder":
        mesh = trimesh.creation.cylinder(radius=1.0, height=2.0)
    else:
        raise ValueError(f"unknown primitive {shape!r}; known: sphere, box, cylinder")
    return (torch.from_numpy(mesh.vertices.astype(np.float32)).cuda(),
            torch.from_numpy(mesh.faces.astype(np.int32)).cuda())


def projection(intrinsics, height: int, width: int):
    """Projection matrices (T, 4, 4) from camera frame to clip space, for (T, 3, 3) pinhole intrinsics.

    Numpy intrinsics are converted in float64; torch intrinsics keep their gradients.
    """
    import torch
    flip = np.diag([1.0, -1.0, -1.0, 1.0])            # computer-vision camera axes -> OpenGL's
    if torch.is_tensor(intrinsics):
        K = intrinsics
        n, zero = K.shape[0], torch.zeros(K.shape[0], device=K.device)
        rows = [torch.stack([2.0 * K[:, 0, 0] / width, zero, 1.0 - 2.0 * K[:, 0, 2] / width, zero], dim=-1),
                torch.stack([zero, 2.0 * K[:, 1, 1] / height, 2.0 * K[:, 1, 2] / height - 1.0, zero], dim=-1),
                torch.tensor([0.0, 0.0, (FAR + NEAR) / (NEAR - FAR), 2.0 * FAR * NEAR / (NEAR - FAR)],
                             device=K.device).expand(n, 4),
                torch.tensor([0.0, 0.0, -1.0, 0.0], device=K.device).expand(n, 4)]
        return torch.stack(rows, dim=1) @ torch.tensor(flip, dtype=torch.float32, device=K.device)
    K = np.asarray(intrinsics, dtype=np.float64).reshape(-1, 3, 3)
    proj = np.zeros((len(K), 4, 4))
    proj[:, 0, 0] = 2.0 * K[:, 0, 0] / width
    proj[:, 1, 1] = 2.0 * K[:, 1, 1] / height
    proj[:, 0, 2] = 1.0 - 2.0 * K[:, 0, 2] / width
    proj[:, 1, 2] = 2.0 * K[:, 1, 2] / height - 1.0
    proj[:, 2, 2] = (FAR + NEAR) / (NEAR - FAR)
    proj[:, 2, 3] = 2.0 * FAR * NEAR / (NEAR - FAR)
    proj[:, 3, 2] = -1.0
    return torch.tensor(proj @ flip, dtype=torch.float32, device="cuda")


def silhouettes(meshes, poses, sizes, proj, height: int, width: int, *, occluders: int = 0,
                soft: bool = True, depth: bool = False):
    """Visible silhouettes of meshes drawn together, one channel per mesh except the last `occluders`.

    Args:
        meshes: per mesh, (vertices (V, 3), faces (F, 3) int32) on the GPU.
        poses: (T, M, 4, 4) torch, each mesh's body-to-camera transform per frame.
        sizes: (M, 3) torch, per-axis scale of each mesh's vertices.
        proj: (T, 4, 4) from `projection`.
        height, width: the image size drawn.
        occluders: how many of the last meshes hide others without a channel of their own.
        soft: antialiased coverage (differentiable); False gives hard 0/1 coverage.
        depth: also return the camera-frame depth (m) of the nearest surface, 0 where nothing is drawn.
    Returns:
        (T, M - occluders, H, W) coverage in [0, 1], or (coverage, depth (T, H, W)) with depth=True.
    """
    import nvdiffrast.torch as dr
    import torch
    T, n = poses.shape[0], len(meshes) - occluders
    vertices, faces, hot, owner, offset = [], [], [], [], 0
    for m, (mesh_v, mesh_f) in enumerate(meshes):
        scaled = mesh_v * sizes[m]
        vertices.append(torch.einsum("tij,vj->tvi", poses[:, m, :3, :3], scaled) + poses[:, m, None, :3, 3])
        faces.append(mesh_f + offset)
        row = torch.zeros((mesh_v.shape[0], n), device=mesh_v.device)
        if m < n:
            row[:, m] = 1.0
        hot.append(row)
        owner.append(torch.full((mesh_f.shape[0],), m, device=mesh_v.device))
        offset += mesh_v.shape[0]
    placed = torch.cat(vertices, dim=1)
    all_faces = torch.cat(faces, dim=0).contiguous()
    homogeneous = torch.cat([placed, torch.ones_like(placed[..., :1])], dim=-1)
    clip = torch.einsum("tij,tvj->tvi", proj, homogeneous).contiguous()
    rast, _ = dr.rasterize(_glctx(), clip, all_faces, resolution=[height, width])
    if soft:
        coverage, _ = dr.interpolate(torch.cat(hot, dim=0)[None].expand(T, -1, -1).contiguous(), rast, all_faces)
        coverage = dr.antialias(coverage, rast, clip, all_faces).permute(0, 3, 1, 2).clamp(0, 1)
    else:                                              # the triangle id says which mesh covers a pixel
        tri = rast[..., 3].long()
        drawn = torch.cat([torch.full((1,), -1, device=tri.device), torch.cat(owner)])[tri]
        coverage = (drawn[:, None] == torch.arange(n, device=tri.device)[None, :, None, None]).float()
    coverage = torch.flip(coverage, dims=[-2])         # the rasteriser writes rows bottom-up
    if not depth:
        return coverage
    z, _ = dr.interpolate(placed[..., 2:3].contiguous(), rast, all_faces)
    return coverage, torch.flip(z[..., 0], dims=[-2])


# --------------------------------------------------------------------------- #
# Drawing objects at poses: what physcoder.scene.SceneModel calls
# --------------------------------------------------------------------------- #

FRAMES_PER_DRAW = 64
"""How many frames are rasterised in one GPU call. Every call draws exactly this many, padding the last one, because
the GPU rounds batched products slightly differently for different batch sizes: padding keeps each frame's pixels
independent of what it was drawn with."""


def upload(visuals) -> list:
    """Triangle meshes [(vertices (V, 3), faces (F, 3)), ...] as GPU tensors, the form `silhouettes` takes."""
    import torch
    return [(torch.tensor(np.asarray(v), dtype=torch.float32, device="cuda"),
             torch.tensor(np.asarray(f), dtype=torch.int32, device="cuda")) for v, f in visuals]


def draw(meshes, q, scale, K, E, height: int, width: int, *, static: int = 0, soft: bool = True, depth: bool = True):
    """Dynamic objects at poses, drawn together with static ones that hide them, through one camera per observation.

    Args:
        meshes: from `upload`: the B dynamic objects' meshes, then the `static` objects' (in world coordinates).
        q: (..., T, B, 7) positions and quaternions (x, y, z, w), world frame.
        scale: (..., B) each dynamic object's scale; a leading candidate axis, if any, matches q's.
        K, E: (..., T, 3, 3) intrinsics and (..., T, 4, 4) world -> camera extrinsics; a leading candidate axis is
            optional.
    Any input may be a torch tensor with gradients, and the outputs keep them.
    Returns:
        (masks (..., T, B, h, w), depth (..., T, h, w) or None, origin (..., T, B)): each dynamic object's visible
        coverage; the camera z of the nearest surface; the camera z of each dynamic object's origin.
    """
    import torch
    q = _as(q, torch.float64)                            # transforms in double precision, then drawn in single:
    lead, (T, B) = q.shape[:-3], q.shape[-3:-1]          # rounding moves edge pixels otherwise
    world = torch.zeros(q.shape[:-1] + (4, 4), dtype=torch.float64, device="cuda")      # object -> world
    s = _as(scale, torch.float64)[..., None, :, None, None]                              # (..., 1, B, 1, 1)
    world[..., :3, :3] = _rotation(q[..., 3:]) * s       # each object's scale folded into its transform, so
    world[..., :3, 3] = q[..., :3]                       # candidates with different scales draw in one batch
    world[..., 3, 3] = 1.0
    view = _as(E, torch.float64).expand(*lead, T, 4, 4).reshape(-1, 4, 4)                # one per frame
    if torch.is_tensor(K):                               # one projection per frame
        proj = projection(K.to(device="cuda", dtype=torch.float32).expand(*lead, T, 3, 3).reshape(-1, 3, 3),
                          height, width)
    else:
        proj = projection(np.broadcast_to(np.asarray(K, dtype=np.float64), (*lead, T, 3, 3)).reshape(-1, 3, 3),
                          height, width)
    frames, F, M = world.reshape(-1, B, 4, 4), FRAMES_PER_DRAW, len(meshes)
    ones = torch.ones((M, 3), device="cuda")             # the scales are in the transforms
    placed_all = view[:, None] @ frames                  # object -> camera, every frame
    masks, depths = [], []
    for i in range(0, len(frames), F):                   # FRAMES_PER_DRAW frames per call, the last one padded
        idx = torch.arange(i, i + F, device="cuda").clamp(max=len(frames) - 1)
        placed = placed_all[idx]
        if static:                                       # static objects' geometry is in the world already
            placed = torch.cat([placed, view[idx][:, None].expand(F, static, 4, 4)], dim=1)
        out = silhouettes(meshes, placed.float(), ones, proj[idx], height, width, occluders=static, soft=soft,
                          depth=depth)
        m = min(F, len(frames) - i)
        if depth:
            out, d = out
            depths.append(d[:m])
        masks.append(out[:m])
    masks = torch.cat(masks).reshape(*lead, T, B, height, width)
    drawn = torch.cat(depths).reshape(*lead, T, height, width) if depth else None
    return masks, drawn, placed_all[..., 2, 3].float().reshape(*lead, T, B)


def shaded(dynamic, static, q, scale, K, E, colours, height: int, width: int) -> np.ndarray:
    """(H, W, 3) uint8: an image of objects, flat-shaded, through one camera (K (3, 3), E (4, 4)).

    dynamic: [(vertices, faces), ...] unit meshes at poses q (B, 7) and scales (B,), each in its colour (RGB in
    [0, 1]); an object whose pose isn't finite is left out. static: [(vertices, faces, colour), ...] in world
    coordinates. Each triangle is lit by how directly it faces a light above the camera's left, both sides alike, since
    some meshes are wound inside out.
    """
    import nvdiffrast.torch as dr
    import torch
    from scipy.spatial.transform import Rotation
    parts = []                                   # (world vertices, faces, colour)
    for (v, f), size, pose, colour in zip(dynamic, scale, q, colours):
        if np.isfinite(pose).all():
            parts.append((v * size @ Rotation.from_quat(pose[3:]).as_matrix().T + pose[:3], f, colour))
    parts += [(v, f, c) for v, f, c in static]
    offsets = np.cumsum([0] + [len(v) for v, *_ in parts])
    gpu = lambda a, dtype=torch.float32: torch.tensor(np.concatenate(a), dtype=dtype, device="cuda")
    verts = gpu([v @ E[:3, :3].T + E[:3, 3] for v, *_ in parts])                          # camera coordinates
    faces = gpu([f + o for (_, f, _), o in zip(parts, offsets)], torch.int32).contiguous()
    colour = gpu([np.tile(c, (len(f), 1)) for _, f, c in parts])                            # per triangle
    fl = faces.long()
    normal = torch.cross(verts[fl[:, 1]] - verts[fl[:, 0]], verts[fl[:, 2]] - verts[fl[:, 0]], dim=1)
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-12)
    light = torch.tensor([-0.4, -0.6, -1.0], device="cuda") / np.linalg.norm([-0.4, -0.6, -1.0])   # towards it
    brightness = 0.3 + 0.7 * (normal @ light).abs()
    proj = projection(np.asarray(K, dtype=np.float64)[None], height, width)[0]
    clip = (torch.cat([verts, torch.ones_like(verts[:, :1])], dim=1) @ proj.T)[None].contiguous()
    rast, _ = dr.rasterize(_glctx(), clip, faces, resolution=[height, width])
    tri = rast[0, ..., 3].long() - 1                         # each pixel's triangle, -1 where nothing is drawn
    t = tri.clamp(min=0)
    image = torch.where((tri >= 0)[..., None], colour[t] * brightness[t][..., None],
                        torch.tensor((0.15, 0.15, 0.15), device="cuda"))
    image = dr.antialias(image[None].contiguous(), rast, clip, faces)[0]
    image = torch.flip(image, dims=[0])                  # the rasteriser writes rows bottom-up
    return (image.clamp(0, 1) * 255).round().byte().cpu().numpy()


def _as(a, dtype):
    """`a` as a CUDA tensor of `dtype`, keeping its gradients if it is one."""
    import torch
    if torch.is_tensor(a):
        return a.to(device="cuda", dtype=dtype)
    return torch.tensor(np.asarray(a, dtype=np.float64), dtype=dtype, device="cuda")


def _rotation(quat):
    """Rotation matrices (..., 3, 3) of unit quaternions (..., 4) (x, y, z, w). Torch, differentiable."""
    import torch
    x, y, z, w = quat.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*quat.shape[:-1], 3, 3)
