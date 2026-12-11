"""The method's steps: everything that turns Z into a reconstruction. EDITABLE.

Built on the interface documented in API.md. One module per part of the method, in the order reconstruct.py calls
them; each module's docstring states its method, its steps (the functions marked `@step`), what they take and return,
and their settings.

Diagnostics: each step notes what it found (`physcoder.record.note`); its module's docstring says what.

  surfaces      fit: the static flat surfaces in Z's frame: the ground a RANSAC plane, every other surface one prism
                (its largest Open3D planar patch)
  scale         start, search, per body: its scale, and its pose at one observation (CMA-ES against its mask and depth)
  pose          track, per body: its pose wherever it is seen, tracked outward from that pose (CMA-ES per observation)
  contact       rescale, per body listed in CONTACTS: its scale and track corrected from a contact seen in the frames
  vis_ref_glob  refine: poses, scales and the camera refined jointly (Adam through the differentiable renderer)
  extrapolate   fill: poses where bodies aren't seen (a Matern-3/2 GP on the positions, the nearest orientation)
  collision     shape, per body: its collision geometry; Z's static bodies held still
  gravity       direction: which way gravity pulls (against the ground's normal by default; free flights in the tracks
                can say otherwise), and the scale to metres from free falls in the masks (flight); world: the world
                frame, z along the ground's normal
  dynamics      fit: initial states and materials (CMA-ES single shooting through the simulator), one call per
                phase (start=, bodies=, horizon=, ...); groups: bodies that never touch; merge (plain)
  losses        plain helpers, no steps: the loss terms the steps' objectives are built from (pixel, continuity,
                pose_distance, overlaps)
  geometry      plain helpers, no steps: shapes' hulls and the gaps between them (gravity, dynamics)
  flight        plain helpers, no steps: free falls fitted to the masks, the scale (gravity)
  rescale       plain helpers, no steps: Z rescaled to median depth 1, and the world rescaled to metres (reconstruct.py)
"""
