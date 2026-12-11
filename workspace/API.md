# The interface

Everything the method uses. `reconstruct.py` and `algorithm/` import only from `physcoder` (`load_Z`, `submit`),
`physcoder.data`, `physcoder.record`, `physcoder.scene`, `physcoder.engine.geometry`, `physcoder.evaluate` and `physcoder.config`, and only what this page
documents.

## Conventions

- **The world frame.** Z's own camera and point map are in the front end's frame, world_raw, and the steps up to
  gravity work in it: the `surfaces` step fits the static surfaces there, the ground (usually the floor) as a plane
  n . x <= c. The `gravity` step chooses `down` (-n by default) and then fixes the world frame (`gravity.world`): z along
  the ground's normal, the origin on the ground, which becomes the plane z = 0. Dynamics and E work in that frame.
- **Units:** seconds, radians, kilograms. Lengths are in the world's unit: Z's own is unknown (program.md, "Scale"),
  and the simulator takes lengths as metres (its gravity is 9.81 m/s²). Where this page says m, read the world's unit.
- **Poses** `q` are (7,): position, then a unit quaternion (x, y, z, w). **Velocities** `qd` are (6,): linear (m/s),
  then angular (rad/s), both along the world axes.
- **Cameras** are OpenCV's: x right, y down, z forward. Extrinsics map world to camera coordinates. Images are stored
  with their rows top to bottom; pixel (row, column).
- **Shapes of arrays:** T observations, B dynamic objects (bodies), L objects observed, P candidates.
- **Candidates:** a parameter given with an extra leading axis of P candidates is evaluated for all of them in one
  call, and every output has that axis too.
- **Numpy or torch:** parameters may be either. Torch tensors that require gradients give outputs with gradients.
  Drawn images are torch tensors on the GPU.

## A run: steps, diagnostics and reuse (`physcoder`, `physcoder.record`)

```python
from physcoder import load_Z, submit
from physcoder.record import folder, note, step

@step
def track(Z, body, scale, camera, seed=0):    # recorded, and reused when its code and arguments are unchanged
    ...
    note("iou", 0.93)           # a diagnostic of this call
    folder() / "obs12.png"      # this call's folder, for anything else it saves
    return poses                # its output

Z = load_Z()                    # the video's observations (next section)
poses = {b: track(Z, b, scales[b], camera) for b in Z.bodies}   # one call per body: each one reused on its own
...
submit(Reconstruction(...))     # E: scores (S, C), writes the run's record, logs a submission, prints the score
```

- `load_Z()`: the method's only access to data.
- `submit(reconstruction)`: the only way a run produces a score (see program.md for what it writes and prints). Each
  call is a submission, logged in `runs/submissions.tsv`; the session's result is its best submission within the
  budget. Every one of Z's bodies must be in the reconstruction, as a dynamic object or held still (`Shape.fixed`); Z's dynamic
  bodies (`Z.scored`) must be dynamic. A run stopped before it is recorded all the same, and submits nothing.
- `@step`: a function of the method whose calls are recorded and reused, during a run.
  - *Recorded:* each call is logged in the run's `calls.jsonl` under the step's name, `module.function` (e.g.
    "pose.track"), with its arguments (summarised), whether it was reused, its seconds and its diagnostics; its output
    (what it returns) is kept. `note(key, value)`: a diagnostic of the call running now (any value; outside a step, it
    is printed). `folder()`: that call's folder, `<run_dir>/calls/<seq>_<name>/`.
  - *Reused:* a call returns its stored result, without running, when the step's code (with the top-level definitions
    of its file it uses, and every file of the method its file imports) and its arguments (defaults included) are
    unchanged. Its diagnostics and folder come back with it, and it counts the seconds it took when it ran, so a run's
    `total_seconds` is a from-scratch time. What the calling code does isn't part of the key: one call per body, with
    what differs for a body as an argument, lets a change for one body rerun only its calls. A call isn't kept if its
    result can't be pickled or it changed its arguments in place. What a key can't see (a file the code reads,
    unseeded randomness) isn't caught: keep it out of steps. To draw a stochastic call again, change its seed.
  - A step called inside another step runs as plain code: its notes are the outer step's.
- In analysis scripts: `physcoder.record.load_call(run_dir, "pose.track", body="ball")` gives a call's full diagnostics,
  `physcoder.record.load_output(run_dir, "pose.track", body="ball")` its output. The name may be a module's ("pose");
  arguments pick one call of several; without them, it is the last call of that name. A sequence number picks one call.
  `physcoder.submit.load_scene(run_dir)` gives the run's `(Z, reconstruction)`.

## Z, the observations (`load_Z()`)

- `Z.bodies`: the bodies' labels, in order; each has a mesh. `Z.support`: the label of what they stand on (its masks mark the
  surfaces under them). `Z.surfaces`: the static surfaces Z gives as masks only, with no mesh (the support): the scene needs them,
  built from their masked points. `Z.body(label)`: `.role` ("dynamic"; "static": scenery that
  shouldn't move, given as a mesh; "support"), `.description`, `.keyframes`. `Z.scored`: the dynamic
  bodies; E scores them and the static ones (`Z.scenery`) alike. A static body is held still at its pose
  (`Shape.fixed`), where it never moves and its materials are still fitted. Its mesh is given because placing it from
  its mask and depth is far easier than building its shape: use it.
- `Z.dataset`, `Z.video_id`, `Z.n_obs` (T), `Z.height`, `Z.width`, `Z.observation_times` (T,) seconds: the clock
  the simulator runs on. `Z.fps`.
- `Z.masks(label)` (T, H, W) bool; `Z.mask_area(label)` (T,). `Z.points` (T, H, W, 3) the point map, world_raw;
  `Z.points_conf` (T, H, W) its confidence; `Z.images` (T, H, W, 3) in [0, 1]. `Z.camera`: the front end's camera
  (a `Camera`, world_raw).
- `Z.shapes(threshold=None)`: every body as a `Shape`: drawn as its unit mesh, colliding as its mesh's convex pieces at
  CoACD's `threshold` (default: the simulator's collision_threshold).
  Smaller is finer. The static surfaces aren't among them: Z gives them as masks only, and the `surfaces` step fits them.
- `Z.scenery`: the static bodies (role "static").
- `Z.observe(labels, camera, min_confidence=None, static=(), alone=False)`: what a model of the objects `labels` drawn
  through `camera` is compared with, cut the way that camera draws (its observations, resolution and window); `static`,
  Z's bodies the model holds still (drawn); `alone`, the model draws `labels` only, without the static surfaces (a step
  fitting one body at a time). GPU tensors: `"masks"` (T, L, h, w); `"occluders"` (T, h, w), 1 where an object seen but
  not drawn is seen (Z's other bodies, and with `alone` the ground and the other surfaces too), which may hide these
  where it is seen nearer; `"depth"` (T, h, w), the point map's camera-frame depth, NaN where unknown or less confident
  than `min_confidence`; `"filled"` (T, h, w), the depth with each gap inside a mask (masks' edges have no depth) filled
  from the nearest pixel of the same mask, for the occlusion test only; `"area"` (T, L) mask pixels. Shrinking keeps a mask pixel when more than half its block is covered, and averages
  depth.
- `Z.window(labels, margin=(0.5, 16), factor=1)`: `(corners (T, 2), (h, w))` for `Camera.cropped`: a window around
  the objects' masks at every observation, one size for all, grown by margin[0] of itself and margin[1] pixels.
  `factor`: for a camera `scaled` by it before it is cropped.
- `Z.frame(t, path)`: observation t of the video, saved as a PNG (look at it with your file viewer).

## The scene (`physcoder.scene`)

**`Shape(label, visual, collision, static=False)`**: one object. `visual` is its triangle mesh `(vertices (V, 3),
faces (F, 3))`, what is drawn; `collision` is a list of `Piece`s, what collides. A dynamic object is in its own unit
frame and has one isotropic scale; a static one is in the world frame at its real size, and never moves.
`shape.fixed(scale, pose)`: a dynamic shape held still, a static shape with the same label, placed at `scale` and
`pose` (7,); a static object collides as hulls, so an exact primitive becomes one (a box exactly, a sphere or cylinder as
a fine polygon).

**`Piece(kind, points=None, size=None)`**: `"hull"` (the convex hull of `points` (n, 3)); `"sphere"` (size: radius),
`"box"` (size: 3 half-extents), `"cylinder"` (size: radius, half-height along z), exact and centred on the object's
origin; `"plane"`: an unbounded plane, `points` its normal and offset (n, c) with the solid n . x <= c (default z = 0,
everything below it; the ground; static only; the simulator takes only z = 0). Exact primitives matter for simulation: a sphere
made of triangles rolls on its facets.

**`convex_pieces(vertices, faces, threshold)`**: a mesh broken into hull pieces (CoACD), finer for a smaller
threshold; a coarse one fills hollows (a sofa's seat).

**`Camera(intrinsics (T, 3, 3), extrinsics (T, 4, 4), height, width)`**: one camera per observation. It remembers
how it was cut from Z's, so `Z.observe` cuts the observations the same way:
- `camera.at(frames)`: those rows (indices may repeat);
- `camera.scaled(factor)`: an image `factor` times smaller, cheaper to draw;
- `camera.cropped(corners, size)`: only a window of each row's image, much cheaper (corners from `Z.window`).
`Camera(..., frames=...)` sets which of Z's observations each row is, e.g. one view repeated at several observations.

**`Materials`**: the simulator's per-candidate parameters, a table with one row per body ("body" parameters) or one
per body then one per static object ("shape" parameters), by label:

| parameter | per | width | units | meaning |
|---|---|---|---|---|
| mass | body | 1 | kg | only ratios between bodies are observable |
| mass_spread | body | 3 | - | the mass's second moments along the principal axes over the shape's at uniform density: how far it spreads (a hollow can spreads it out); any positive values are a body that can exist |
| com_offset | body | 3 | m | centre of mass from the shape's centre, body axes |
| linear_damping, angular_damping | body | 1 | 1/s | decay rates of the velocities |
| friction | shape | 3 | -, m, m | sliding, torsional, rolling |
| solref | shape | 2 | s, - | contact spring-damper: time constant, damping ratio (below 1 bounces) |
| solimp | shape | 5 | -, -, m, -, - | impedance: dmin, dmax, width, midpoint, power |
| margin, gap | shape | 1 | m | contact detection distance; its inactive part |
| solmix | shape | 1 | - | this shape's weight when two shapes of equal priority average their solref and solimp |
| priority | shape | 1 | - | a whole number: in a contact, the shape with the higher priority gives friction, solref and solimp |

A contact combines its two shapes' rows by MuJoCo's own rule. If one shape has the higher `priority`, its friction, solref and solimp are the contact's. At equal priority, friction is the element-wise maximum of the two, and solref and solimp are the average weighted by `solmix` (the element-wise minimum where either solref is negative, the direct format). margin and gap are the sum of the two. Every shape starts at priority 0 and solmix 1, so a contact's friction is the larger of its two shapes': lowering the smaller one changes nothing. `Materials.default(shapes, dataset)` is every parameter at
the simulator's default. `m.friction` etc. are arrays (rows[, width]), or (P, rows[, width]) with a candidate axis;
assign to them to change them. `m.rows(name)`, `m.get(name, label)`, `m.with_value(name, label, value)`,
`m.batch(P)` (P copies, to set per candidate), `m[p]` (candidate p), `m.copy()`. Which parameters a method may change:
`physcoder.config.simulator_for(dataset)` gives every setting and parameter with its `"default"` and `"free"`; simulator
settings (gravity, solver, contact rule) are fixed, except which way gravity pulls (the scene's `down`) and the time
`step`, which a reconstruction chooses: E simulates it at its own step. Smaller steps are more accurate and stable,
larger ones cheaper; `solref`'s time constant must stay at least twice the step.

**`Reconstruction(shapes, scales, states, materials, camera, dataset, down=(0, 0, -1), step=None)`**: (S, C).
`scales` {label: float}; `states` {label: (q (7,), qd (6,))} at t = 0; `down` the unit vector gravity pulls along;
`step` the simulation time step (s) it is simulated at, None for the simulator's default. `rec.model(times)` is the
model E runs.

### `SceneModel`: drawing and simulating

```python
SceneModel(shapes, scales, camera, poses=...)                                   # kinematic: the poses are the parameters
SceneModel(shapes, scales, camera, states=..., materials=..., times=..., dataset=..., down=None, step=None)  # simulated
```

It holds exactly the shapes it is given: pass one body to draw it alone, or every object to draw them together.
Static shapes hide what is behind them but have no mask of their own. `scales` {label: float}; `poses` {label:
(T, 7)}; `states` {start time: (q (B, 7), qd (B, 6))}: one start at t = 0 is single shooting, several are multiple
shooting (each segment simulated from its own start); `times` (T,) the observation times to report; `down` (3,)
which way gravity pulls (None: -z).

`model.params` holds the parameters: `"position"` (T, B, 3) and `"quaternion"` (T, B, 4) (kinematic), or
`"states"` and `"materials"` (simulated); and always `"scale"` (B,), `"K"` (T, 3, 3), `"E"` (T, 4, 4).
`model.labels` are the B bodies, `model.camera` the camera.

`model(soft=True, depth=True, **override)` evaluates it with any parameters replaced, changing nothing stored:
- `"q"` (..., T, B, 7), `"qd"` (..., T, B, 6) or None (kinematic), `"valid"` (...): False for a simulated candidate
  that blew up, went beyond 100 m, or has materials MuJoCo can't simulate (a mass or inertia no body can have, gap
  above margin, ...; when no candidate can be simulated, the call raises), `"ends"`: for multiple shooting,
  {start time: (q, qd)} where the segment before each start ended;
- `"masks"` (..., T, B, h, w): how much of each pixel each body covers where it is visible (hidden behind another
  object it covers nothing); `"depth"` (..., T, h, w) the camera-frame depth of the nearest surface drawn, 0 where
  nothing is; `"origin"` (..., T, B) each body's origin's depth.
`soft=False` gives hard 0/1 coverage, cheaper for a search without gradients. `model.trajectory(**override)` gives
the states only, without drawing. `model.image(t, path, colours=None, **override)` saves observation t shaded, as a
PNG: each object flat-shaded in its colour from `colours` ({label: RGB}; default a palette for bodies, stone for
static objects); `physcoder.view` passes every object's median observed colour.

Replacing parameters, the patterns the steps use:
- **Many candidates at once:** `model(position=pos (P, T, B, 3), quaternion=quat (P, T, B, 4), scale=s (P, B))`;
  simulated: `model(states={0.0: (q (P, B, 7), qd (P, B, 6))}, materials=m)` with `m` batched to P.
- **Each candidate at its own observation:** replace `"K"` and `"E"` with those observations' rows, (P, 1, 3, 3) and
  (P, 1, 4, 4), poses (P, 1, B, ...), and index the observations the same way: `{k: v[frames][:, None] for k, v in
  obs.items()}`.
- **Gradients:** torch tensors with `requires_grad` for position, quaternion, scale, K or E (the simulator has none).

Limits: a dynamic object collides as one exact primitive or as hulls (at most 64); a static one as hulls (one
material row for them all), or as the plane z = 0 (at most one). A simulated model takes one set of scales per call (no candidate axis on `"scale"`).

### Overlap depth (`physcoder.engine.geometry`)

- `overlaps(dynamic, scale, q, static=())` (..., T, pairs): how deep each pair of shapes overlaps (in the world's length
  unit), 0 where they don't: every two dynamic shapes (0-1, 0-2, ..., 1-2, ...), then each dynamic shape with each
  static one, in the order given. A pair's overlap is the deepest vertex of either one's triangle mesh inside the
  other's collision pieces (a plane: everything below it); shapes with finer pieces follow their meshes more closely.
  `scale` (B,) or (..., B), `q` (..., T, B, 7) world poses. Differentiable with respect to `q` and `scale`.

## The feedback table and E (`physcoder.evaluate`)

`feedback_table(model, obs, **override)`: a pandas DataFrame, one row per (observation, body), for the model drawn
with any parameters replaced (no candidate axis) against `obs = Z.observe(model.labels, model.camera)`. Pixel
counts and positions are in Z's full image whatever the camera's window and factor. Columns:
- `observation`, `body`;
- `obs_px`, `drawn_px`: mask pixels, and drawn pixels (coverage at least 0.5);
- `iou`: soft IoU of the coverage and the mask; NaN where neither has a pixel;
- `obs_cx`, `obs_cy`, `obs_x0`, `obs_y0`, `obs_x1`, `obs_y1`, and `drawn_...`: centroid, first and last column (x)
  and row (y); NaN where empty;
- `depth_diff`, `depth_abs_err`: over pixels both drawn and observed with known depth, drawn minus observed depth (m;
  positive: drawn behind) and its absolute value;
- `lowest_point`: height of the body's lowest collision point above z = 0, the ground (m; negative: below);
- `overlap`, `overlap_with`, `overlap_share`: how deep (m) the body sinks into another object (body or static
  surface) at that observation, which object, and that depth as a share of the thinner object's smallest dimension
  (the floor's is not used); of the body's pairs, the largest share; 0, "", 0 where it overlaps nothing. Contacts are
  soft, so touching objects overlap a little, and briefly more during impacts. A share above 0.1
  (`physcoder.evaluate.OVERLAP_WARN`) held over many observations means objects are sinking into each other. It is
  reported, not scored;
- `overlap_held_s`: how long (s) that overlap lasts: the run of consecutive observations where the body stays above
  0.1 with the same object, from its first to one observation spacing after its last; 0 below 0.1; NaN in a table of
  a posed model (a step's), which has no times. An impact's overlap clears within a few contact time constants
  (`solref[0]`, 0.05 s by default); one held much longer means the objects have sunk into each other.

`evaluate(Z, reconstruction, out_dir)` is E: the model simulated from the initial states at Z's observation times,
drawn through the camera's first view at every observation (the cameras don't move), every body and static surface
together. Its table holds every scored body: the dynamic ones (`Z.scored`) and the static ones (`Z.scenery`), each static body
drawn where the reconstruction holds it; the score is the mean of the two groups' means, half each. Every one of Z's bodies must be in the reconstruction, as a dynamic
object or held still; a dynamic body must be dynamic. It writes `out_dir/feedback_table.tsv` and returns {"score": the
mean of the two groups' mean IoUs (over the cells where IoU is defined), "n_scored", "n_cells", "valid", "seconds", "table"}. There is no other
rule: a body drawn where none is seen scores 0 there. `submit` runs E on what it is given and writes its table to the
run's folder.
