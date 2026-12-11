# PhysCoder

This is an experiment in having an LLM improve a reconstruction algorithm by itself, in one session with a time limit.

## The task

A short video shows rigid objects moving. A fixed front end has already extracted **Z** from it. Every part of Z comes from a model, not a measurement, so any of it can be wrong:
- **the camera and the depth** (and so the point map) come from VGGT-Omega, a neural network that looks at all the frames together and predicts each frame's depth map and camera. Its depth is ambiguous but carries useful geometry: read **Depth** below before you trust it;
- **the masks** come from SAM 3, a segmentation network that found each object in one frame from a short description of it and tracked the object through the clip;
- **the meshes** come from SAM 3D, a network that builds an object's 3D shape from one image of it. Z gives each mesh unit-sized, so its size, and how it sits, are for you to find.

Keyframes come with it, and `API.md` says how to read it.

**Depth.** VGGT-Omega predicts depth from how the frames look, so it is ambiguous: a body can come out the right shape and in the right place in the image, but too near or too far, and so too big or too small, by a different amount for each body. It still carries useful geometry, and how far to trust it depends on where you look. It is most reliable on large flat surfaces (the ground, walls, the faces of large blocks) and on objects that are large enough to cover many pixels and aren't moving fast. It is least reliable on small or distant objects, on fast-moving ones, and along the edges of a mask, where the depth is often smeared between the object and what lies behind it. A depth error doesn't stay in the geometry: bodies placed from a wrong depth can float above or sink into what they rest on, pass into one another, or follow paths no physical motion makes. No simulation can match a 4D reconstruction like that, however well the dynamics are fitted, so when the dynamics can't follow the observed motion, check the geometry they were given first.

**Scale.** VGGT-Omega doesn't know how big the scene is, so Z's world is the real one shrunk or grown by some factor you don't know, and the factor differs between videos. The simulator's gravity is fixed (9.81 m/s²) and runs on the video's own clock. In a world at the wrong scale things fall at the wrong rate: in a world k times too small, a dropped body lands √k times too soon. The baseline rescales the whole world by one factor (the camera's positions, the point map, the surfaces, and every body's scale and position) where a body falls free: `gravity.direction` measures the scale from the falls, and reconstruct.py rescales the world by it (`algorithm/rescale.py`); where no fall counts, the scene's median depth is left at 1 m.

The algorithm (`reconstruct.py` and `algorithm/`) turns Z into a **scene** and a **camera**, the reconstruction (S, C):
- the scene: every object's shape and how it collides, each moving body's scale, its initial position, orientation and velocities, the material parameters (mass, friction, how soft and bouncy contacts are, ...), and which way gravity pulls;
- the camera: per-frame extrinsics and intrinsics.

A fixed simulator **F** then runs the scene once from t = 0 (MuJoCo rigid bodies on the CPU). A fixed renderer draws each body's silhouette at every observation, and the drawing is compared with the observed masks:

    score = mean IoU over (observation, body) cells where the body is observed or drawn

Higher is better. A cell where the body is neither observed nor drawn doesn't count. Drawing a body where none is seen scores 0 there. E scores every body Z gives, the moving ones (`Z.scored`) and the scenery Z gives as a mesh (role "static", `Z.scenery`): the score is the mean of two means, the moving bodies' cells and the static bodies' cells, each counting half. Hold scenery still where it stands, with its materials still fitted; it is scored where you hold it. Using its given mesh is far easier than building its shape, so use it. The score depends only on the masks and the simulated scene. The algorithm's intermediate poses don't enter it.

## Setup

This checkout was made for you: the baseline algorithm, as one commit, already run once and submitted.

1. Read the in-scope files. The repository has two parts:
   - **Editable, the method:** `reconstruct.py` is the recipe: it calls the steps in order, one call per body where bodies are fitted on their own, and calls `submit()`. `algorithm/` holds the steps (functions marked `@step`), one module per part of the method, in order: `surfaces`, `scale`, `pose`, `contact`, `vis_ref_glob`, `extrapolate`, `collision`, `gravity`, `dynamics` (`algorithm/__init__.py` has a map), and the loss terms their objectives are built from (`losses`). Each module's docstring states its method, its steps, what they take and return, their settings and their diagnostics. `vis_ref_glob` is good for precise refinement once each variable it refines has been initialised by the steps before it, but it easily gets stuck in poor local optima: good initial poses and scales are crucial. This is the baseline algorithm, and **what you edit**.
   - **Fixed, the interface:** `API.md` documents everything the method can use: the scene and its model (drawing and simulating), Z (the video's observations), the overlap depth of shapes, the feedback table, E, and a run's record and reuse. **Use API.md; don't read the code in `physcoder/`.** Treat what is underneath like an imported library.
2. Run `conda run --no-capture-output -n physcoder python -m physcoder.session status`. It shows:
   - the video, and its cache folder (Z in `Z/`, the frames in `frames/`);
   - the time budget a submission must be within, and the run command's kill time;
   - the session's time limit and the time used;
   - the submissions so far, the baseline's among them, and the best that counts.
3. Read the baseline's run (its folder is in the status): its feedback table and its steps' diagnostics.

## What you can and cannot do

**You can** change `reconstruct.py` and anything in `algorithm/` (new files included), within the rule below. You can:
- change a step's settings: its arguments (in `reconstruct.py`) for one call, its module's capitalised constants for every call; including where an optimiser starts and what it searches over;
- treat one body differently: give its calls other arguments (`OVERRIDES` in `reconstruct.py`: another seed, other settings), or call another step for it (a function you write); the other bodies' calls are unchanged, so they are reused;
- reorder, repeat or drop steps;
- compare alternatives and keep the better one, using their diagnostics;
- change how a step works (what it measures, how it searches, what it searches over), or write new steps and optimisers, using the interface (`API.md`), numpy, scipy, torch, cmaes and anything else already installed;
- hard-code numbers as inputs (starting values, settings, bounds).

**The simulator's parameters.** `physcoder.config.simulator_for(dataset)` gives every parameter of F with its default and a status; `API.md` ("Materials") gives each per-object parameter's unit and meaning. Simulator-level settings (the solver, ...) are fixed; E always uses the configured values for them. Two are yours to choose: which way gravity pulls (the scene's `down`), and the simulation time step (`Reconstruction(..., step=)`; E simulates at the step you submit). Per-object parameters (`Materials`: mass, `friction` (sliding, torsional, rolling), `solref` (the contact's time constant and damping ratio), ...) have the status `free` or `fixed`. Change only `free` ones; leave `fixed` ones at their defaults. `submit` records any departure.

**Objects and collision shapes.** Every object of the scene is a `Shape`: a triangle mesh that is drawn, and pieces that collide (exact primitives, convex hulls, or the ground's plane). Dynamic bodies use Z's unit meshes, scaled; static objects (the ground, and scenery held still) are in the world frame at their real size and never move. A mesh body collides by default as CoACD's pieces of its mesh at the simulator's threshold, which can be coarse (they may fill a seat's hollow); `Z.shapes(threshold=...)` and `convex_pieces` give finer ones, and a body may collide as pieces of your own. What the reconstruction holds is what E simulates.

**Final values come from fitting to the observations.** What is scored is the reconstruction (S, C), a `physcoder.scene.Reconstruction` passed to `submit()`:
- every object's shape (from `collision` in the baseline);
- every body's scale and the camera (from `vis_ref_glob`);
- the direction of gravity (from `gravity`);
- every body's initial state and the materials (from `dynamics`).

Each must be the output of an optimiser or estimator in `algorithm/` that fits it to the observations in Z, computed when the run runs. Assemble them into the `Reconstruction` and pass it to `submit()` unchanged, as `reconstruct.py` does. Don't set, edit or construct final values by hand, and don't load results made outside the run (a file in `scratch/`, an earlier run's output). To use something you tried in an analysis script, put the method into the step it belongs to.

Your job is to make the optimisers find the answer. Initialise them with your own approximations, such as positions, velocities, materials and scales, and improve how they work, so that they find the precise answer that is consistent with the observed data. This gives a better result than guessing final values yourself.

**You cannot:**
- modify any other file (`physcoder/`, `program.md`, `API.md`, `pyproject.toml`);
- install packages;
- read data other than Z from inside the algorithm. `load_Z()` is its only data access.

You yourself may look at anything under the video's cache folder (`physcoder.session status` prints it). The frames are in `frames/` (`obs_<t>_frame_<f>.png`, plus `video.mp4`); `Z.frame(t, path)` saves any observation as a PNG. Don't read other repositories, other videos or other experiments' runs. Write your own analysis scripts and images in `scratch/` (not committed).

## Running

One run at a time: a run uses the GPU and every CPU core, and two at once slow each other down.

    timeout <kill> conda run --no-capture-output -n physcoder python reconstruct.py > run.log 2>&1

with `<kill>` from `physcoder.session status`.

Redirect everything to `run.log`. Don't use `tee`, and don't let the output flood your context. A run that reaches `submit()` ends with a summary:

    ---
    score:          0.613207
    scored_cells:   132 / 160
    config_departures: 0
    reused_calls:   3
    eval_seconds:   11.2
    total_seconds:  301.4
    run_dir:        runs/007
    submission:     5 (counts)
    best_so_far:    0.640112 (submission 3, run runs/005)

Read it with `grep "^score:\|^total_seconds:\|^run_dir:\|^submission:\|^best_so_far:" run.log`. If the grep is empty, the run crashed: `tail -n 50 run.log` shows the stack trace.

**Every run that reaches `submit()` is a submission.** E scores it at once, and it is logged in `runs/submissions.tsv`. The session's result is its best submission, as it was scored, whatever the code holds afterwards. To run part of the method without submitting, stop `reconstruct.py` before `submit()` (or before a later step): the steps that ran are recorded and kept for reuse all the same.

**Budget:** a submission counts only if its `total_seconds` is within the budget (`physcoder.session status`). One over it is logged as `over_budget` and doesn't count, whatever its score.

**Reuse:** a call of a step (`@step`, `API.md`) returns its stored result when the step's code and its arguments are unchanged, so a change to a late step, or to one body, doesn't pay for the rest again. Anything expensive belongs in a step; cheap glue (an initial guess, picking an observation) can be plain code in `reconstruct.py`. A reused call still counts the seconds it took when it ran: `total_seconds` is what the run would take from scratch, so the budget is the same with or without reuse. `reused_calls` says how many calls were reused.

## What a run leaves behind

Every run has its own folder, `runs/<NNN>/`, numbered in order: the `run_dir` printed at the end, or, for a run stopped before `submit()`, the newest folder under `runs/`. It holds:

- `code/`: `reconstruct.py` and `algorithm/` as the run started, so every run, and every submission, keeps the code it ran.
- `feedback_table.tsv`: E's feedback, a tab-separated table with one row per *cell*, one scored body in one observation, and one column per metric. A cell is empty where its metric isn't defined. The score is the mean of the `iou` column over its non-empty cells. Its columns are the feedback table's (`API.md`): `observation`, `body`, `obs_px`, `drawn_px`, `iou`, each mask's centroid and bounding box (`obs_cx`, ..., `drawn_y1`), `depth_diff`, `depth_abs_err`, `lowest_point` and the overlap columns. When IoU is 0, the gap between the two centroids shows how far off the body is, and in which direction. The steps' own diagnostics use the same table, so they read the same way.

  There are no ready-made summaries: compute the statistics you need. **Always select columns by name, never by position** (`df["depth_diff"]`, not `cut -f20`): with this many columns a position is easy to get wrong, and names keep the code readable. With `df = pd.read_csv(path, sep="\t")`, `df[df.body == "cyan_metal_cube"][["observation", "iou", "lowest_point"]]` gives one body's rows, and `df.groupby("body").iou.agg(["count", "mean", "min"])` the scored cells and IoU per body (`count` and `mean` skip empty cells).
- Images, made when you ask: `conda run --no-capture-output -n physcoder python -m physcoder.view <run_dir> <obs>` writes two images of observation `<obs>` into `<run_dir>/view/`: the input frame, and the scene the run scored, drawn shaded through the camera E uses (every body and surface in its median observed colour). Open both with the Read tool to compare them.
- `summary.json`: the score, each column's mean per body, and the submission's number.
- `scene.json`: the scene that was scored, readable; `reconstruction.pkl` is the same, whole (`physcoder.submit.load_scene(run_dir)`).
- `calls.jsonl`: every call of a step, named `module.function` (e.g. `pose.track`), with where it was called from, its arguments, whether it was reused, its seconds and its diagnostics (long lists shortened to their length, ends, minimum and maximum). The full diagnostics and each call's output are in `calls/`: `physcoder.record.load_call(run_dir, "dynamics.fit")` returns a call's complete diagnostics (e.g. the whole loss trace), and `physcoder.record.load_output(run_dir, "pose.track", body="<label>")` what it returned (e.g. that body's poses), to inspect however you like.

`runs/submissions.tsv` has one row per submission: `n`, `time`, `e`, `total_s`, `counts` (`yes` or `over_budget`), `by` (`baseline` for the run made before you started, `agent` for yours) and `run`.

## Facts about the fixed system

- **F is deterministic.** A rollout is bitwise identical run to run, and a candidate's result doesn't depend on the other candidates.
- **Runs are still noisy.** `vis_ref_glob` isn't bit-reproducible on the GPU (the rasteriser's gradients use atomics), and later steps amplify the differences. A reused call returns the draw it stored: to draw a noisy step again, change its seed.

## The session

You have one session, with a time limit. The clock is shown after every tool call: the time used and left, and the best submission so far. When the time is up, the session is stopped, and its result is its best submission.

1. **Ask** what is most wrong with your best scene, and measure that one thing. The feedback table, the steps' diagnostics and the API are there to answer it: pick the few numbers that do (one body over time, a step's output against the masks, a fit's loss trace). You don't need to read everything each time.
2. **Change** `reconstruct.py` and/or `algorithm/` to try one idea. Where the idea has variants (seeds, bounds, settings, a choice between methods), you can try them in one run and keep the one that fits the observations best, by each candidate's feedback table against Z: the choice is then part of the method. Committing is up to you (`git` works as usual); every run keeps its code in `code/` either way.
3. **Run it** (above). Run part of it first where that's quicker, and check the step you changed by its diagnostics before running the later ones.
4. **Submit** each change you believe in before you start the next idea: the best submission counts, so a submitted scene is never lost, and work that never reaches a submission counts for nothing. If it crashed, read the trace; fix a simple mistake and run again.
5. **Compare** the score with your best one's, and go back to 1. If it moved, check the body or step you changed; keep the change or undo it (`code/` of any earlier run has its files).

Keep going until the time is up. Nothing needs tidying at the end: your best scene counts as it was scored, whatever the code holds then. Stopping early only gives up time you could have used.

Simplicity counts. All else being equal, simpler is better. An improvement that adds a lot of fragile code is worth less than the same improvement from a small change. Removing code and getting an equal score is a win.

**A refused command never ends the session.** The sandbox's rules refuse some commands. Rewrite a refused command more simply (the Read and Edit tools for files) and carry on.

**Check a search's convergence before changing its length.** `physcoder.record.load_call(run_dir, "dynamics.fit")["trace"]` is the whole loss trace. If the loss had flattened, more generations won't help; if it was still falling, fewer will cost you.

**Check every step of the baseline run before your first change.** Go through its steps in order (`calls.jsonl`; `physcoder.record.load_call` gives a call's full diagnostics). For each, read its headline first: the fit's IoU or loss (`scale.search`, `contact.rescale`, `pose.track`; `vis_ref_glob.refine`'s IoU before and after; `extrapolate.fill`'s filled IoU; `dynamics.fit`'s loss at the start and the end), then E's score. Where a step leaves images, open them with the Read tool: every body's `look` from `scale.search` or `contact.rescale` (the agreement map and the mesh inserted), static bodies included, and every flagged pose's `looks` from `pose.track`. For E, draw the scene with `physcoder.view` at the last observation and at the one with the lowest mean IoU in its feedback table. Read a step's detailed diagnostics only where its headline or its images show a poor fit: an IoU well below the other bodies', a loss that barely fell, a value at its bound, or a mesh that spills over its mask, falls short of it, is turned the wrong way, or sits too near or too far. A fit can sit in a bad optimum with a fair IoU, and every later step inherits it, so trust the images over the number. When a fit is poor, ask whether the depth misled it (**Depth**, above): the agreement map shows where the drawn depth disagrees with the observed depth. The steps let you trust the depth less (a lower depth weight, a contact for a body's scale); check the alternative by its images. Write down the first step that goes wrong: that is where to start. After that, check a step this way again whenever a run changes it.

**Static objects are scored, and the moving bodies depend on them.** E scores every static body like a moving one (together they make half the score), so a static object in the wrong place (too near or too far, turned, too big or too small, floating or sunk) costs its own cells in every observation. And the moving bodies land on, bounce off, slide along and rest on the static objects, so a misplaced static object makes their motion impossible to simulate, however well the dynamics are fitted. Get the static geometry right first: check every static body's fit images as carefully as a moving body's, and refit a wrong one like any body, through its entries in `OVERRIDES` in `reconstruct.py`: another observation to fit at (`scale.start`'s `frame`), more `restarts` or other `bounds` for `scale.search`.

**Contacts set a moving body's scale.** A moving body's scale from the depth can be off. Watch the frames for when each moving body is plainly seen touching something (the ground, a static body), and list that in `CONTACTS` in `reconstruct.py` (its docstring says how): the body's registered scale is then corrected from the contact after tracking. Check the result with its images, as above.

**Don't pause to ask the human whether to continue.** They may be away, and they expect you to keep working until the time is up. If you run out of ideas, think harder:
- re-read the docstrings and the code in `algorithm/`;
- look at the frames, and at your runs' scenes with `physcoder.view`;
- combine earlier near-misses;
- try something more radical.
