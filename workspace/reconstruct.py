"""The reconstruction algorithm A^k: the steps of algorithm/, called in order, and the result handed to submit().

It reads Z through load_Z(), calls the steps in plain code, and calls submit(), which scores the result under the
fixed simulator and renderer and prints `score: ...`. This is the baseline A^0 (`algorithm/__init__.py` has a map;
each module's docstring states its method, its steps and their settings).

Bodies that are fitted on their own get one call each, so OVERRIDES can give one body's calls other arguments; a step
that takes every body (refine, fill, ...) takes them together.

The order sets the scale: the static geometry first, from the scene's depth (surfaces, then Z's static bodies, whose
shape and place the depth gives well); then the moving bodies. Every body is registered from its mask and the depth
(scale.py) and tracked (pose.py). A moving body you list in CONTACTS then has its scale corrected from the contact you
saw (contact.py): with a static surface or body if it touches one; failing that, with a moving body whose own scale was
set by a contact. Its whole track moves along the camera's rays with it, and its observed depth is scaled to match.

The last line assembles the reconstruction (S, C), the only thing scored: collision's shapes, vis_ref_glob's scales and
camera, gravity's direction, and dynamics' initial states and materials.

The scale (algorithm/rescale.py): Z's unit of length is unknown, so the steps up to gravity measure lengths in scene
depths (Z rescaled to median depth 1), gravity measures the scale from free falls, and the world is rescaled to metres
before dynamics.
"""
from algorithm import collision, contact, dynamics, extrapolate, gravity, pose, rescale, scale, surfaces, vis_ref_glob
from physcoder import load_Z, submit
from physcoder.scene import Reconstruction

OVERRIDES = {"scale.start": {}, "scale.search": {}, "pose.track": {}, "collision.shape": {}}
"""Settings for one body in a per-body step: {step: {body: {argument: value}}}, e.g.
{"scale.search": {"mug": {"seed": 1, "restarts": 8}}}. Each step's docstring lists its arguments."""

CONTACTS = {}
"""What a moving body is seen touching, and when: {body: {"frames": [observations], "surface": label}}. Decide it by
looking at the frames (`frames/`, `Z.frame`), not from Z's points: a body's segmented points can be off (the depth wrong
there, a mask's edge on another surface), and a contact read from them inherits the error the contact is meant to correct.

The surface is a static one if the body touches one: the ground (Z's support label), another of surfaces' patches, or a
static body. Only a body that touches no static surface takes a moving body, and only one whose own scale CONTACTS set
(a contact with a moving body scaled from the depth is ignored). Pick observations where the touch is plain and the body
is seen whole. A body listed here has its registered scale corrected by the contact (contact.rescale)."""


def settings(step, body):
    return OVERRIDES[step].get(body, {})


def by_its_contact(b):
    """The body's scale and track corrected by its contact, if CONTACTS lists one and it holds; else None."""
    c = CONTACTS.get(b)
    if c is not None and c["surface"] in Z.bodies and c["surface"] not in Z.scenery and c["surface"] not in by_contact:
        print(f"contact: {b}'s contact with {c['surface']} is ignored: {c['surface']}'s scale wasn't set by a contact")
        c = None
    if c is None:
        return None
    fitted = contact.geometry(statics, Z, scales, {k: tracked[k] for k in tracked if k in Z.scenery or k in by_contact})
    return contact.rescale(Z, b, scales[b], tracked[b], camera, c, fitted)


Z = rescale.normalise(load_Z())                         # lengths in scene depths: Z's own unit is unknown

statics, camera = surfaces.fit(Z)                       # static surfaces (the ground first), in Z's frame; Z's camera
scales, anchors, tracked, by_contact = {}, {}, {}, set()
for b in contact.order(Z, CONTACTS):                   # static bodies first, then each body after what it touches
    start = scale.start(Z, b, **settings("scale.start", b))
    scales[b], anchors[b] = scale.search(Z, b, start, camera, **settings("scale.search", b))    # its scale, and its pose at one observation
    tracked[b] = pose.track(Z, b, scales[b], anchors[b], camera, **settings("pose.track", b))  # wherever it is seen
    corrected = by_its_contact(b)
    if corrected is not None:
        scales[b], tracked[b], kappa = corrected
        by_contact.add(b)
        Z = contact.with_depth(Z, {b: kappa})          # its observed depth scaled to match
tracked = {b: tracked[b] for b in Z.bodies}             # in Z's order
refined, scales, camera = vis_ref_glob.refine(Z, tracked, scales, camera, statics)   # refined jointly
filled = extrapolate.fill(Z, refined, scales, camera, statics)                       # every observation posed
bodies = [collision.shape(Z, b, scales[b], filled[b], **settings("collision.shape", b))
          for b in Z.bodies]                            # what each body collides as; static bodies held still
shapes = collision.in_order(bodies, statics)
down, s = gravity.direction(Z, shapes, scales, filled, refined, camera)              # gravity's direction; the scale to metres, from falls (flight.py)
statics, shapes, camera, filled, refined, down = gravity.world(statics, shapes, camera, filled, refined,
                                                               down)                 # the world frame: z along the ground's normal
Z, statics, shapes, scales, camera, filled, refined = rescale.world(Z, s, statics, shapes, scales, camera, filled,
                                                                    refined)         # to metres
states, materials = dynamics.fit(Z, shapes, scales, camera, down, filled, refined)

submit(Reconstruction(shapes, scales, states, materials, camera, Z.dataset, down))   # fixed: E, the run's record
