"""Medial thigh lines from the pubic and ischial rami to the moving femur."""

import bpy
import numpy as np

import skin_hamstrings
import skin_knee
from attachments import _ramp
from skin_fit import posed_frame
from skin_keys import drive, drive_length, key
from skin_legs import _blend
from skin_spans import install
from skin_torso import _to


# Keep the roll reference on the femur so the belly lies next to the shaft
# even as the pelvic attachment swings past the hip centre in deep flexion.
_LINES = (
    ("Pectineus", "Femur.", (108, 22, 743), "Pelvis", (28, -38, 860)),
    ("Pectineal rim", "Femur.", (108, 22, 743), "Pelvis", (80, -25, 895)),
    ("Adductor longus", "Femur.", (97, 17, 579), "Pelvis", (22, -38, 857)),
    ("Adductor magnus", "Femur.", (91, 27, 580), "Pelvis", (12, -23, 850)),
    ("Ischial adductor", "Femur.", (74, 35, 488), "Pelvis", (44, 33, 814)),
    ("Gracilis", "Femur.", (45, 46, 550), "Pelvis", (16, -5, 834)),
    ("Sartorius", "Femur.", (43, -9, 650), "Pelvis", (124, -40, 953)),
)


def helpers(rig):
    # A rigid pelvic frame and the long adductor span can face more than
    # 180 degrees apart in combined flexion and adduction. Let the frame
    # pivot a little between the two origins to keep the thin edge from reversing.
    frames = []
    for side, sign in ((".l", 1.), (".r", -1.)):
        femur = rig.data.bones["Femur" + side]
        origin = np.array((sign * 28., 7., 827.))
        axis = 100. * np.array(femur.tail_local - femur.head_local)
        frames.append(("Adductor origin" + side, "Pelvis", origin, origin + axis, True))
    install(rig, _LINES, frames=frames)
    bpy.ops.object.mode_set(mode="EDIT")
    for side in (".l", ".r"):
        edit = rig.data.edit_bones
        edit["Adductor origin" + side].roll = edit["Femur" + side].roll
    bpy.ops.object.mode_set(mode="OBJECT")
    for side in (".l", ".r"):
        motion = rig.pose.bones["Adductor origin" + side].constraints.new("COPY_ROTATION")
        motion.name = "Adductor fibre rotation"
        motion.target = rig
        motion.subtarget = "Femur" + side
        motion.owner_space = motion.target_space = "POSE"
        motion.influence = .09


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    name = obj["anatomy"]
    x, y, z = p.T
    x = abs(x)
    skin = {"Span " + name + side: 1.}
    if name == "Adductor magnus":
        # Measure the distance down from the oblique ischiopubic rim.
        # A long tail in the falloff avoids a second bend at the handoff
        # from the pelvic frame to the two stretch bones.
        cross = y + .34 * (x - 28.) + .13 * (z - 832.)
        skin = _to(skin, "Span Ischial adductor" + side, _blend(-115., 138., cross))
        h = np.maximum(0., 840. - z - .55 * y + .12 * (x - 28.))
        rim = (1. + (h / 43.)**2) ** -.89
        skin = _to(skin, "Adductor origin" + side, rim)
        shaft = _blend(795., 523., z)
        shaft += (1. - shaft) * .36 * _blend(50., 132., x)
    elif name == "Adductor longus":
        shaft = _blend(810., 574., z)
    elif name == "Pectineus":
        # The sculpt also has a short superior slip beside the femoral head.
        skin = _to(skin, "Span Pectineal rim" + side, _blend(-16., 87., x - 28. + .43 * (z - 860.)))
        shaft = .31 * _blend(850., 740., z)
    elif name == "Sartorius":
        shaft = _blend(766., 576., z)
        skin = _to(skin, "Span Rectus origin" + side, .17 * _blend(840., 948., z))
    elif name == "Gracilis":
        shaft = _blend(799., 570., z)
    skin = _to(skin, "Femur" + side, shaft)
    if name in ("Gracilis", "Sartorius"):
        skin = skin_hamstrings.distal(obj, p, rig, skin)
    return skin


def _magnus(obj, p, rig, side, sign):
    """Hold the two origins separately while tensioning the medial sheet."""
    x, y, z = p.T
    joint = "ThighControl" + side
    h = 842. - z - .59 * y + .09 * (abs(x) - 22.)
    fade = _ramp(123., 7., h + .39 * (abs(x) - 44.))
    cross = _blend(-23., 35., y)
    # Measure both attachments before installing either correction.
    # The central edge follows the curved underside of the pelvic ramus.
    origins = []
    for xyz in ((12., -26., 852.), (46., 34., 814.)):
        center = np.array(xyz) * (sign, 1., 1.)
        origins.append(np.linalg.norm(p - center, axis=1) < 12.)
    offsets = []
    for angle in (75., 150.):
        raised, inverse = posed_frame(obj, p, rig, {joint: (angle, 0., 0.)})
        pubis, ischium = [(p - raised)[near].mean(0) for near in origins]
        shift = pubis + cross[:, None] * (ischium - pubis)
        arch = 4. * cross * (1. - cross)
        delta = fade[:, None] * (shift + arch[:, None] * (0., 1., 4.))

        if angle == 75.:
            # Draw the posterior border toward the line from the ischium
            # to the distal belly. In deeper flexion it needs space to turn
            # below the pubis, so the second sample retains that curvature.
            q = raised[:, 1:] + delta[:, 1:] - (34., 814.)
            line = q[(abs(z - 570.) < 15.) & (y > 40.)].mean(0)
            normal = np.array((-line[1], line[0])) / np.linalg.norm(line)
            excess = np.maximum(0., q @ normal - 5.)
            ease = _ramp(8., 53., h) * _ramp(245., 93., h)
            delta[:, 1:] -= (.53 * ease * excess)[:, None] * normal
        offsets.append(np.einsum("nij,nj->ni", inverse, delta))

    # Quadratic interpolation through rest, half and full hip flexion.
    f = "max(0.,angle*.38197186)"
    for tag, offset, expr in (("Adductor glide", offsets[0], f"4*{f}*(1-{f})"),
                              ("Ischial glide", offsets[1], f"{f}*(2*{f}-1)")):
        shape = key(obj, tag, p + offset)
        shape.slider_min = -.2
        drive(shape, rig, joint, "X", expr, "ZYX")

    mask = _ramp(816., 725., z) * _ramp(502., 626., z)
    radial = np.column_stack((np.zeros(len(p)), y - 24., np.zeros(len(p))))
    shape = key(obj, "Adductor stretch", p - (.24 * mask)[:, None] * radial)
    drive_length(shape, rig, "Span Ischial adductor" + side, "max(0.,min(1.,(length_ratio-1.)*3.))")


def correctives(obj, p, rig, weights):
    if obj["anatomy"] in ("Gracilis", "Sartorius"):
        skin_knee.medial(obj, p, rig)

    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    x, y, z = p.T
    if obj["anatomy"] == "Adductor magnus":
        _magnus(obj, p, rig, side, sign)
    if obj["anatomy"] == "Pectineus":
        mask = _ramp(868., 805., z) * _ramp(723., 778., z)
        dx = x - sign * (77. - .57 * (z - 800.))
        dy = y + .46 * (z - 800.)
        radial = np.column_stack((dx, dy, np.zeros(len(p))))
        shape = key(obj, "Pectineal contraction", p + (.23 * mask)[:, None] * radial)
        drive_length(shape, rig, "Span Pectineus" + side, "min(1.,(1.-length_ratio)*2.4)")
    if obj["anatomy"] != "Sartorius":
        return
    # Follow the curved centre of the sartorius when widening its cross section.
    h = (z - 650.) * .01
    cx = sign * (41. + 12. * h + 5. * h**2)
    cy = -9. - 29. * h + 6.6 * h**2
    radial = np.column_stack((x - cx, y - cy, np.zeros(len(p))))
    mask = _ramp(959., 849., z) * _ramp(484., 583., z)
    shape = key(obj, "Sartorius contraction", p + (.25 * mask)[:, None] * radial)
    drive_length(shape, rig, "Span Sartorius" + side, "min(1.,(1.-length_ratio)*3.2)")
