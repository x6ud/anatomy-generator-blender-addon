"""The shoulder girdle, arm, and the axillary ends of the two trunk fans."""

import bpy
import numpy as np
from mathutils import Vector

from attachments import _islands, _ramp as ramp
from skin_keys import contract, drive, key



def local(p, bone):
    frame = np.asarray(bone.matrix_local)
    return (p - frame[:3, 3] * 1000.) @ frame[:3, :3]


def helpers(rig):
    """Tie each flexor to its own insertion. All points are in bone space."""
    bones = rig.data.bones
    spans = []
    slides = []
    for side, sign in ((".l", 1), (".r", -1)):
        def landmark(name, xyz):
            return bones[name + side].matrix_local @ (Vector(xyz) * .001)

        spans.extend([
            ("Biceps" + side, "Humerus" + side, "Radius" + side,
             landmark("Humerus", (-13 * sign, 76, 26)), landmark("Ulna", (-3 * sign, 49, 16))),
            ("Brachialis" + side, "Humerus" + side, "Ulna" + side,
             landmark("Humerus", (-16 * sign, 165, 0)), landmark("Ulna", (-3 * sign, 25, 2))),
            ("Long tendon" + side, "ScapulaBlade" + side, "Humerus" + side,
             landmark("Humerus", (21 * sign, -21, 0)), landmark("Humerus", (-21 * sign, 53, 26))),
            ("Short tendon" + side, "ScapulaBlade" + side, "Humerus" + side,
             landmark("Humerus", (25 * sign, -35, 19)), landmark("Humerus", (-7 * sign, 57, 26))),
            ("Axillary fold" + side, "ScapulaBlade" + side, "Humerus" + side,
             landmark("Humerus", (91 * sign, 91, -16)), landmark("Humerus", (-3 * sign, 48, 8))),
            ("Posterior deltoid" + side, "ScapulaBlade" + side, "Humerus" + side,
             landmark("Humerus", (84 * sign, 1, -32)), landmark("Humerus", (-22 * sign, 143, -14))),
            ("Triceps" + side, "ScapulaBlade" + side, "Humerus" + side,
             landmark("Humerus", (28 * sign, 17, -17)), landmark("Humerus", (11 * sign, 128, -30))),
        ])
        # A translating tendon root lets a wide sheet slide over the chest.
        # Only its narrow insertion needs to roll with the upper arm.
        for label, base, end in (("Pectoral", "Sternum", (-19, 83, 4)),
                                 ("Latissimus", "T5", (-2, 46, 8))):
            x, y, z = end
            b = landmark("Humerus", (x * sign, y, z))
            slides.append((label + side, base, "Humerus" + side,
                           b + Vector((0., 0., -.028)), b))

    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    layer = rig.data.collections["Deform"]

    def add(name, start, stop, root, deform):
        bone = edit.new(name)
        bone.head, bone.tail = start, stop
        bone.parent = edit[root]
        bone.use_deform = deform
        bone.inherit_scale = "NONE"
        layer.assign(bone)
        rig.data.collections["Control"].unassign(bone)

    for group in (spans, slides):
        for label, parent, end, a, b in group:
            start, stop = (b, a) if group is slides else (a, b)
            add("Span " + label, start, stop, parent, True)
            add("Insertion " + label, b, b + (b - a).normalized() * .015, end, False)
    bpy.ops.object.mode_set(mode="OBJECT")
    for label, _, _, _, _ in slides:
        pose = rig.pose.bones["Span " + label]
        follow = pose.constraints.new("COPY_LOCATION")
        follow.name = "Follow insertion"
        follow.target = rig
        follow.subtarget = "Insertion " + label
    for label, _, _, a, b in spans:
        pose = rig.pose.bones["Span " + label]
        stretch = pose.constraints.new("STRETCH_TO")
        stretch.name = "Follow insertion"
        stretch.target = rig
        stretch.subtarget = "Insertion " + label
        stretch.rest_length = (b - a).length
        stretch.keep_axis = "SWING_Y"
        stretch.volume = "NO_VOLUME"


def _arm(obj, side, u, v, w, z):
    name = obj["anatomy"]
    humerus = "Humerus" + side
    if name == "Triceps brachii":
        # Only the long head of the proximal fork reaches the scapula.
        root = ramp(-1, 21, u) * ramp(138, 38, v)
        # The broad distal sheet rolls over the olecranon.
        tip = ramp(237, 323, v) * ramp(0, -24, w)
        return {"Span Triceps" + side: root, humerus: 1. - root - tip, "Ulna" + side: tip}

    if name == "Brachialis":
        span = ramp(168, 291, v)
        end = ramp(311, 333, v)
        return {humerus: 1. - span, "Span Brachialis" + side: span - end, "Ulna" + side: end}

    # The long and short tendons have separate approach angles. Interpolating
    # between two rigid rotations folds the long head inside the groove.
    short, long = sorted(_islands(obj.data, z > 1320.), key=lambda ids: -u[ids].mean())
    origin = np.zeros(len(z))
    origin[short] = ramp(66, 2, v[short])
    origin[long] = ramp(66, 2, v[long])
    proximal = {"Span Short tendon" + side: np.zeros(len(z)),
                "Span Long tendon" + side: np.zeros(len(z))}
    for ids, part in zip((short, long), proximal.values(), strict=True):
        part[ids] = origin[ids]
    span = ramp(92, 295, v)
    # Keep roll local to the distal tendon. The guided span shortens with
    # the elbow but does not spin the belly around the radius.
    end = .12 * ramp(322, 354, v)
    return {**proximal, humerus: 1. - origin - span, "Span Biceps" + side: span - end,
            "Radius" + side: end}


def _shoulder(name, side, u, v, w):
    if name == "Deltoid":
        # Use the angular distance around the cap. A vertical threshold
        # alone reverses the outer sheet as the arm swings past horizontal.
        radial = np.maximum(21., np.hypot(np.minimum(0., u), w))
        phase = np.arctan2(v, radial)
        t = np.clip((phase + 1.17) / 2.54, 0., 1.)
        arc = np.sin(t * 1.15) / (np.sin(t * 1.15) + np.sin((1 - t) * 1.15))
        move = arc * (1. - ramp(-8, 68, u))
        clavicle = (1. - move) * ramp(-3, 19, w) * ramp(-32, 8, u)
        # The posterior surface lengthens from the spine of the scapula to
        # the shaft. Let it span this distance instead of hanging in the axilla.
        back = .75 * ramp(0, -47, w) * ramp(-50, 30, u) * ramp(-35, 66, v)
        back *= ramp(143, 106, v)
        return {"Humerus" + side: move * (1 - back), "Clavicle-X" + side: clavicle * (1 - back),
                "ScapulaBlade" + side: (1. - move - clavicle) * (1 - back),
                "Span Posterior deltoid" + side: back}

    if name == "Teres major":
        root = ramp(55, 95, u)
        return {"ScapulaBlade" + side: root, "Span Axillary fold" + side: 1. - root}
    move = ramp(62, -8, u)
    return {"Humerus" + side: move, "ScapulaBlade" + side: 1. - move}


def _fan(name, side, p, rig):
    from skin_torso import trunk

    x, y, z = p.T
    x = abs(x)
    if name == "Pectoralis major":
        distance = x + .12 * (y - 24.)
        t = np.clip((distance - 105.) / 111., 0., 1.)
        reach = .37 * ramp(0., 1., t) + .63 * t
        roll = .38 * ramp(150, 230, distance)
        span = "Span Pectoral" + side
        collar = ramp(1345, 1424, z) * ramp(-64, -2, y) * (1. - reach)
    else:
        reach = ramp(1175, 1351, z) * ramp(82, 174, x) * ramp(155, 81, y)
        roll = .58 * ramp(1260, 1350, z) * ramp(110, 63, y)
        span = "Span Latissimus" + side
        collar = np.zeros_like(x)
    base = {k: weight * (1. - reach - collar) for k, weight in trunk(p, rig).items()}
    base["Humerus" + side] = reach * roll
    base[span] = reach * (1. - roll)
    base["Clavicle-X" + side] = collar
    return base


def weights(obj, p, rig):
    name = obj["anatomy"]
    side = "." + obj["side"].lower()
    sign = 1 if side == ".l" else -1
    u, v, w = local(p, rig.data.bones["Humerus" + side]).T
    u = u * sign
    if obj["subtool"] == 7:
        return _arm(obj, side, u, v, w, p[:, 2])
    if obj["subtool"] == 5:
        return _shoulder(name, side, u, v, w)
    return _fan(name, side, p, rig)


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    sign = 1 if side == ".l" else -1
    base = rig.data.bones["Humerus" + side]
    frame = np.asarray(base.matrix_local)[:3, :3]
    u, v, w = local(p, base).T
    u = sign * u
    name = obj["anatomy"]
    if name == "Triceps brachii":
        # Reduce the bulk at the back of the elbow without moving the tip.
        along = v - 1000 * base.length
        thickness = ramp(6, -45, w) * ramp(207, 268, v) * ramp(326, 293, v)
        delta = np.column_stack((np.zeros_like(u), -.19 * along, -.30 * w))
        contract(obj, rig, side, p, (thickness[:, None] * delta) @ frame.T)
    if name == "Brachialis":
        belly = ramp(180, 248, v) * ramp(327, 293, v)
        outside = ramp(5, -30, u)
        delta = np.column_stack((-5. * sign * outside, np.zeros_like(u), -6. * outside))
        contract(obj, rig, side, p, (belly[:, None] * delta) @ frame.T)
    if name == "Biceps brachii":
        # The insertion swings furthest away from the shaft around mid-flexion.
        # Keep the deep side of the belly in contact with brachialis.
        deep = ramp(150, 242, v) * ramp(342, 292, v) * ramp(72, 22, w)
        shape = key(obj, "Elbow crease", p - deep[:, None] * 15. * frame[:, 2])
        drive(shape, rig, "Ulna" + side, "Z", f".5-.5*cos(max(0,{-sign}*angle)*2.5)")

        # Take up slack in the arch over the humeral head as the arm lifts.
        long = weights["Span Long tendon" + side]
        a = ramp(20, -24, u) * ramp(60, -6, v) * long
        lift = np.array((15 * sign, 19., -7.))
        shape = key(obj, "Tendon glide", p + a[:, None] * (lift @ frame.T))
        drive(shape, rig, base.parent.name, "XZ", "min(1,(max(0,x)*max(0,x)+z*z)*.55)", "SWING_TWIST_Y")
    if name != "Deltoid":
        return

    for axis, label, outward in (("Z", "Side raise", -u), ("X", "Front raise", w)):
        cover = ramp(-33, 26, v) * ramp(145, 79, v)
        cover *= ramp(-22, 57, outward) * ramp(59, -1, u)
        lift = np.array((-sign * 11., -8., 0.) if axis == "Z" else (0., -4., 7.))
        delta = cover[:, None] * lift
        if axis == "Z":
            delta[:, 2] += 19. * ramp(-16, 40, w) * ramp(-32, 40, v) * ramp(143, 93, v)
        shape = key(obj, label, p + delta @ frame.T)
        neg = "-" if axis == "Z" and sign < 0 else ""
        drive(shape, rig, base.parent.name, axis, f".5-.5*cos(min(pi,max(0,{neg}angle*1.66)))",
              "SWING_TWIST_Y")
