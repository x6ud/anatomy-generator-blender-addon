"""Cranial joints, radiocarpal and ankle controls, and individual digits."""

import bpy
import numpy as np
from mathutils import Vector


def _axis(start, end):
    delta = end - start
    return delta / np.linalg.norm(delta)


def _joint(proximal, distal):
    """Fit the rounded distal head of the preceding phalanx or metapodial."""
    direction = _axis(proximal.mean(0), distal.mean(0))
    along = proximal @ direction
    end = proximal[along > along.max() - .35 * np.ptp(along)]
    section = end - np.outer(end @ direction, direction)
    radius = np.sqrt(2 * np.linalg.eigvalsh(np.cov(section.T))[-2])
    cap = proximal[along > along.max() - 1.3 * radius]
    origin = cap.mean(0)
    rel = cap - origin
    system = np.column_stack((2 * rel, np.ones(len(cap))))
    center = np.linalg.lstsq(system, np.sum(rel ** 2, axis=1), rcond=None)[0][:3]
    return origin + center


def _end(p, start):
    direction = _axis(start, p.mean(0))
    reach = (p - start) @ direction
    return p[reach > reach.max() * .88].mean(0)


def _contact(a, b):
    distance = np.linalg.norm(a[:, None] - b, axis=2)
    threshold = distance.min() + .002
    return (a[distance.min(1) <= threshold].mean(0) + b[distance.min(0) <= threshold].mean(0)) * .5


def _rigid(r, label, index, parent):
    """Use a rigid child in the hidden collection, never skin to a handle."""
    bone = r.edit[parent]
    r.bone(label, bone.head, bone.tail, parent, z_axis=bone.z_axis)
    r.bind(index, label)


def _head(r):
    pivot = r.edit["Neck1"].tail
    r.bone("Head", pivot, (0, .001, 1.706), "Neck1", control=True, connect=True,
           x_axis=(1, 0, 0), order="ZYX", limits=((-35, 30), (-55, 55), (-35, 35)))
    _rigid(r, "Cranium", 0, "Head")

    # The two condyles are the upper posterior extrema of the rami.
    jaw = r.points[18]
    condyles = jaw[(jaw[:, 1] > -.025) & (jaw[:, 2] > 1.610)]
    center = (condyles.min(0) + condyles.max(0)) * .5
    center[0] = 0.
    chin = jaw[jaw[:, 2] < jaw[:, 2].min() + .004].mean(0)
    chin[0] = 0.
    r.bone("Mandible", center, chin, "Head", control=True, x_axis=(1, 0, 0),
           limits=((0, 24), (0, 0), (0, 0)))
    _rigid(r, "Lower jaw", 18, "Mandible")
    for i in range(1, 30):
        if i != 18:
            r.bind(i, "Lower jaw" if i in (15, 16, 17) or i <= 11 else "Cranium")


# Order follows thumb to little finger, and hallux to fifth toe. Each tuple
# begins with the metacarpal or metatarsal. The right side has the same order.
_HAND = ((120, 119, 133), (123, 122, 121, 134), (132, 131, 130, 137),
         (129, 128, 127, 136), (126, 125, 124, 135))
_FOOT = ((187, 188, 189), (183, 184, 185, 186), (190, 191, 192, 193),
         (194, 195, 196, 197), (198, 199, 200, 201))


def _curl_finger(r, name, thumb):
    def add_copy(rig):
        pose = rig.pose.bones[name]
        curl = pose.constraints.new("COPY_ROTATION")
        curl.name = "Copy Rotation from " + pose.parent.name
        curl.target, curl.subtarget = rig, pose.parent.name
        curl.target_space = curl.owner_space = "LOCAL"
        curl.mix_mode = "AFTER" if thumb else "BEFORE"
        curl.use_x = curl.use_y = False
        curl.use_z = True

    r.after(add_copy)


def _digits(r, side, prefix, parent, hand):
    left = side == "l"
    offset = 0 if left else (26 if hand else 22)
    part = "hand" if hand else "foot"
    for digit, chain in enumerate(_HAND if hand else _FOOT, 1):
        ids = [i - offset for i in chain]
        joints = [_joint(r.points[a], r.points[b]) for a, b in zip(ids, ids[1:])]
        joints.append(_end(r.points[ids[-1]], joints[-1]))
        ordinal = ("1st", "2nd", "3rd", "4th", "5th")[digit - 1]
        meta = ("Metacarpal" if hand else "Metatarsal") + f" {digit}.{side}"
        thumb = hand and digit == 1
        if thumb:
            base = _contact(r.points[113 - offset], r.points[ids[0]])
            r.bone(prefix + "Thumb", base, joints[0], parent, control=True,
                   z_axis=(1 if left else -1, -.3, 0), order="ZYX",
                   limits=((-30, 30), (-18, 18), (-30, 30)))
            _rigid(r, meta, ids[0], prefix + "Thumb")
        else:
            base = _end(r.points[ids[0]], joints[0])
            r.bone(meta, base, joints[0], parent, x_axis=(1, 0, 0))
            r.bind(ids[0], meta)

        previous = prefix + "Thumb" if thumb else parent
        for i, index in enumerate(ids[1:]):
            level = "Proximal" if i == 0 else ("Distal" if i == len(ids) - 2 else "Middle")
            name = f"{level} phalanx of {part}-{ordinal} finger.{side}"
            if i == 0 and ((hand and digit == 3) or (not hand and digit == 2)):
                name = prefix + ("FingerBase" if hand else "ToeBase")
            if hand:
                flex = ((-70, 10) if thumb else (-90, 75)) if not i else (
                    (-110, 10) if level == "Middle" else (-80, 10))
                if not left:
                    flex = -flex[1], -flex[0]
                limits = ((-10, 10) if not i else (0, 0), (0, 0), flex)
                # Aim the finger joints across the palm. The thumb folds
                # across the fingers, around a separate oblique axis.
                axes = {"z_axis": (-1 if left else 1, -.3, 0) if thumb else (0, -1, 0)}
            else:
                limits = ((-45, 35) if not i else (-10, 45), (0, 0), (0, 0))
                axes = {"x_axis": (1, 0, 0)}
            r.bone(name, joints[i], joints[i + 1], previous, control=True,
                   connect=thumb or i != 0, limits=limits, **axes)
            if hand and i:
                _curl_finger(r, name, thumb)
            _rigid(r, f"{level} {part} {digit}.{side}", index, name)
            previous = name


def _hand(r, side, prefix):
    control = prefix + "Hand"
    wrist = r.edit[prefix + "ForeArm"].tail
    palm = "Palm." + side
    end = Vector((wrist.x, -.003, .767))
    r.bone(control, wrist, end, prefix + "ForeArm", control=True, connect=True,
           z_axis=(0, -1, 0), limits=((-20, 30), (0, 0), (-85, 85)), order="ZYX")
    # Pronation is eccentric to the elbow-wrist control. Carry the palm and
    # all of its digits on the actual radius, adding only local wrist motion.
    r.bone(palm, wrist, end, "Radius." + side, z_axis=(0, -1, 0))
    first = 112 if side == "l" else 86
    for index in range(first, first + 7):
        r.bind(index, palm)

    def wrist_motion(rig):
        c = rig.pose.bones[palm].constraints.new("COPY_ROTATION")
        c.name = "Wrist motion"
        c.target, c.subtarget = rig, control
        c.owner_space = c.target_space = "LOCAL"
        c.euler_order = "ZYX"

    r.after(wrist_motion)
    _digits(r, side, prefix, palm, True)


def _hand_handles(rig):
    # Both hands use this unlinked display shape. The selectable outline
    # follows the radiocarpal pivot even when it leaves the Auto IK axis.
    mesh = bpy.data.meshes.new("Wrist handle")
    verts = [(x, y, z) for y, width in ((.02, .34), (1., .57))
             for x, z in ((-.18, 0), (0, -width), (.18, 0), (0, width))]
    edges = [(i, 4 + i) for i in range(4)]
    for row in (0, 4):
        edges.extend((row + i, row + (i + 1) % 4) for i in range(4))
    mesh.from_pydata(verts, edges, [])
    widget = bpy.data.objects.new(mesh.name, mesh)
    for side, name in (("l", "LeftHand"), ("r", "RightHand")):
        pose = rig.pose.bones[name]
        pose.custom_shape = widget
        pose.custom_shape_transform = rig.pose.bones["Palm." + side]
        pose.custom_shape_wire_width = 2.


def _foot(r, side, prefix):
    shin = "ShinControl." + side
    ankle = r.edit[shin].tail
    control = prefix + "Foot"
    # The ankle stays at the centre of the talar dome. The heel gives
    # Auto IK a posterior lever so lifting the foot bends the knee.
    end = ankle + Vector((0, .036, -.023))
    r.bone(control, ankle, end, shin, control=True, connect=True, x_axis=(1, 0, 0),
           order="ZYX", limits=((-25, 45), (0, 0), (-10, 10)))

    def bias_knee(rig):
        rig.pose.bones[control].ik_stiffness_x = .75

    r.after(bias_knee)
    name = "Tarsus." + side
    r.bone(name, ankle, end, control, x_axis=(1, 0, 0))
    for i in ((148, 150, 156, 157, 158, 159, 160) if side == "l" else
              (147, 149, 151, 152, 153, 154, 155)):
        r.bind(i, name)
    _digits(r, side, prefix, name, False)


def build(r):
    _head(r)
    for side, prefix in (("l", "Left"), ("r", "Right")):
        _hand(r, side, prefix)
        _foot(r, side, prefix)
    r.after(_hand_handles)
