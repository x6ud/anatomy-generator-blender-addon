"""Shared axial weights for the trunk, shoulder girdle, throat and face.

The input is the fitted rest sculpture in millimetres. The resulting vertex
groups blend rib hinges and vertebrae sampling the spinal B-Bones, with
five stretch bones for the abdominal wall and sternocleidomastoids.
"""

import bpy
import numpy as np
from mathutils import Vector

from attachments import _islands, _ramp


def _mix(base, other, w):
    out = {name: (1. - w) * a for name, a in base.items()}
    for name, b in other.items():
        out[name] = out.get(name, 0.) + w * b
    return {name: a for name, a in out.items() if np.any(a)}


def _to(base, name, w):
    return _mix(base, {name: 1.}, w)


def _bands(z, centers, radius):
    """Blend adjacent levels with compact support and soft end conditions."""
    h = np.clip(z, centers[0], centers[-1])
    values = np.maximum(0., 1. - ((h - np.asarray(centers)) / radius) ** 2) ** 3
    return values / values.sum(axis=0)


_LUMBAR = ("Pelvis", "L4", "L2")
_THORACIC = ("T12", "T10", "T8", "T6", "T4", "T2", "T1")
_CERVICAL = ("T1", "C7", "C5", "C3", "C1")


def _spine(rig, z, names, radius):
    levels = [rig.data.bones[name].head_local.z * 1000 for name in names]
    return dict(zip(names, _bands(z, np.array(levels)[:, None], radius), strict=True))


def _ribs(p, rig):
    # Interpolate the level of a rib from its head to its costochondral
    # junction. Use a shared field for adjoining serratus slips and oblique.
    x, y, z = p.T
    side = "l" if x.mean() >= 0 else "r"
    names = [f"Rib{i}-Start.{side}" for i in range(12, 0, -1)]
    joints = [rig.data.bones[name] for name in names]
    origin = np.array([b.head_local for b in joints]) * 1000
    end = np.array([b.tail_local for b in joints]) * 1000
    along = np.clip((origin[:, 1:2] - y) / (origin - end)[:, 1:2], 0., 1.)
    levels = origin[:, 2:3] + along * (end - origin)[:, 2:3]
    levels[:2] = np.minimum(levels[:2], levels[2] - np.array([[42.], [21.]]))
    shaft = _bands(z, levels, 62.)
    out = {}
    for name, w in zip(names, shaft, strict=True):
        if np.any(w):
            out[name] = w
    # The anterior ends of the true ribs follow the sternal plate. Keep
    # the two sides together at the linea alba even during axial rotation.
    front = _ramp(17, -67, y) * _ramp(115, 22, np.abs(x))
    return _to(out, "Sternum", front)


def trunk(p, rig):
    """Common costal and abdominal motion, before limb or scapula influence."""
    x, y, z = p.T
    rear = _ramp(-38, 100, y)
    axis = _spine(rig, z, _THORACIC, 84.)
    lateral = _ramp(10, 107, np.abs(x))
    chest = _mix(_ribs(p, rig), axis, rear * (1. - .68 * lateral))
    # The abdomen spans from pubis and iliac crest to the costal arch.
    # Spread compression through that entire interval, including the flank.
    base = _spine(rig, z, _LUMBAR, 185.)
    floor = rig.data.bones["Pelvis"].tail_local.z * 1000 - 76. + 64. * rear
    roof = rig.data.bones["T12"].head_local.z * 1000 + 34. - 43. * rear
    s = np.clip((z - floor) / (roof - floor), 0., 1.)
    core = _to(base, "Pelvis", _ramp(.56, .03, s))
    wall = _mix(core, chest, _ramp(.03, 1., s))
    # A sternum-to-pubis span limits the hollow produced by projecting
    # the chest rotation far below the sternum as the trunk flexes.
    if "Abdominal wall" in rig.data.bones:
        center = _ramp(141, 55, np.abs(x)) * _ramp(25, -39, y)
        mid = _ramp(885, 1010, z) * _ramp(1266, 1150, z)
        return _to(wall, "Abdominal wall", .49 * center * mid)
    return wall


def _face(obj, p):
    x, y, z = p.T
    name = obj["anatomy"]
    skull = {"Cranium": 1.}
    if name == "Temporalis":
        jaw = _ramp(1628, 1599, z) * _ramp(24, -8, y)
    elif name == "Masseter":
        jaw = _ramp(1608, 1557, z)
    elif name == "Orbicularis oris":
        # The two lip rims are separate through the centre of this shell.
        # Identify them by connectivity before tapering toward the corners.
        jaw = _ramp(1583, 1540, z)
        for ids in _islands(obj.data, np.abs(x) < 24.):
            lower = z[ids].mean() < 1563
            target = .95 if lower else 0.
            w = _ramp(24., 4. if lower else 13., np.abs(x[ids]))
            jaw[ids] += w * (target - jaw[ids])
    elif name == "Mentalis":
        return {"Lower jaw": 1.}
    elif name in {"Buccinator", "Depressor labii inferioris", "Depressor anguli oris",
                  "Zygomaticus major", "Zygomaticus minor", "Levator anguli oris"}:
        jaw = _ramp(1593, 1538, z)
    else:
        return skull
    return _to(skull, "Lower jaw", jaw)


def helpers(rig):
    """Create spans for the abdominal midline and both heads of each SCM."""
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    deform = rig.data.collections["Deform"]

    def add(name, parent, start, end, deforming=True):
        bone = edit.new(name)
        bone.head, bone.tail = start, end
        bone.parent = edit[parent]
        bone.inherit_scale = "NONE"
        bone.use_deform = deforming
        for group in list(bone.collections):
            group.unassign(bone)
        deform.assign(bone)

    def landmark(parent, local_mm):
        return edit[parent].matrix @ (Vector(local_mm) * .001)

    links = {}
    tip = landmark("Sternum", (0., 173., 1.))
    add("Xiphoid anchor", "Sternum", tip, tip + Vector((0., 0., .012)), False)
    add("Abdominal wall", "Pelvis", landmark("Pelvis", (0., -35., 91.)), tip)
    links["Abdominal wall"] = "Xiphoid anchor"
    for side, sign in (("l", 1.), ("r", -1.)):
        point = landmark("Cranium", (sign * 51., 3., 3.5))
        mastoid = "Mastoid." + side
        add(mastoid, "Cranium", point, point + Vector((0., 0., .012)), False)
        for label, origin, parent in (
                ("sternal", (sign * 14., 3., -2.), "Sternum"),
                ("clavicular", (sign * .6, 28., 9.5), "Clavicle-X." + side)):
            span = f"SCM {label}.{side}"
            add(span, parent, landmark(parent, origin), point)
            links[span] = mastoid

    bpy.ops.object.mode_set(mode="OBJECT")
    for span, target in links.items():
        constraint = rig.pose.bones[span].constraints.new("STRETCH_TO")
        constraint.name = "Follow " + target
        constraint.target, constraint.subtarget = rig, target
        constraint.keep_axis = "SWING_Y"
        constraint.volume = "NO_VOLUME"
        constraint.rest_length = rig.data.bones[span].length


def _neck(p, rig):
    z = p[:, 2]
    neck = _spine(rig, z, _CERVICAL, 70.)
    neck = _to(neck, "Cranium", _ramp(1470, 1586, z))
    return _to(neck, "Sternum", _ramp(1515, 1434, z))


def _hyoid(z):
    # Spread anterior cervical compression over the complete distance
    # between the hyoid and the superior sternal margin.
    h = np.clip((z - 1420.) / 108., 0., 1.)
    return {"Sternum": 1. - h * .91, "C4": h * .41, "Cranium": h * .18, "Lower jaw": h * .32}


def _throat(name, p, rig, side):
    x, y, z = p.T
    neck = _neck(p, rig)
    if name == "Hyoid cartilage":
        # Keep each cartilage rigid while the jaw slides over the throat.
        return {"C4": .12, "Cranium": .04, "Lower jaw": .84}
    if name == "Digastric":
        base = _to(_hyoid(z), "Cranium", _ramp(1525, 1583, z))
        return _to(base, "Lower jaw", _ramp(-3, -64, y))
    if name.startswith("Sternocleidomastoid"):
        head = name.split()[-1]
        base = "Sternum" if head == "sternal" else "Clavicle-X." + side
        origin = 1420 if head == "sternal" else 1434
        weight = .38 * _ramp(origin, origin + 36, z) * _ramp(1592, 1554, z)
        stem = _to(neck, base, _ramp(origin + 83, origin + 4, z))
        return _to(stem, f"SCM {head}.{side}", weight)
    if name in {"Scalene group", "Lateral neck"}:
        return _to(_spine(rig, z, _CERVICAL, 65.), "Rib1-Start." + side, _ramp(1496, 1435, z))
    if name == "Levator scapulae":
        return _to(_spine(rig, z, _CERVICAL, 65.), "ScapulaBlade." + side, _ramp(1532, 1434, z))
    if name == "Omohyoid":
        outer = _mix(_hyoid(z), neck, _ramp(25, 56, np.abs(x)))
        return _to(outer, "ScapulaBlade." + side, _ramp(28, 109, np.abs(x)))
    if name == "Posterior neck":
        return _mix(trunk(p, rig), neck, _ramp(1405, 1494, z))
    return _hyoid(z)


def _back(name, p, rig, side):
    x, y, z = p.T
    x = np.abs(x)
    base = trunk(p, rig)
    blade = "ScapulaBlade." + side
    if name.startswith("Serratus"):
        # The sculpt stops short of the medial border of the blade. Let
        # it slide over the slips instead of pulling them through the lat.
        weight = _ramp(20, 117, y) * _ramp(1170, 1315, z)
        return _to(base, blade, weight * (.07 + .09 * _ramp(1285, 1350, z)))
    if name == "Rhomboid":
        return _to(base, blade, _ramp(7, 58 + .21 * np.maximum(1390 - z, 0), x))
    # Upper trapezius goes to the lateral clavicle and acromion. Preserve
    # a gradual transition across the fan to the spine and nuchal line.
    base = _mix(base, _neck(p, rig), _ramp(1400, 1495, z))
    outer = _ramp(7, 113, x) * _ramp(1255, 1380, z)
    edge = _ramp(107, 48, y) * _ramp(65, 140, x)
    return _mix(base, {blade: 1. - edge, "Clavicle-X." + side: edge}, outer)


def weights(obj, p, rig):
    tool = obj["subtool"]
    side = obj["side"].lower()
    name = obj["anatomy"]
    if tool == 2 or tool == 1 and name not in {"Hyoid cartilage", "Airway"}:
        return _face(obj, p)
    if tool in (1, 3):
        return _throat(name, p, rig, side)
    if tool == 4:
        return _back(name, p, rig, side)
    return trunk(p, rig)
