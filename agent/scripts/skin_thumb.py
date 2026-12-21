"""Straight thumb muscles on the palmar side of the hand."""

import bpy
import numpy as np

import skin_spans
from skin_elbow import _frame
from skin_keys import drive, key


THENAR = {"Thenar group", "Deep thenar group"}


def helpers(rig):
    """Span the superficial belly and hinge the deep fan on its long edge."""
    palm = rig.data.bones["Palm.l"]

    def point(x, y, z):
        # Reference hand in mm, measured in the palm frame.
        local = np.array((x, y, z)) * (palm.length / .052)
        return 1000. * np.asarray(palm.head_local) + np.asarray(palm.matrix_local)[:3, :3] @ local

    skin_spans.install(rig, [
        ("Thenar group", "Palm.", point(14, 3, 13), "Metacarpal 1.", point(45, 49, 40)),
    ])

    # A second stretch bone pointing at the thumb would swing the broad
    # origin of the adductor off the palm. Instead both ends of the sheet
    # rotate about the same metacarpal edge. Only the far end translates.
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    layer = rig.data.collections["Muscle Deform"]
    for side, sign in ((".l", 1.), (".r", -1.)):
        base, thumb = edit["Palm" + side], edit["Metacarpal 1" + side]
        x, y, z = base.x_axis * sign, base.y_axis, base.z_axis
        anchor = base.head + (3. * x + 7. * y + 8. * z) * (base.length / 52.)
        edge = (6. * x + 59. * y).normalized()
        origin = anchor + edge * (thumb.tail - anchor).dot(edge)
        reach = thumb.tail - origin
        normal = sign * edge.cross(reach).normalized()
        for name, start, end, parent in (
                ("Thenar fan", origin, thumb.tail, base.name),
                ("Thenar tip", thumb.tail, thumb.tail + .2 * reach, "Thenar fan" + side)):
            bone = edit.new(name + side)
            bone.head, bone.tail = start, end
            bone.align_roll(normal)
            bone.parent = edit[parent]
            bone.inherit_scale = "NONE"
            bone.use_deform = True
            for group in list(bone.collections):
                group.unassign(bone)
            layer.assign(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    for side in (".l", ".r"):
        fan = rig.pose.bones["Thenar fan" + side]
        tip = rig.pose.bones["Thenar tip" + side]
        lock = fan.constraints.new("LOCKED_TRACK")
        lock.name = "Metacarpal edge"
        lock.track_axis, lock.lock_axis = "TRACK_Y", "LOCK_X"
        location = tip.constraints.new("COPY_LOCATION")
        location.name = "Thumb knuckle"
        for constraint in (lock, location):
            constraint.target, constraint.subtarget = rig, "Metacarpal 1" + side
            constraint.head_tail = 1.


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    if obj["anatomy"] == "Thenar group":
        return {"Span Thenar group" + side: 1.}
    fan = rig.data.bones["Thenar fan" + side]
    t = np.clip(_frame(fan, p)[:, 1] / (1000. * fan.length), 0., 1.)
    return {fan.name: 1. - t, "Thenar tip" + side: t}


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    palm = rig.data.bones["Palm" + side]
    meta = rig.data.bones["Metacarpal 1" + side]
    scale = palm.length / .052
    if obj["anatomy"] == "Thenar group":
        # As the span crosses the thumb base keep room for the carpal
        # saddle under the belly. Fade the clearance at both attachments.
        sign = 1. if side == ".l" else -1.
        span = rig.data.bones["Span Thenar group" + side]
        t = np.clip(_frame(span, p)[:, 1] / (1000. * span.length), 0., 1.)
        support = (4. * t * (1. - t) * scale)[:, None]
        axes = np.asarray(palm.matrix_local)[:3, :3]
        for axis, delta, sense in (("X", (3.6 * sign, -1., 0.), 1.), ("Z", (0., 0., 3.5), sign)):
            shape = key(obj, "Thumb base " + axis, p + support * (axes @ delta))
            shape.slider_min = -.4
            drive(shape, rig, meta.parent.name, axis, f"max(-.4,min(1.,{sense / np.deg2rad(30.):.8f}*angle))")
        return

    # Restore part of the deep belly's volume as its width changes. Use
    # the fixed distance from wrist to saddle to cancel global rig scale.
    fan = rig.data.bones["Thenar fan" + side]
    tip = rig.data.bones["Thenar tip" + side]
    t = weights[tip.name]
    depth = _frame(fan, p)[:, 2] + 2. * scale
    delta = (depth * (1. - .6 * (2. * t - 1.)**4))[:, None] * np.asarray(fan.matrix_local.col[2].xyz)
    shape = key(obj, "Thenar depth", p + delta)
    shape.slider_min, shape.slider_max = -.4, 1.25
    driver = shape.driver_add("value").driver
    for label, start, end in (("width", fan, tip), ("reference", palm, meta)):
        var = driver.variables.new()
        var.name, var.type = label, "LOC_DIFF"
        for target, bone in zip(var.targets, (start, end)):
            target.id, target.bone_target = rig, bone.name
    rest = fan.length / (palm.head_local - meta.head_local).length
    driver.expression = f"min(1.25,max(-.4,{rest:.8f}*reference/max(width,1e-6)-1.))"
