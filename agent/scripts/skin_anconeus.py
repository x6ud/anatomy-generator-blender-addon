"""Anconeus on the lateral faces of the distal humerus and olecranon."""

import bpy
import numpy as np

from attachments import _ramp
from skin_keys import drive, key
from surfaces import _array


def helpers(rig):
    """Share the elbow rotation at the corner while holding the two ends."""
    layer = rig.data.collections.get("Muscle Deform") or rig.data.collections.new("Muscle Deform")
    layer.is_visible = False
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    for side in (".l", ".r"):
        ulna = edit["Ulna" + side]
        bone = edit.new("Anconeus" + side)
        bone.head = ulna.head
        bone.tail = ulna.head.lerp(ulna.tail, .14)
        bone.roll = ulna.roll
        bone.parent = edit["Humerus" + side]
        bone.use_deform = True
        bone.inherit_scale = "NONE"
        for group in list(bone.collections):
            group.unassign(bone)
        layer.assign(bone)
    bpy.ops.object.mode_set(mode="OBJECT")
    for side in (".l", ".r"):
        target = rig.pose.bones["Anconeus" + side].constraints.new("COPY_ROTATION")
        target.name = "Elbow bisector"
        target.target = rig
        target.subtarget = "Ulna" + side
        target.owner_space = target.target_space = "LOCAL"
        target.influence = .5


def _local(obj, rig):
    side = "." + obj["side"].lower()
    bone = rig.data.bones["Ulna" + side]
    frame = np.asarray(bone.matrix_local)[:3, :3] * np.array((-1. if side == ".l" else 1., 1., 1.))
    return side, np.asarray(bone.head_local) * 1000., frame


def weights(obj, p, rig):
    side, pivot, frame = _local(obj, rig)
    # Posterior, distal and lateral axes have the same signs on both arms.
    x, y, _ = ((p - pivot) @ frame).T
    t = np.clip((np.arctan2(y, x) + .95) / 1.65, 0., 1.)
    return {"Humerus" + side: (1. - t)**2, "Anconeus" + side: 2. * t * (1. - t), "Ulna" + side: t**2}


def _section(name, obj, pivot, frame):
    mesh = bpy.data.objects[name + "." + obj["side"]].data
    points = _array(mesh.vertices, "co", 3, np.float32) * 1000.
    return (points - pivot) @ frame


def _support(points, lateral, normal, quantile):
    """Estimate a contact plane on the lateral bone surface, excluding the shaft."""
    x, y, z = points.T
    contact = (abs(z - lateral) < 6.) & (y > -25.) & (y < 35.)
    return np.percentile((x * np.cos(normal) + y * np.sin(normal))[contact], quantile)


def _corner(a, b):
    # Round only the last few millimetres of the crease to keep the
    # thin edge from folding through itself between adjacent rings.
    return np.minimum(a, b) - np.maximum(8. - abs(a - b), 0.)**2 / 32.


def _deep_bend(humerus, ray, height, radius, lateral):
    """Transfer the unsupported corner onto the exposed lateral condyle."""
    # The olecranon rotates away at deep flexion. Replace the bevel in
    # that sector with the bone's support measured along each posed ray.
    rim = humerus[(abs(humerus[:, 2] - 20.) < 3.) & (humerus[:, 1] > -10.), :2]
    condyle = np.max(rim @ np.stack((np.cos(ray), np.sin(ray))), axis=0)
    contact = _ramp(-.4, .41, ray) * _ramp(1.40, .74, ray)
    # Retain a thin layer over the bone. Let the medial edge slide
    # laterally around the olecranon alongside the triceps tendon.
    dr = contact * (np.minimum(condyle + 1.35 - height, 0.) - .32 * (radius - height))
    edge = _ramp(.75, 1.36, ray) * _ramp(1.93, 1.59, ray)
    edge *= _ramp(5., 14., lateral) * _ramp(24., 18., lateral)
    dz = .32 * (20. - lateral) * contact + 3.2 * edge
    return dr, dz


def correctives(obj, p, rig, weights):
    """Tension the two sides separately, with a short bevel over the joint."""
    side, pivot, frame = _local(obj, rig)
    x, y, z = ((p - pivot) @ frame).T
    phi, radius = np.arctan2(y, x), np.hypot(x, y)
    shaft = weights["Ulna" + side]
    guide = weights["Anconeus" + side]
    gain = _ramp(-1.1, -.5, phi) * _ramp(.95, .43, phi)
    # Use angular sections of the actual resting mesh to measure thickness.
    sections = np.linspace(phi.min(), phi.max(), 10)
    centers = []
    for t in sections:
        band = radius[abs(phi - t) < .16]
        centers.append(np.mean(np.percentile(band, (5, 95))))
    mid = np.interp(phi, sections, centers)

    humerus = _section("Humerus", obj, pivot, frame)
    upper = _support(humerus, 22., -.13, 90)
    lower = _support(_section("Ulna", obj, pivot, frame), 15., -.10, 97)
    bevel = .63 * upper + .37 * lower
    sign = -1. if side == ".l" else 1.
    for degrees in (35, 70, 105, 140):
        a = np.radians(degrees)
        # Recover the effective rotation of the Preserve Volume blend.
        phase = 2. * np.arctan2(shaft * np.sin(.5 * a) + guide * np.sin(.25 * a),
                                1. + shaft * (np.cos(.5 * a) - 1.) + guide * (np.cos(.25 * a) - 1.))
        ray = phi + phase
        # Intersect the rotated fibres with the three support planes.
        height = _corner(upper / np.maximum(.1, np.cos(ray + .13)),
                         lower / np.maximum(.1, np.cos(ray - a + .10)))
        cap = bevel + 8. * (np.cos(.5 * a) - .35)
        height = _corner(height, cap / np.maximum(.1, np.cos(ray - .5 * a)))
        amount = gain * np.sin(min(.5 * np.pi, .90 * a))
        target = height + .55 * (radius - mid) + .17 * (18. - z)
        dr = (target - radius) * amount
        dz = (12. - z) * .30 * amount
        delta = np.column_stack((np.cos(phi) * dr, np.sin(phi) * dr, dz))
        shape = key(obj, "Olecranon " + str(degrees), p + delta @ frame.T)
        drive(shape, rig, "Ulna" + side, "Z", f"max(0,1-abs({sign / np.deg2rad(35):.8f}*angle-{degrees // 35}))")
        if degrees == 140:
            # Apply only the extra offset, pulled back along the same rest
            # rays. The existing interpolation through 110 degrees is intact.
            dr, dz = _deep_bend(humerus, ray, height, radius + dr, z + dz)
            delta = np.column_stack((np.cos(phi) * dr, np.sin(phi) * dr, dz))
            shape = key(obj, "Condyle contact", p + delta @ frame.T)
            t = f"min(1,max(0,({sign}*angle-{np.deg2rad(110):.8f})/{np.deg2rad(30):.8f}))"
            drive(shape, rig, "Ulna" + side, "Z", f"1-pow(1-pow({t},2),4)")
