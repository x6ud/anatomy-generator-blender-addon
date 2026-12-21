"""Fit the ecorche's rest armature to the same map as the bound surfaces."""

from contextlib import contextmanager

import bpy
import numpy as np
from mathutils import Vector


_BIND = "_anatomy_bind_bones"


def bind(data):
    """Return neutral heads, tails, roll axes and spline offsets by bone name."""
    # Store this on the armature so reloading, undoing or switching models
    # never changes the neutral coordinates from which the next edit starts.
    if _BIND not in data:
        data[_BIND] = {
            b.name: [*b.head_local, *b.tail_local, *b.matrix_local.col[2].xyz, b.bbone_curveinz, b.bbone_curveoutz]
            for b in data.bones
        }
    return data[_BIND]


def _is_arm(bone):
    # The forearm control and the two shafts belong to different chains.
    # Both chains, including the palm on the radius, share this field.
    while bone:
        if bone.name in {"LeftArm", "RightArm", "Deltoid.l", "Deltoid.r"}:
            return True
        bone = bone.parent
    return False


@contextmanager
def _edit(rig):
    context = bpy.context
    layer = context.view_layer
    active, mode = layer.objects.active, rig.mode
    if context.mode not in {"OBJECT", "POSE"} or mode not in {"OBJECT", "POSE"}:
        raise ValueError("Adjust proportions in Object or Pose mode")
    selected = [o for o in context.selected_objects if o.type == "ARMATURE"]
    posed = [o for o in selected if o.mode == "POSE"]
    bone = rig.data.bones.active
    active_bone = bone.name if bone else None
    mirror = rig.data.use_mirror_x
    try:
        # Exiting a multi-object pose session also affects other rigs.
        # Re-enter it with the same subset after editing only this model.
        if mode == "POSE":
            bpy.ops.object.mode_set(mode="OBJECT")
        for obj in selected:
            if obj != rig:
                obj.select_set(False)
        layer.objects.active = rig
        rig.select_set(True)
        rig.data.use_mirror_x = False
        bpy.ops.object.mode_set(mode="EDIT")
        yield rig.data.edit_bones
    finally:
        if rig.mode == "EDIT":
            bpy.ops.object.mode_set(mode="OBJECT")
        if mode == "POSE":
            for obj in posed:
                obj.select_set(True)
            bpy.ops.object.mode_set(mode=mode)
        rig.data.use_mirror_x = mirror
        rig.data.bones.active = rig.data.bones.get(active_bone) if active_bone else None
        rig.select_set(rig in selected)
        for obj in selected:
            obj.select_set(True)
        layer.objects.active = active


def _rulers(source, fitted, pivot, tips, markers):
    """Keep both insertions at their neutral readings on a shared set of rulers."""
    origin, moved = source[pivot], fitted[pivot]
    old, new = source[tips, 0] - origin, fitted[tips, 0] - moved
    axes = source[markers, 0] - origin
    # The distance drivers recover dot(tip, axis) / width**2 from three
    # lengths. Solve both projections in the new plane, then restore the
    # out-of-plane component of each axis on the same side as before.
    width = np.linalg.norm(axes[0])
    projections = old @ axes.T / width**2
    inverse, _, rank, _ = np.linalg.lstsq(new, projections, rcond=None)
    if rank < 2:
        raise ValueError("Body proportions would collapse a muscle reference frame")
    inverse = inverse.T
    width *= np.linalg.norm(new[0]) / np.linalg.norm(old[0])
    width = min(width, 1. / np.linalg.norm(inverse, axis=1).max())
    planar = width * inverse
    normal = np.cross(*new)
    normal /= np.linalg.norm(normal)
    depth = np.sqrt(np.maximum(0., 1. - (planar**2).sum(axis=1)))
    depth *= np.sign(axes @ np.cross(*old))
    positions = moved + width * (planar + depth[:, None] * normal)
    fitted[markers] += (positions - fitted[markers, 0])[:, None, :]


def _references(index, source, fitted):
    for side, prefix in ((".l", "Left"), (".r", "Right")):
        def ids(*names):
            return [index[n + side] for n in names]

        i = index["Humerus" + side]
        fitted[index["Humeral reference O" + side], 0] = fitted[i, 1]
        _rulers(source, fitted, (i, 1), ids("Insertion Biceps", "Insertion Brachialis"),
                ids("Humeral reference X", "Humeral reference Z"))
        _rulers(source, fitted, (i, 0), ids("Insertion Long tendon", "Insertion Short tendon"),
                ids("Bicipital X", "Bicipital Y", "Bicipital Z"))
        # The rest distance ratios for single-tip guides are preserved by
        # carrying the whole triangle through the same similarity transform.
        for target, markers in (("Insertion Long tendon", ids("Bicipital Groove")),
                                ("Insertion Triceps", ids("Triceps guide", "Triceps guide Z"))):
            j = index[target + side]
            origin, moved = source[i, 0], fitted[i, 0]
            old = Vector(source[j, 0] - origin)
            new = Vector(fitted[j, 0] - moved)
            transform = np.asarray(old.rotation_difference(new).to_matrix()) * (new.length / old.length)
            fitted[markers] = (source[markers] - origin) @ transform.T + moved

        # The deep thenar muscle compares its width to the palm-to-thumb
        # distance. Keep the distal point on the first metacarpal.
        fan, palm, thumb = ids("Thenar fan", "Palm", "Metacarpal 1")
        scale = (np.linalg.norm(fitted[palm, 0] - fitted[thumb, 0]) /
                 np.linalg.norm(source[palm, 0] - source[thumb, 0]))
        width = scale * np.linalg.norm(source[fan, 1] - source[fan, 0])
        edge = fitted[fan, 0] - fitted[fan, 1]
        fitted[fan, 0] = fitted[fan, 1] + width * edge / np.linalg.norm(edge)

        # The custom limit frame has a fixed angular offset from the
        # forearm. It must rotate with the hinge even if its length changes.
        i, j = index[prefix + "ForeArm"], index["ElbowLimit" + side]
        old = Vector(source[i, 1] - source[i, 0])
        new = Vector(fitted[i, 1] - fitted[i, 0])
        rotation = np.asarray(old.rotation_difference(new).to_matrix())
        fitted[j] = (source[j] - source[i, 0]) @ rotation.T + fitted[i, 0]

        # The half-angle frame and the four fibre bisectors are constructed
        # from their anchors. Nonlinear maps do not preserve midpoints.
        shoulder, elbow = fitted[index[prefix + "Arm"]]
        fitted[index["Deltoid" + side]] = shoulder, shoulder + .21 * (elbow - shoulder)
        for fibre in ("Anterior", "Middle front", "Middle rear", "Posterior"):
            name = "Deltoid " + fibre + side
            a, b = (fitted[index[stem + name], 0] for stem in ("Origin ", "Insertion "))
            fitted[index[name]] = .5 * (a + b), b


def update(rig, warp):
    """Apply warp(points_in_metres, arm_mask) without writing pose channels."""
    reference = bind(rig.data)
    index = {name: i for i, name in enumerate(reference)}
    if set(index) - set(rig.data.bones.keys()):
        raise ValueError("The bind skeleton contains missing or renamed bones")
    bones = [rig.data.bones[name] for name in index]
    values = np.array([reference[name].to_list() for name in index])
    source = values[:, :6].reshape(-1, 2, 3)
    arm = np.repeat([_is_arm(b) for b in bones], 2).reshape(-1, 2)
    spans = {index[p.name]: index[c.subtarget] for p in rig.pose.bones if p.name in index
             for c in p.constraints if c.type == "STRETCH_TO" and c.target == rig and c.subtarget in index}
    for i, j in spans.items():
        arm[i, 1] = arm[j, 0]
    fitted = warp(source.reshape(-1, 3).copy(), arm.ravel()).reshape(source.shape)
    for i, j in spans.items():
        fitted[i, 1] = fitted[j, 0]
    _references(index, source, fitted)
    lengths = np.linalg.norm(fitted[:, 1] - fitted[:, 0], axis=1)
    if not np.isfinite(fitted).all() or lengths.min() < 1.e-5:
        raise ValueError("Body proportions would collapse a bone")

    with _edit(rig) as edit:
        joints = [edit[name] for name in index]
        connected = [b for b in joints if b.use_connect]
        for b in connected:
            b.use_connect = False
        for i, b in enumerate(joints):
            b.head, b.tail = fitted[i]
            before = Vector(source[i, 1] - source[i, 0])
            turn = before.rotation_difference(b.tail - b.head)
            b.align_roll(turn @ Vector(values[i, 6:9]))
            if b.bbone_segments > 1:
                b.bbone_curveinz, b.bbone_curveoutz = values[i, 9:] * (lengths[i] / before.length)
        for b in connected:
            b.head = b.parent.tail
            b.use_connect = True
        for side, prefix in ((".l", "Left"), (".r", "Right")):
            edit["ElbowLimit" + side].align_roll(edit[prefix + "ForeArm"].z_axis)
            # These helpers copy absolute rotation in pose space. A rest
            # offset here would already pull the fascia in a neutral pose.
            femur = edit["Femur" + side]
            for label in ("Trochanter", "Adductor origin", "Tract insertion"):
                helper = edit[label + side]
                helper.tail = helper.head + helper.length * femur.y_axis
                helper.align_roll(femur.z_axis)
            # A guide's roll is copied by its rib even in the neutral pose.
            for n in range(1, 13):
                shaft, guide = edit[f"Rib{n}-Start{side}"], edit[f"Rib{n}-Guide{side}"]
                guide.head = shaft.tail
                guide.tail = shaft.tail + .08 * (shaft.tail - shaft.head)
                guide.align_roll(shaft.z_axis)

    for p in rig.pose.bones:
        for c in p.constraints:
            if c.type == "STRETCH_TO" and c.target == rig:
                c.rest_length = p.bone.length


def update_seams(rig, surfaces):
    """Rebind the shoulder contact nodes after fitting all their source meshes."""
    aligned = set()
    for obj in surfaces:
        modifier = obj.modifiers.get("Deltopectoral seam")
        if not modifier:
            continue

        def socket(name):
            identifier = modifier.node_group.interface.items_tree[name].identifier
            return getattr(modifier.properties.inputs, identifier)

        guide = socket("Guide").value
        side = "." + obj["side"].lower()
        shaft = rig.data.bones["Humerus" + side].matrix_local.to_3x3()
        if guide and guide not in aligned:
            # Three identical tripods measure relative rotation of the
            # humerus, deltoid and tendon. A nonlinear body map can skew
            # their axes, so rebuild these ruler points in the shaft frame.
            mesh = guide.data
            origin = rig.data.bones["Insertion Pectoral sternal" + side].head_local
            x, y = origin + .05 * shaft.col[0], origin + .05 * shaft.col[1]
            for first in (13, 16, 19):
                for i, point in enumerate((origin, x, y), first):
                    mesh.vertices[i].co = point
                    for key in mesh.shape_keys.key_blocks:
                        key.data[i].co = point
            mesh.shape_keys.update_tag()
            mesh.update()
            aligned.add(guide)

        # Pair indices remain valid through reshaping. Recompute the
        # material offset in shaft coordinates to remove neutral strain.
        for i in range(5):
            other = socket("Biceps" if i < 3 else "Neighbour").value
            if other:
                a, b, _ = socket(f"Pair {i}").value
                delta = obj.data.vertices[int(a)].co - other.data.vertices[int(b)].co
                socket(f"Offset {i}").value = delta @ shaft
        obj.update_tag()
