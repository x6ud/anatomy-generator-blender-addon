"""Build straight muscle lines between two moving bone attachments."""

import bpy
from mathutils import Vector


def install(rig, paired, *, midline=(), reverse=(), frames=()):
    """Install mirrored and midline lines of action given rest points in mm."""
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    layers = {}
    for deform, name in ((True, "Muscle Deform"), (False, "Muscle Helpers")):
        layer = rig.data.collections.get(name) or rig.data.collections.new(name)
        layer.is_visible = False
        layers[deform] = layer

    def add(name, start, end, parent, deform):
        if name in edit:
            raise ValueError("Duplicate muscle bone " + name)
        bone = edit.new(name)
        bone.head, bone.tail = start, end
        bone.use_deform = deform
        if parent:
            bone.parent = edit[parent]
        bone.inherit_scale = "NONE"
        for group in list(bone.collections):
            group.unassign(bone)
        layers[deform].assign(bone)

    links = []

    def span(name, base, a, target, b):
        add("Span " + name, a, b, base, True)
        add("Insertion " + name, b, b + .012 * (b - a).normalized(), target, False)
        links.append(name)

    for name, parent, a, b, deform in frames:
        add(name, .001 * Vector(a), .001 * Vector(b), parent, deform)

    for side, sign, lines in (("", 1, midline), (".l", 1, paired), (".r", -1, paired)):
        for label, base, a, target, b in lines:
            if base.endswith("."):
                base = base[:-1] + side
            if target.endswith("."):
                target = target[:-1] + side
            u = .001 * Vector((sign * a[0], *a[1:]))
            v = .001 * Vector((sign * b[0], *b[1:]))
            span(label + side, base, u, target, v)
            # Same axis, opposite roll references. Interpolate the two
            # spans along the fibre to distribute twist without kinks.
            if label in reverse:
                span("Reverse " + label + side, target, v, base, u)

    bpy.ops.object.mode_set(mode="OBJECT")
    for label in links:
        bone = rig.pose.bones["Span " + label]
        stretch = bone.constraints.new("STRETCH_TO")
        stretch.name = "Muscle length"
        stretch.target, stretch.subtarget = rig, "Insertion " + label
        stretch.rest_length = bone.bone.length
        stretch.volume = "NO_VOLUME"
        stretch.keep_axis = "SWING_Y"
