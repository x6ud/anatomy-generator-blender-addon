"""Append a self-contained Ecorche and operate on its control rig."""

from pathlib import Path

import bpy
from mathutils import Vector

ASSET_BLEND = str(Path(__file__).resolve().parents[1] / "assets" / "anatomy.blend")
MODEL = "ecorche_v1"
ROLE = "anatomy_role"
BRANCHES = {"rig": "Rig", "bones": "Skeleton", "muscles": "Muscles", "guides": "Guides"}


def models():
    """Find local instances even after the user groups or renames them."""
    return [c for c in bpy.context.scene.collection.children_recursive
            if not c.library and c.get("anatomy_model") == MODEL]


def root_for(rig):
    """Resolve an exact rig, independent of selection and Blender name suffixes."""
    if not rig or rig.type != "ARMATURE" or rig.get(ROLE) != "rig":
        return None
    return next((root for root in models() if armature(root) == rig), None)


def model():
    """Blender can keep the last active object after deselecting everything."""
    active = bpy.context.view_layer.objects.active
    if active is None or not active.select_get():
        return None
    if active.type == "MESH" and active.get(ROLE) in {"bones", "muscles", "guides"}:
        root = root_for(active.parent)
        if root and root.all_objects.get(active.name) == active:
            return root
        return None
    return root_for(active)


def branch(role, root=None):
    root = root if root is not None else model()
    if root is not None:
        return next((c for c in root.children if c.get(ROLE) == role), None)


def armature(root=None):
    controls = branch("rig", root)
    if controls is not None:
        return next((o for o in controls.objects if o.type == "ARMATURE" and o.get(ROLE) == "rig"), None)


def import_asset(path=ASSET_BLEND):
    """Append an independent local copy, leaving existing instances intact."""
    existing = set(bpy.data.libraries)
    with bpy.data.libraries.load(path, link=False, recursive=True, reuse_local_id=False) as (source, target):
        if not {"Anatomy", *BRANCHES.values()}.issubset(source.collections):
            raise RuntimeError("Install the complete Ecorche asset with Anatomy Generator")
        target.collections = ["Anatomy"]
    for library in set(bpy.data.libraries) - existing:
        if not library.users_id:
            bpy.data.libraries.remove(library)
    root = target.collections[0]
    rig = armature(root) if root else None
    if not rig or root.get("anatomy_model") != MODEL or any(not branch(key, root) for key in BRANCHES):
        raise RuntimeError("Unsupported Anatomy asset or missing control rig")
    bpy.context.scene.collection.children.link(root)
    layer = bpy.context.view_layer
    layer.update()
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    rig.hide_set(False)
    rig.select_set(True)
    layer.objects.active = rig
    return root


def _bounds(root, graph):
    """Return the posed world bounds, excluding guide objects and user additions."""
    rig = armature(root)
    if rig is None:
        return None
    points = []
    for obj in root.all_objects:
        if obj.parent == rig and obj.get(ROLE) in {"bones", "muscles"}:
            surface = obj.evaluated_get(graph)
            world = surface.matrix_world
            points.extend(world @ Vector(corner) for corner in surface.bound_box)
    if points:
        return [(min(axis), max(axis)) for axis in zip(*points)]


def place(root):
    """Place a newly fitted model at the cursor, moving right only if occupied."""
    rig = armature(root)
    location = bpy.context.scene.cursor.location.copy()
    others = [other for other in models() if other != root]
    if others:
        graph = bpy.context.evaluated_depsgraph_get()
        offset = location - rig.matrix_world.translation
        box = [(a + d, b + d) for (a, b), d in zip(_bounds(root, graph), offset)]
        intervals = []
        for other in others:
            bounds = _bounds(other, graph)
            if bounds and all(a < high and low < b for (a, b), (low, high) in zip(box[1:], bounds[1:])):
                intervals.append(bounds[0])
        gap = .06 * (box[2][1] - box[2][0])
        left, right = box[0]
        shift = 0.
        for a, b in sorted(intervals):
            if left + shift < b and a < right + shift:
                shift = b + gap - left
        location.x += shift
    rig.location = location
    bpy.context.view_layer.update()


def is_selectable(role, root=None):
    collection = branch(role, root)
    return collection is not None and not collection.hide_select


def set_selectable(role, enabled, root=None):
    """Lock either set of surfaces independently of the rig and its helpers."""
    if role not in {"bones", "muscles"}:
        raise ValueError(role)
    root = root if root is not None else model()
    collection = branch(role, root)
    if not enabled:
        layer = bpy.context.view_layer
        active = layer.objects.active
        for obj in bpy.context.selected_objects:
            if obj.name in collection.objects:
                obj.select_set(False)
        # Keep the same model active when locking its selected surface.
        if active and active.name in collection.objects:
            rig = armature(root)
            if rig and rig.name in layer.objects and rig.visible_get(view_layer=layer):
                rig.select_set(True)
                layer.objects.active = rig
    collection.hide_select = not enabled


def _joints(rig):
    control = rig.data.collections.get("Control")
    if not control:
        return
    for bone in control.bones:
        pose = rig.pose.bones[bone.name]
        limit = pose.constraints.get("Joint limit")
        if limit and limit.type == "LIMIT_ROTATION":
            yield pose, limit


def limits_enabled(rig):
    return any(not limit.mute for _, limit in _joints(rig))


def set_limits(rig, enabled):
    """Match manual rotation and Auto IK. Preserve fixed axes and muscle constraints."""
    for pose, limit in _joints(rig):
        limit.mute = not enabled
        for axis in "xyz":
            if getattr(limit, "use_limit_" + axis) and not getattr(pose, "lock_ik_" + axis):
                setattr(pose, "use_ik_limit_" + axis, enabled)
