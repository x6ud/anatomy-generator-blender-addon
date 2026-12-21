"""Construct independent pose controls and mesh bones in a single armature."""

import math
from collections import defaultdict

import bpy
import numpy as np
from mathutils import Vector


class Rig:
    def __init__(self, geometry):
        self.points, self.edges, self.loops, self.sizes = geometry
        self.weights = defaultdict(dict)
        self.rib_numbers = {}
        self.settings = {}
        self.callbacks = []
        self.objects = {}
        self.root = bpy.data.collections.new("Ecorche")
        bpy.context.scene.collection.children.link(self.root)
        data = bpy.data.armatures.new("Ecorche Rig")
        self.rig = bpy.data.objects.new(data.name, data)
        self.root.objects.link(self.rig)
        self.rig.show_in_front = True
        data.display_type = "WIRE"
        data.show_bone_custom_shapes = True
        bpy.context.view_layer.objects.active = self.rig
        self.rig.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        self.edit = data.edit_bones

    def bone(self, name, head, tail, parent=None, *, control=False, deform=True,
             connect=False, x_axis=None, z_axis=None, limits=None, order="XYZ"):
        if name in self.edit:
            raise ValueError("Duplicate bone " + name)
        bone = self.edit.new(name)
        bone.head, bone.tail = Vector(head), Vector(tail)
        if parent:
            bone.parent = self.edit[parent]
            if connect:
                if (bone.head - bone.parent.tail).length > 1.e-5:
                    raise ValueError("Disconnected pivot " + name)
                bone.use_connect = True
        if bone.length < 1.e-5:
            raise ValueError("Invalid bone " + name)
        if x_axis is not None:
            z_axis = Vector(x_axis).cross(bone.tail - bone.head)
        if z_axis is not None:
            bone.align_roll(Vector(z_axis))
        bone.use_deform = deform and not control
        bone.bbone_x = bone.bbone_z = max(.0018, min(.007, bone.length * .054))
        bone.inherit_scale = "NONE"
        self.settings[name] = control, limits, order
        return bone

    def bind(self, index, bone, weights=None):
        self.weights[index][bone] = 1.0 if weights is None else weights

    def after(self, callback):
        self.callbacks.append(callback)

    def finish(self):
        bpy.ops.object.mode_set(mode="OBJECT")
        rig = self.rig
        control = rig.data.collections.new("Control")
        deform = rig.data.collections.new("Deform")
        for name, (visible, limits, order) in self.settings.items():
            pose = rig.pose.bones[name]
            bone = pose.bone
            (control if visible else deform).assign(bone)
            pose.rotation_mode = order
            # Connected heads cannot translate, but Auto IK requires the
            # channels to be unlocked. Offset joints must keep their pivot.
            fixed = bone.parent is not None and not bone.use_connect
            pose.lock_location = (fixed,) * 3
            if limits is not None:
                limit = pose.constraints.new("LIMIT_ROTATION")
                limit.name = "Joint limit"
                limit.owner_space = "LOCAL"
                limit.euler_order = order
                limit.use_transform_limit = True
                for axis, bounds in zip("xyz", limits, strict=True):
                    if bounds is None:
                        continue
                    low, high = map(math.radians, bounds)
                    setattr(limit, "use_limit_" + axis, True)
                    setattr(limit, "min_" + axis, low)
                    setattr(limit, "max_" + axis, high)
                    if low == high:
                        pose.lock_rotation["xyz".index(axis)] = True
                        setattr(pose, "lock_ik_" + axis, True)
                    elif visible:
                        setattr(pose, "use_ik_limit_" + axis, True)
                        setattr(pose, "ik_min_" + axis, low)
                        setattr(pose, "ik_max_" + axis, high)
        deform.is_visible = False
        rig.data.collections.active = control
        # End the spinal solve at the pelvis so head drags leave both feet
        # planted. The root remains free for manual translation and rotation.
        hips = rig.pose.bones["Hips"]
        hips.lock_ik_x = hips.lock_ik_y = hips.lock_ik_z = True
        for callback in self.callbacks:
            callback(rig)
        bpy.context.view_layer.update()
        self._surfaces()
        bpy.context.view_layer.update()
        return rig

    def _surfaces(self):
        for index, values in sorted(self.weights.items()):
            n = len(self.points[index])
            matrix = np.column_stack([np.broadcast_to(w, (n,)) for w in values.values()])
            total = matrix.sum(axis=1)
            if np.min(total) < 1.e-6 or np.min(matrix) < -1.e-6 or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid weights on part {index}")
            matrix = matrix / total[:, None]
            self._surface(index, list(values), matrix)

    def _surface(self, index, names, matrix):
        sizes = self.sizes[index]
        corners = self.loops[index]
        vertices = self.points[index]
        name = f"Part {index:03d}"
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(vertices))
        mesh.vertices.foreach_set("co", vertices.astype(np.float32).ravel())
        mesh.loops.add(len(corners))
        mesh.loops.foreach_set("vertex_index", corners.astype(np.int32))
        mesh.polygons.add(len(sizes))
        mesh.polygons.foreach_set("loop_start", (sizes.cumsum() - sizes).astype(np.int32))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(sizes), dtype=bool))
        mesh.update(calc_edges=True)
        if index in self.rib_numbers:
            # The costal arch is a single smooth manifold. The per-vertex
            # label is for selecting a rib, never a cut through cartilage.
            rib = mesh.attributes.new("rib_number", "INT", "POINT")
            rib.data.foreach_set("value", self.rib_numbers[index].astype(np.int32))
        obj = bpy.data.objects.new(name, mesh)
        self.root.objects.link(obj)
        obj["source_island"] = index
        obj.parent = self.rig
        self.objects[index, None] = obj
        for col, bone in enumerate(names):
            if not self.rig.data.bones[bone].use_deform:
                raise ValueError("Bound to control or helper " + bone)
            w = matrix[:, col]
            if w.max() <= 0:
                continue
            group = obj.vertex_groups.new(name=bone)
            full = np.flatnonzero(w == 1)
            if len(full):
                group.add(full.tolist(), 1, "REPLACE")
            for i in np.flatnonzero((w > 0) & (w < 1)):
                group.add([int(i)], float(w[i]), "REPLACE")
        mod = obj.modifiers.new("Skeleton", "ARMATURE")
        mod.object = self.rig
