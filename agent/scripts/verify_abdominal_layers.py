"""Check exposed abdominal skin separately from its buried attachments."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from bind import positions
from surfaces import _array


def check(rig, parts):
    """Flex each spinal control in isolation to reveal lower cartilage tips."""
    graph = bpy.context.evaluated_depsgraph_get()
    bones = rig.pose.bones
    obliques = {o["side"]: o for o in parts if o["anatomy"] == "External oblique"}
    for side, sign in (("L", 1.), ("R", -1.)):
        obj = obliques[side]
        arch = bpy.data.objects["Costal arch 06-10." + side]
        x, y, z = positions(obj).T
        n = _array(obj.data.vertices, "normal", 3, np.float32)
        # Follow the same outward-facing quads after bending. Testing
        # the entire shell would include deep interfaces at the rib bed.
        outer = (abs(x) > 60.) & (y < 31.) & (z > 1000.) & (z < 1160.)
        outer &= n[:, 0] * x + n[:, 1] * (y - 12.) > 45.
        faces = {f.index for f in obj.data.polygons if all(outer[i] for i in f.vertices)}
        assert len(faces) > 500, (obj.name, len(faces))
        for name, angles in (("LowerBack", (0., 0., -30. * sign)), ("Spine", (-30., 0., 0.)),
                             ("Spine1", (0., 30. * sign, 0.)), ("Spine1", (-22., 0., 0.))):
            control = bones[name]
            before = control.rotation_euler.copy()
            try:
                control.rotation_euler = np.deg2rad(angles)
                graph.update()
                wall = BVHTree.FromObject(obj, graph)
                cage = BVHTree.FromObject(arch, graph)
                visible = {i for i, _ in wall.overlap(cage) if i in faces}
                assert not visible, (obj.name, name, angles, len(visible))
            finally:
                control.rotation_euler = before
                graph.update()
    print("Abdominal wall: exposed costal margins on individual spinal bends")
