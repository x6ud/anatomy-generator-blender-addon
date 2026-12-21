"""Build-time deformation fitting shared by the shoulder and axillary sheets."""

import bpy
import numpy as np

from skin_keys import key
from surfaces import _array


def posed_frame(obj, p, rig, rotations):
    """Return posed vertices and the local skinning map, then restore the rig.

    At fixed bone transforms each vertex of the Armature modifier has an
    affine response to its input, including dual-quaternion skinning and
    stretch. Measure its columns with simultaneous 1 mm basis offsets.
    Call before installing modifiers that mix neighbouring vertices.
    """
    controls = [(rig.pose.bones[name], np.deg2rad(angles)) for name, angles in rotations.items()]
    rest = [bone.rotation_euler.copy() for bone, _ in controls]
    graph = bpy.context.evaluated_depsgraph_get()
    sample = key(obj, "Sample skinning frame", p)
    sample.value = 1.

    def evaluate(points):
        sample.data.foreach_set("co", (.001 * points).astype(np.float32).ravel())
        obj.data.shape_keys.update_tag()
        graph.update()
        vertices = obj.evaluated_get(graph).data.vertices
        return _array(vertices, "co", 3, np.float32).astype(float) * 1000.

    try:
        for bone, angles in controls:
            bone.rotation_euler = angles
        posed = evaluate(p)
        frame = np.stack([evaluate(p + axis) - posed for axis in np.eye(3)], axis=2)
        return posed, np.linalg.inv(frame)
    finally:
        obj.shape_key_remove(sample)
        for (bone, _), angles in zip(controls, rest, strict=True):
            bone.rotation_euler = angles
        graph.update()


def diffuse(mesh, points, steps):
    """Diffuse on the sculpt topology so near-touching layers stay independent."""
    edges = _array(mesh.edges, "vertices", 2)
    i, j = np.vstack((edges, edges[:, ::-1])).T
    counts = np.bincount(i)[:, None]
    y = points.copy()
    for _ in range(steps):
        adjacent = np.column_stack([np.bincount(i, col[j]) for col in y.T])
        y += .6 * (adjacent / counts - y)
    return y


def relax_surface(mesh, points, steps, thickness):
    """Restore thickness along the relaxed surface normal, clear of creases."""
    smooth = diffuse(mesh, points, steps)
    return smooth + thickness * surface_normals(mesh, smooth)


def surface_normals(mesh, smooth):
    """Area-weighted outward normals, also for mirrored shoulder frames."""
    triangles = _array(mesh.loop_triangles, "vertices", 3)
    a, b, c = smooth[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    winding = np.sign(np.sum(normals * a))
    normal = np.column_stack([sum(np.bincount(ids, col) for ids in triangles.T) for col in normals.T])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(.001)
    return winding * normal
