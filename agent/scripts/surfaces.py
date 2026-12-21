"""Read the author's complete skeleton and retain its original connected surfaces."""

from pathlib import Path

import bpy
import numpy as np

BUILDER = Path(__file__).resolve().parents[1]
DATA = BUILDER / "data"
SOURCE = BUILDER / "output" / "ecorche.blend"
SKELETON = "SubTool-0-3517926"
HEIGHT = 1.75


def _array(items, key, count=1, dtype=np.int32):
    values = np.empty(len(items) * count, dtype)
    items.foreach_get(key, values)
    return values.reshape(len(items), count) if count > 1 else values


def _components(n, edges):
    """Number islands by their first vertex, irrespective of edge order."""
    root = np.arange(n, dtype=np.int32)
    while True:
        a, b = root[edges[:, 0]], root[edges[:, 1]]
        if np.array_equal(a, b):
            break
        np.minimum.at(root, np.maximum(a, b), np.minimum(a, b))
        while not np.array_equal(root, root[root]):
            root = root[root]
    return np.unique(root, return_inverse=True)[1].reshape(-1)


def read_skeleton():
    with bpy.data.libraries.load(str(SOURCE), link=False) as (source, target):
        if SKELETON not in source.objects:
            raise ValueError("Missing skeleton in " + str(SOURCE))
        target.objects = [SKELETON]
    obj = target.objects[0]
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    mesh = obj.data
    transform = np.asarray(obj.matrix_world)
    points = _array(mesh.vertices, "co", 3, np.float32) @ transform[:3, :3].T + transform[:3, 3]
    points[:, 2] -= points[:, 2].min()
    points *= HEIGHT / points[:, 2].max()
    edges = _array(mesh.edges, "vertices", 2)
    faces = _array(mesh.loops, "vertex_index")
    starts = _array(mesh.polygons, "loop_start")
    parts = _components(len(points), edges)
    if (len(points), len(starts), parts.max() + 1) != (200900, 378571, 205):
        raise ValueError("Skeleton topology changed. Check the anatomical island map.")
    counts = np.bincount(parts)
    indices = np.split(np.argsort(parts, kind="stable"), counts.cumsum()[:-1])
    local = np.empty(len(points), dtype=np.int32)
    for group in indices:
        local[group] = np.arange(len(group))
    sizes = np.diff(np.append(starts, len(faces)))
    result = []
    for items, labels in ((local[edges], parts[edges[:, 0]]),
                          (local[faces], parts[faces]), (sizes, parts[faces[starts]])):
        rows = items[np.argsort(labels, kind="stable")]
        result.append(np.split(rows, np.bincount(labels).cumsum()[:-1]))
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
    return [points[i] for i in indices], *result
