"""Compare signed contact distances at the original strap crossings."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from verify import _clear, _points, _update, check_self_intersection


def _distance(points, surface, graph):
    tree = BVHTree.FromObject(surface, graph)
    out = np.empty(len(points))
    for i, point in enumerate(points):
        nearest, normal, _, distance = tree.find_nearest(point)
        out[i] = np.copysign(distance, (point - np.asarray(nearest)) @ normal)
    return out


def check_neck_layers(rig, parts):
    """Allow tangential glide, but not a change of layer through the throat."""
    _clear()
    graph = bpy.context.evaluated_depsgraph_get()
    bones = rig.pose.bones
    muscles = {(o["anatomy"], o["side"]): o for o in parts}
    contacts = []
    for side in ("L", "R"):
        for outer, inner, tolerance in (
                ("Sternocleidomastoid sternal", "Sternocleidomastoid clavicular", .0046),
                ("Sternohyoid", "Deep infrahyoid", .0015),
                ("Omohyoid", "Deep infrahyoid", .0025),
                ("Scalene group", "Lateral neck", .0025)):
            a, b = muscles[outer, side], muscles[inner, side]
            rest = _distance(_points(a), b, graph)
            ids = np.flatnonzero(abs(rest) <= .005)
            assert len(ids) > 100, (side, outer, inner, len(ids))
            contacts.append((a, b, ids, rest[ids], tolerance))
    layers = {o for pair in contacts for o in pair[:2]}
    for neck, head, jaw in (
            ((0, 35, 0), (0, 32, 0), 0),
            ((0, -45, 0), (0, -45, 0), 0),
            ((0, 0, 25), (0, 0, 16), 0),
            ((-30, 0, 0), (-25, 0, 0), 0),
            ((-23, -22, 0), (-15, -25, -8), 18)):
        bones["Neck1"].rotation_euler = np.deg2rad(neck)
        bones["Head"].rotation_euler = np.deg2rad(head)
        bones["Mandible"].rotation_euler.x = np.deg2rad(jaw)
        _update()
        for obj in layers:
            check_self_intersection(obj.evaluated_get(graph).data)
        for a, b, ids, rest, limit in contacts:
            p = _points(a.evaluated_get(graph))[ids]
            drift = np.percentile(abs(_distance(p, b, graph) - rest), 90)
            assert drift < limit, (a.name, b.name, neck, head, drift)
    _clear()
    print("Neck: sternocleidomastoid slips, infrahyoid straps and lateral contact")
