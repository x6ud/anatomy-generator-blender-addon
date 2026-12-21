"""Check deep contacts between rotating tendon layers in both forearms."""

from math import radians

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from surfaces import _array


# Pairs that should not trade places as the radius turns. The adjacent
# flexor bellies already overlap substantially in the resting sculpt.
_PAIRS = (
    ("Brachioradialis", "Extensor carpi radialis brevis", .03),
    ("Extensor carpi radialis longus", "Extensor digitorum", .03),
    ("Pronator teres", "Flexor carpi ulnaris", .04),
    ("Palmaris longus", "Pronator teres", .03),
    ("Palmaris longus", "Flexor carpi radialis", .15),
    ("Abductor pollicis longus", "Extensor carpi ulnaris", .03),
    ("Abductor pollicis longus", "Flexor carpi ulnaris", .03),
)


def _samples(mesh, ulna):
    """Area-stratified triangle centres, excluding the two joint folds."""
    points = _array(mesh.vertices, "co", 3, np.float32)
    faces = points[_array(mesh.loop_triangles, "vertices", 3)]
    centers = faces.mean(axis=1)
    along = (centers - np.asarray(ulna.head)) @ np.asarray(ulna.matrix.col[1].xyz)
    shaft = (along > .21 * ulna.length) & (along < .89 * ulna.length)
    a, b, c = faces[shaft].transpose(1, 0, 2)
    area = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    sites = area[-1] * (np.arange(256) + .5) / 256
    return centers[shaft][np.searchsorted(area, sites)]


def check(rig, parts):
    graph = bpy.context.evaluated_depsgraph_get()
    for prefix, side, sign in (("Left", "l", 1.), ("Right", "r", -1.)):
        muscles = {o["anatomy"]: o for o in parts if o["side"] == side.upper()}
        control = rig.pose.bones[prefix + "ForeArm"]
        ulna = rig.pose.bones["Ulna." + side]
        original = control.rotation_euler.copy()
        try:
            for twist, flex in ((45, -72), (-45, -72), (90, -105), (-90, -105)):
                control.rotation_euler = (0., radians(sign * twist), radians(sign * flex))
                graph.update()
                samples, surfaces = {}, {}
                for source, target, limit in _PAIRS:
                    if source not in samples:
                        samples[source] = _samples(muscles[source].evaluated_get(graph).data, ulna)
                    if target not in surfaces:
                        surfaces[target] = BVHTree.FromObject(muscles[target], graph)
                    tree = surfaces[target]
                    inside = 0
                    for p in samples[source]:
                        q, normal, _, _ = tree.find_nearest(p)
                        inside += (np.asarray(q) - p) @ normal > .0025
                    ratio = inside / len(samples[source])
                    assert ratio < limit, (side, twist, flex, source, target, ratio)
        finally:
            control.rotation_euler = original
            graph.update()
    print("Both forearms: tendon layers through intermediate and full rotation")
