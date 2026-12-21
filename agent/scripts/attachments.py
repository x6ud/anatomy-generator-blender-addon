"""Local edits to the resting sculpture, after retopology and skeleton fitting.

Work in millimetres, mirrored into the positive X half for paired landmarks.
All changes are made to coordinates, preserving topology, face corners and UVs.
"""

import numpy as np
from mathutils.bvhtree import BVHTree

from surfaces import _array, _components


def _ramp(start, end, values):
    t = np.clip((values - start) / (end - start), 0., 1.)
    return t * t * (3 - 2 * t)


def _islands(mesh, mask):
    edges = _array(mesh.edges, "vertices", 2)
    edges = edges[mask[edges].all(axis=1)]
    indices = np.flatnonzero(mask)
    labels = _components(len(mask), edges)[indices]
    return [indices[labels == i] for i in np.unique(labels) if np.count_nonzero(labels == i) > 5]


def _spline(nodes):
    """Sample a cubic through the guide points and parameterize by distance."""
    points = np.asarray(nodes, dtype=float)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    t = np.r_[0., np.cumsum(steps)]
    tangent = np.gradient(points, t, axis=0)
    s = np.linspace(0., 1., 41)[None, :, None]
    a = 3 * s ** 2 - 2 * s ** 3
    curve = (points[:-1, None] * (1 - a) + points[1:, None] * a
             + (steps[:, None, None] * s * (1 - s)) *
             (tangent[:-1, None] * (1 - s) - tangent[1:, None] * s))
    curve = np.vstack((curve[:, :-1].reshape(-1, 3), points[-1]))
    t = np.r_[0., np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    return t / t[-1], curve, np.gradient(curve, t, axis=0)


def _unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def _sweep(vertices, before, after):
    """Carry the full tendon cross section along a new path without twisting."""
    ts, source, tan = _spline(before)
    tt, target, direction = _spline(after)
    delta = vertices[:, None] - source[None]
    nearest = np.argmin(np.sum(delta * delta, axis=2), axis=1)
    # Refine each sample to a continuous longitudinal coordinate.
    remainder = vertices - source[nearest]
    length = np.linalg.norm(np.diff(source, axis=0), axis=1).sum()
    t = np.clip(ts[nearest] + np.sum(remainder * tan[nearest], axis=1) / length, 0., 1.)

    def interp(knots, values):
        return np.column_stack([np.interp(t, knots, row) for row in values.T])

    a, b = _unit(interp(ts, tan)), _unit(interp(tt, direction))
    cross = np.cross(a, b)
    v = vertices - interp(ts, source)
    turn = np.cross(cross, v)
    offset = v + turn + np.cross(cross, turn) / (1 + np.sum(a * b, axis=1))[:, None]
    thickness = 1 - .19 * _ramp(.42, .72, t) * _ramp(1., .94, t)
    return interp(tt, target) + offset * thickness[:, None]


def _anchor(tree, point, inset):
    hit, normal, _, _ = tree.find_nearest(point)
    return np.asarray(hit) - inset * np.asarray(normal)


def _preserve(mesh, p, q):
    # Project stretched edges and flattened triangles back toward their
    # original proportions. Thin remeshed slivers need a signed area test.
    tri = _array(mesh.loop_triangles, "vertices", 3)
    tri = tri[np.any(np.linalg.norm(q - p, axis=1)[tri] > 1.e-6, axis=1)]
    if len(tri) == 0:
        return q
    a, b, c = p[tri].transpose(1, 0, 2)
    ref = np.cross(b - a, c - a)
    area = np.linalg.norm(ref, axis=1)
    normal = ref / np.maximum(area[:, None], 1.e-10)
    rest = np.linalg.norm(p[tri] - p[np.roll(tri, 1, axis=1)], axis=2)
    for step in range(42):
        f = q[tri]
        edges = f - np.roll(f, 1, axis=1)
        lengths = np.maximum(np.linalg.norm(edges, axis=2), 1.e-10)
        excess = np.clip(lengths, .74 * rest, 1.47 * rest) / lengths - 1
        a, b, c = f.transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        signed = (cross * normal).sum(axis=1)
        value = np.linalg.norm(cross, axis=1)
        wrong = signed < .13 * area
        error = np.where(wrong, .13 * area - signed, np.clip(value, .49 * area, 1.75 * area) - value)
        # Finish with inversion prevention only, without further stretching.
        if step >= 30:
            error[~wrong] = 0
            excess[:] = 0
        mask = (error != 0) | (np.abs(excess) > 1.e-6).any(axis=1)
        if not mask.any():
            break
        axis = np.where(wrong[:, None], normal, cross / np.maximum(value[:, None], 1.e-10))
        g = np.cross(np.roll(edges, -2, axis=1), axis[:, None])
        delta = -g * (error / np.maximum((g * g).sum(axis=(1, 2)), 1.e-10))[:, None, None]
        scale = .32 * edges * excess[:, :, None]
        change = delta + scale - np.roll(scale, -1, axis=1)
        rows = tri[mask].ravel()
        total = np.bincount(rows, minlength=len(p))
        for k in range(3):
            accum = np.bincount(rows, change[mask, :, k].ravel(), minlength=len(p))
            q[:, k] += .8 * accum / np.maximum(total, 1)
    return q


def _unfold(mesh, q):
    # A few source triangles fold back onto all three neighbours. Restore
    # the small interior fan without merging vertices or cutting UV seams.
    if len(mesh.polygons) != len(mesh.loop_triangles):
        return
    triangles = _array(mesh.loop_triangles, "vertices", 3)
    edge = _array(mesh.loops, "edge_index")
    if not np.all(np.bincount(edge) == 2):
        return
    a, b, c = q[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1.e-10)
    pairs = np.argsort(edge).reshape(-1, 2) // 3
    dots = np.sum(normals[pairs[:, 0]] * normals[pairs[:, 1]], axis=1)
    folded = np.bincount(pairs[dots < -.8].ravel(), minlength=len(triangles)) == 3
    if not folded.any():
        return
    edges = _array(mesh.edges, "vertices", 2)
    degree = np.bincount(edges.ravel())
    for tri in triangles[folded]:
        candidates = tri[degree[tri] <= 4]
        if len(candidates) != 1:
            continue
        v = candidates[0]
        ring = edges[(edges == v).any(axis=1)]
        q[v] = q[ring[ring != v]].mean(axis=0)


def _biceps(mesh, p, bone):
    # The long and short tendons are two branches of one connected muscle.
    # Split the mask along the mesh so a brush cannot cross the gap.
    x, y, z = p.T
    branches = _islands(mesh, z > 1320.)
    if len(branches) != 2:
        raise ValueError("Expected two branches on the proximal biceps")
    short, long = sorted(branches, key=lambda ids: x[ids].mean())
    scapula = bone("Scapula")
    out = p.copy()
    # Move only the deep border where it enters the humeral shaft.
    deep = _ramp(39, 66, y) * _ramp(1200, 1265, z) * _ramp(1355, 1315, z)
    out[:, 1] -= 8.5 * deep

    # The short head approaches the beak of the coracoid anteriorly.
    tip = _anchor(scapula, (133, 44, 1416), 1.35)
    delta = tip - (156.5, 36, 1411.8)
    out[short] += _ramp(1321, 1412, z[short, None]) * delta
    # The long head must exit the groove and turn over the humeral head
    # before reaching the superior rim of the glenoid.
    tip = _anchor(scapula, (146, 67, 1406), 2.6)
    swept = _sweep(p[long],
                   [(204, 55, 1320), (199, 55, 1344), (196, 53, 1371),
                    (194, 51, 1388), (190, 50, 1401), (182, 49, 1407),
                    (164, 49, 1410), (145, 52, 1419)],
                   [(204, 50, 1320), (199, 47, 1343), (193, 40, 1368),
                    (187, 32, 1383), (183, 28, 1394), (180, 33, 1406),
                    (173, 45, 1415), (161, 58, 1417), tip])
    out[long] += _ramp(1320, 1344, z[long, None]) * (swept - out[long])

    # Extend the distal taper past the radial head onto the medial shaft.
    end = _anchor(bone("Radius"), (279., 94., 1057.), 1.1)
    out += _ramp(1147, 1076, z[:, None]) * (end - (279., 94.5, 1075.1))
    return out


def _shoulder(name, p, bone):
    x, y, z = p.T
    if name == "Latissimus dorsi":
        # Only the insertion folds around the medial humerus.
        band = _ramp(1290, 1332, z) * _ramp(156, 181, x) * _ramp(102, 66, y)
        return p + band[:, None] * np.stack((5 - 3 * _ramp(1334, 1360, z),
                                           np.zeros_like(x), np.full_like(x, 2.)), axis=1)
    if name == "Deltoid":
        weight = _ramp(1390, 1431, z) * _ramp(117, 152, x) * _ramp(196, 162, x)
        return p + (weight * _ramp(92, 49, y))[:, None] * (-3.4, 6., -2.5)

    # Work from the contact band on the artist's partial scapula. Attenuate
    # the displacement through the thickness of the muscle toward the skin.
    guide = bone("Shoulder guide")
    proximity = np.array([guide.find_nearest(v)[3] for v in p])
    band = _ramp(25, 3, proximity) * _ramp(82, 111, y)
    # The three overlapping sheets share the same displacement at contact,
    # keeping their order where the lower border meets the lateral edge.
    low = _ramp(1345, 1302, z)
    lateral = _ramp(118, 163, x)
    shift = np.column_stack((-2.1 - 3.7 * low - lateral * (1.5 + _ramp(1335, 1365, z)),
                             -4.5 + 2.1 * low, -.9 + 2.9 * low))
    return p + band[:, None] * shift


def _arm(name, mesh, p, bone):
    x, y, z = p.T
    if name == "Biceps brachii":
        return _biceps(mesh, p, bone)
    if name == "Brachialis":
        return p + _ramp(1130, 1081, z[:, None]) * (0., -6., -1.)
    # The medial fork of the triceps originates on the blade, while the
    # outer fork follows the humerus. Keep the two origins independent.
    out = p.copy()
    forks = sorted(_islands(mesh, z > 1330.), key=lambda ids: x[ids].mean())
    for ids, shift in zip(forks, ((-8., -10., -2.), (0., -5., 1.)), strict=True):
        out[ids] += _ramp(1330, 1382, z[ids, None]) * shift
    tip = _ramp(1120, 1086, z)
    out[:, 1] += tip * (2. + 6. * _ramp(148, 134, y))
    out[:, 2] += tip * 5.
    return out


_EXTENSORS = {"Extensor digiti minimi": -3.5, "Extensor carpi ulnaris": -2.7,
              "Extensor digitorum": -6.8}
_FLEXORS = {"Palmaris longus", "Flexor carpi radialis", "Pronator teres"}


def _forearm(name, mesh, p):
    _, y, z = p.T
    out = p.copy()
    if name in _FLEXORS:
        out += _ramp(1050, 1098, z[:, None]) * (-10., -10., -5.)
    if name in _EXTENSORS:
        out[:, 0] += _ramp(1060, 1104, z) * _EXTENSORS[name]
    if name == "Extensor digitorum":
        # Split below the carpus, in the order index through little finger.
        paths = sorted(_islands(mesh, z < 810.), key=lambda ids: y[ids].mean())
        out += _ramp(874, 837, z[:, None]) * (-1., 1., 0.)
        pull = ((-1.4, 2.6), (-2., .4), (-3.3, .7), (-3.8, 1.6))
        for digit, (ids, shift) in enumerate(zip(paths, pull, strict=True)):
            along = z[ids, None]
            tip = (0., 1.7) if digit == 0 else (0., 0.)
            target = tip + _ramp(690, 745, along) * (np.array(shift) - tip)
            if digit == 0:
                target[:, 0] -= 3.5 * _ramp(750, 794, z[ids])
            out[ids, :2] += _ramp(810, 785, along) * (target - (-1., 1.))
    if name == "Extensor carpi radialis longus":
        out += _ramp(856, 808, z[:, None]) * (-4., 4., -1.5)
    if name == "Extensor indicis":
        w = _ramp(850, 794, z)
        out[:, 0] -= w * (4. * _ramp(730, 797, z))
        out[:, 1] += w * (3.1 + .9 * _ramp(710, 750, z))
    if "pollicis" in name:
        w = _ramp(850, 800, z[:, None])
        out += w * ((1., 1., 0.) + _ramp(777, 807, z[:, None]) * (-1., 3., -1.5))
    return out


def _leg(name, mesh, p, side):
    x, y, z = p.T
    if name == "Rectus femoris":
        shift = (-3., 1., 0.) if side == "L" else (-5., 3., 0.)
        return p + _ramp(445, 404, z[:, None]) * shift
    if name == "Gracilis":
        return p + _ramp(484, 453, z[:, None]) * (1.15, .55, 0.) if side == "L" else p.copy()
    if name == "Tibialis anterior":
        # Follow the medial cuneiform and then turn toward the first
        # metatarsal. Hold the proximal side of the retinaculum fixed.
        w = _ramp(82, 42, z[:, None])
        return p + w * ((4., 0., 2.) + _ramp(20, -13, y[:, None]) * (0., 3., 9.))
    paths = sorted(_islands(mesh, y < -70.), key=lambda ids: x[ids].mean())
    out = p.copy()
    offsets = ((-1., 1., -2.), (-1., 3., -3.), (0., 1., -4.), (-1., 3., -4.))
    for ids, shift in zip(paths, offsets, strict=True):
        s = y[ids] - y[ids].min()
        out[ids] += _ramp(min(24., s.max()), 6., s[:, None]) * shift
    return out


_SHOULDER = {"Teres major", "Teres minor", "Infraspinatus", "Deltoid", "Latissimus dorsi"}
_ARM = {"Biceps brachii", "Brachialis", "Triceps brachii"}
_HAND = _FLEXORS | _EXTENSORS.keys() | {"Extensor carpi radialis longus", "Extensor indicis",
                                        "Abductor pollicis longus", "Extensor pollicis brevis",
                                        "Extensor pollicis longus"}
_LEG = {"Rectus femoris", "Gracilis", "Tibialis anterior", "Extensor digitorum longus"}


def apply(parts, bones):
    """Sculpt only the individual surfaces, leaving the fitted rig unchanged."""
    surfaces = {obj.name: obj.data for obj in bones}
    for obj in parts:
        if obj.get("subtool") == 0 and obj["anatomy"] == "Scapula":
            surfaces["Shoulder guide." + obj["side"]] = obj.data

    edited = _SHOULDER | _ARM | _HAND | _LEG
    trees = {}
    for obj in parts:
        name = obj["anatomy"]
        if obj["role"] != "muscle" or name not in edited:
            continue
        side = obj["side"]
        mirror = np.array((1. if side == "L" else -1., 1., 1.))
        mesh = obj.data

        def bone(label):
            key = label + "." + side
            if key not in trees:
                target = surfaces[key]
                co = _array(target.vertices, "co", 3, np.float32) * (1000 * mirror)
                tris = _array(target.loop_triangles, "vertices", 3)
                if side == "R":
                    tris = tris[:, ::-1]
                trees[key] = BVHTree.FromPolygons(co.tolist(), tris.tolist(), all_triangles=True)
            return trees[key]

        points = _array(mesh.vertices, "co", 3, np.float32)
        p = points * (1000 * mirror)
        if name in _SHOULDER:
            q = _shoulder(name, p, bone)
        elif name in _ARM:
            q = _arm(name, mesh, p, bone)
        elif name in _HAND:
            q = _forearm(name, mesh, p)
        else:
            q = _leg(name, mesh, p, side)
        if np.array_equal(p, q):
            continue
        q = _preserve(mesh, p, q)
        _unfold(mesh, q)
        mesh.vertices.foreach_set("co", (q * (.001 * mirror)).astype(np.float32).ravel())
        mesh.update()
        obj["attachment_fit"] = True
