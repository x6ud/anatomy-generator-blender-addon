"""Register independent, partial sculpt surfaces in the original skeleton's coordinates."""

import numpy as np
from mathutils.bvhtree import BVHTree


def affine(linear, shift):
    out = np.eye(4)
    out[:3, :3] = linear
    out[:3, 3] = shift
    return out


def move(mat, points):
    return np.asarray(points) @ mat[:3, :3].T + mat[:3, 3]


def frame(y, x):
    y = y / np.linalg.norm(y)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    return np.stack([np.cross(y, z), y, z], axis=1)


def segment(a, b, c, d, width, reference, aim):
    """Map endpoints exactly, retaining independent roll and transverse scale."""
    before = frame(b - a, reference)
    after = frame(d - c, aim)
    along = np.linalg.norm(d - c) / np.linalg.norm(b - a)
    linear = (after * (width, along, width)) @ before.T
    return affine(linear, c - linear @ a)


def _solve(a, b, center):
    source = a.mean(0)
    target = b.mean(0)
    x, y = a - source, b - target
    if center:
        # Keep the sagittal plane in place for the skull, sternum and pelvis.
        source[0] = target[0] = 0
        x, y = a - source, b - target
        x = np.vstack((x, x * (-1, 1, 1)))
        y = np.vstack((y, y * (-1, 1, 1)))
    u, _, vt = np.linalg.svd(y.T @ x)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rotation = u @ vt
    scale = np.sum((x @ rotation.T) * y) / np.sum(x ** 2)
    linear = rotation * scale
    return affine(linear, target - linear @ source)


def _sample(geometry):
    vertices, faces = geometry
    tree = BVHTree.FromPolygons(vertices.tolist(), faces)
    samples = vertices[np.linspace(0, len(vertices) - 1, min(850, len(vertices)), dtype=int)]
    return samples, tree


def _match(points, tree):
    return np.array([tree.find_nearest(x)[0] for x in points])


def register(pairs, *, center=False, long_axis=False, iterations=32):
    """Bidirectional closest surfaces. Match each shaft only to its own partner."""
    source, target = [np.concatenate([p[i][0] for p in pairs]) for i in range(2)]
    a, b = [(s.max(0) + s.min(0)) / 2 for s in (source, target)]
    linear = np.eye(3)
    if long_axis:
        dirs = [np.linalg.eigh(np.cov(p.T))[1][:, -1] for p in (source, target)]
        u, v = dirs
        v *= np.sign(u @ v)
        # The offset from ulna to radius also fixes the neutral wrist roll.
        frames = [frame(d, pairs[1][i][0].mean(0) - pairs[0][i][0].mean(0))
                  for i, d in enumerate((u, v))]
        linear = frames[1] @ frames[0].T * (np.ptp(target @ v) / np.ptp(source @ u))
    mat = affine(linear, b - linear @ a)
    groups = [(_sample(p), _sample(q)) for p, q in pairs]
    for _ in range(iterations):
        inverse = np.linalg.inv(mat)
        orig, goal = [], []
        for (p, src), (q, dst) in groups:
            orig.extend((p, _match(move(inverse, q), src)))
            goal.extend((_match(move(mat, p), dst), q))
        x, y = np.concatenate(orig), np.concatenate(goal)
        errors = np.linalg.norm(move(mat, x) - y, axis=1)
        keep = errors <= np.quantile(errors, .95)
        new = _solve(x[keep], y[keep], center)
        if np.max(np.abs(new - mat)) < .00001:
            break
        mat = new
    return mat


def landmarks(geometry, sculpt):
    points, _, loops, sizes = geometry

    def pair(index, island):
        faces = np.split(loops[index], sizes[index].cumsum()[:-1])
        return (points[index], faces), sculpt[island]

    result = {0: register([pair(0, 3), pair(18, 31)], center=True),
              79: register([pair(79, 1)], center=True),
              138: register([pair(138, 0)], center=True)}
    for (cl, sc, ul, ra, ti, fi), (c, s, u, r, t, f) in (
            ((60, 61, 83, 84, 143, 146), (34, 79, 44, 50, 82, 65)),
            ((59, 62, 82, 85, 144, 145), (33, 78, 53, 49, 59, 51))):
        result[cl] = register([pair(cl, c)])
        result[sc] = register([pair(sc, s)])
        result[ul] = register([pair(ul, u), pair(ra, r)], long_axis=True)
        result[ti] = register([pair(ti, t), pair(fi, f)], long_axis=True)
    return result
