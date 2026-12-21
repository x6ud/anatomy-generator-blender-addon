"""Fit the separate carpal, tarsal and digit bones inside the joined sculpt chains."""

import numpy as np

from extremities import _HAND, _FOOT, _contact, _end, _joint
from legs import _landmarks


# Connected components of the sculpt's bone layer, ordered from thumb or
# great toe to fifth digit. Each is a single shell through the metapodial.
_DIGITS = {
    "l": ((71, 63, 38, 69, 62), (66, 84, 86, 75, 47)),
    "r": ((58, 81, 70, 73, 61), (67, 85, 87, 74, 83)),
}

# Fractions along the long axis of each fused shell at the joint ridges.
# Endpoints are just inside the articular base and terminal cap.
_SECTIONS = (
    ((.050, .482, .766, .981), (.035, .396, .666, .852, .985),
     (.035, .408, .673, .852, .985), (.035, .416, .683, .866, .985),
     (.035, .413, .668, .836, .985)),
    ((.046, .527, .781, .973), (.028, .550, .782, .895, .985),
     (.028, .539, .777, .895, .985), (.028, .554, .782, .895, .985),
     (.032, .597, .808, .906, .985)),
)


def _unit(x):
    return x / np.linalg.norm(x)


def _map(linear, start, target):
    matrix = np.eye(4)
    matrix[:3, :3] = linear
    matrix[:3, 3] = target - linear @ start
    return matrix


def _apply(matrix, point):
    return point @ matrix[:3, :3].T + matrix[:3, 3]


def _axis(points, direction):
    axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
    return axis if axis @ direction > 0 else -axis


def _swing(u, v):
    x, y, z = np.cross(u, v)
    skew = np.array(((0, -z, y), (z, 0, -x), (-y, x, 0)))
    return np.eye(3) + skew + skew @ skew / (1 + u @ v)


def _path(volumes, base, target, sections):
    # Use the same metacarpal and phalanx pivots as the skeleton builder.
    joints = [_joint(a, b) for a, b in zip(volumes, volumes[1:])]
    root = _contact(base, volumes[0]) if base is not None else _end(volumes[0], joints[0])
    path = np.vstack((root, joints, _end(volumes[-1], joints[-1])))
    axis = _axis(target, path[-1] - path[0])
    projection = target @ axis
    params = (projection - projection.min()) / np.ptp(projection)
    # Symmetric, weighted slabs keep each center on the local digit rather
    # than on a straight line between the base and tip.
    fit = []
    for fraction in sections:
        weights = np.exp(-.5 * ((params - fraction) / .026) ** 2)
        center = np.average(target, weights=weights, axis=0)
        fit.append(center + axis * (projection.min() + fraction * np.ptp(projection) - center @ axis))
    return path, np.array(fit)


def _fit_chain(ids, src, dst, transverse):
    # Conserve each shared joint exactly while allowing a distinct length
    # for every phalanx. Only swing the shaft, preserving local roll.
    result = {}
    for i, index in enumerate(ids):
        old = src[i + 1] - src[i]
        new = dst[i + 1] - dst[i]
        a = _unit(old)
        stretch = np.linalg.norm(new) / np.linalg.norm(old)
        width = .78 * transverse + .22 * stretch
        if i == 0:
            width = min(width, 1.1)
        scale = width * np.eye(3) + (stretch - width) * np.outer(a, a)
        result[index] = _map(_swing(a, _unit(new)) @ scale, src[i], dst[i])
    return result


def _tarsals(points, support, left, paths, anchor, tibia):
    # Talus, calcaneus, cuboid, navicular and the fused cuneiforms.
    src = ((148,), (150,), (157,), (160,), (156, 158, 159)) if left else (
        (147,), (149,), (152,), (155,), (151, 153, 154))
    dst = (43, 52, 54, 39, 76) if left else (60, 80, 55, 40, 77)
    origin = _landmarks(points[139 if left else 140], points[143 if left else 144],
                        points[src[0][0]], 1 if left else -1)[2]
    pairs = list(zip(src, dst, strict=True))
    # Fit the talus, heel and mid-foot together. A single affine fit across
    # the arch would shear the heel towards the short first metatarsal.
    groups = [np.concatenate([points[i] for i in ids]) for ids, _ in pairs]
    targets = [support[idx] for _, idx in pairs]
    n = len(groups)
    centers = [group.mean(0) for group in groups]
    system, values = [], []

    def row(k, point):
        local = np.zeros((n, 4))
        local[k, :3] = point - centers[k]
        local[k, 3] = 1.
        return local.ravel()

    def bind(x, y, weight=1.):
        system.append(weight * x)
        values.append(weight * y)

    # Weak priors on the size of each element and its center.
    for k, (src, dst) in enumerate(zip(groups, targets, strict=True)):
        scale = np.clip(np.ptp(dst, axis=0) / np.ptp(src, axis=0), .92, 1.20)
        prior = 1.06 * tibia if k == 0 else np.diag(scale)
        for d in np.eye(3) * (.093 if k == 0 else .044):
            bind(row(k, centers[k] + d) - row(k, centers[k]), prior @ d)
        bind(row(k, src.mean(0)), dst.mean(0), 2.)
    # Couple the talar dome, the ankle hinge, all metatarsal roots,
    # shared joint surfaces and the plantar heel in the same solve.
    talus, dome = groups[0], targets[0]
    bind(row(0, talus[talus[:, 2] > talus[:, 2].max() - .005].mean(0)),
         dome[dome[:, 2] > dome[:, 2].max() - .005].mean(0), 3.)
    bind(row(0, origin), anchor, 100.)
    for k, (_, p, q) in zip((4, 4, 4, 4, 2), paths, strict=True):
        bind(row(k, p[0]), q[0], 1.)
    for a, b in ((0, 1), (0, 3), (1, 2), (2, 4), (3, 4), (2, 3)):
        joint = _contact(groups[a], groups[b])
        bind(row(a, joint) - row(b, joint), np.zeros(3), 8.)
    heel, dst = groups[1], targets[1]
    bind(row(1, heel[heel[:, 2] < heel[:, 2].min() + .003].mean(0)),
         dst[dst[:, 2] < dst[:, 2].min() + .003].mean(0), 2.)
    solution = np.linalg.lstsq(np.array(system), values, rcond=None)[0].reshape(n, 4, 3)
    frames = {}
    for k, (indices, _) in enumerate(pairs):
        old, new = (origin, anchor) if k == 0 else (centers[k], solution[k, 3])
        matrix = _map(solution[k, :3].T, old, new)
        frames.update((i, matrix.copy()) for i in indices)
    return frames


def _carpals(points, support, left, paths, wrist, radius):
    origin = np.array((.215 if left else -.215, -.003, .816))
    start = 112 if left else 86
    ids = range(start, start + 7)
    # A common affine map preserves contact within the two carpal rows.
    # Estimate the change of hand posture using the radius as prior.
    center = np.concatenate([points[i] for i in ids]).mean(0)
    src = np.stack([a[0] for _, a, _ in paths] + [center]) - origin
    dst = np.stack([b[0] for _, _, b in paths] + [support[35 if left else 68].mean(0)]) - wrist
    weight = .085 ** 2
    gram = src.T @ src + weight * np.eye(3)
    linear = np.linalg.solve(gram, src.T @ dst + weight * radius.T).T
    frame = _map(linear, origin, wrist)
    return {i: frame.copy() for i in ids}


def fit(points, support, side, wrist, ankle, parents=None):
    """Return source-island transforms in metres with shared digit pivots."""
    left = side == "l"
    wrist, ankle = np.asarray(wrist), np.asarray(ankle)
    parents = parents or {}
    radius = np.asarray(parents.get(84 if left else 85, np.eye(4)))[:3, :3]
    tibia = np.asarray(parents.get(143 if left else 144, np.eye(4)))[:3, :3]
    result = {}
    for part, chains in enumerate((_HAND, _FOOT)):
        hand = part == 0
        offset = 0 if left else (26 if hand else 22)
        paths = []
        for j, (chain, target) in enumerate(zip(chains, _DIGITS[side][part], strict=True)):
            ids = [i - offset for i in chain]
            base = points[113 - offset] if hand and j == 0 else None
            src, dst = _path([points[i] for i in ids], base, support[target], _SECTIONS[part][j])
            paths.append((ids, src, dst))
        if hand:
            block = _carpals(points, support, left, paths, wrist, radius)
        else:
            block = _tarsals(points, support, left, paths, ankle, tibia)
        result.update(block)
        width = (1.28, 1.19, 1.18, 1.20, 1.18) if hand else (1.2, 1.12, 1.16, 1.2, 1.18)
        for j, (ids, src, dst) in enumerate(paths):
            if hand:
                root = 112 if left else 86
            else:
                root = (159, 156, 158, 158, 157)[j] - (0 if left else 5)
            dst[0] = _apply(block[root], src[0])
            chain = _fit_chain(ids, src, dst, width[j])
            if not hand:
                floor = support[_DIGITS[side][1][j]][:, 2].min()
                # Match the loaded toe's sole height while leaving its
                # metatarsal base in contact with the tarsus.
                for _ in range(3):
                    low = min(_apply(chain[i], points[i])[:, 2].min() for i in ids)
                    dst[1:, 2] += floor - low
                    chain = _fit_chain(ids, src, dst, width[j])
            result.update(chain)
    return result
