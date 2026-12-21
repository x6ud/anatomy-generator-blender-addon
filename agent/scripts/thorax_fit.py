"""Fit the rib cage and the deep surfaces of serratus and latissimus at rest."""

import numpy as np
from mathutils.bvhtree import BVHTree

from attachments import _ramp, _spline, _unit
from surfaces import _array


# Corrections to the registered sculpture in cylindrical sections, in mm.
# The first column starts at -75 degrees and the last at 75. The origin
# is on the midline, 25 mm behind the scene origin. Retain the posterior
# heads and the anterolateral attachment sites while redistributing the
# slope towards the costal cartilage as in the Z-Anatomy side profile.
_DROP = np.array([
    (0,  0,   1,   6,  10,   7,   3,   1,   0,  0, 0),
    (0,  1,   5,  10,  11,   6,   3,   1,   0,  0, 0),
    (0,  1,   9,  19,  17,  12,   7,   4,   1,  0, 0),
    (0,  4,  14,  23,  20,  15,  10,   6,   1,  0, 0),
    (0,  9,  27,  36,  32,  25,  18,  13,   6,  1, 0),
    (0, 16,  32,  48,  44,  35,  26,  20,  11,  4, 0),
    (0, 23,  47,  63,  63,  50,  39,  31,  19,  7, 0),
    (0, 31,  59,  83,  85,  69,  54,  40,  25, 10, 0),
    (0, 44,  73,  93, 103,  88,  68,  48,  30, 12, 0),
    (0, 47,  81,  99, 104,  92,  76,  58,  36, 13, 0),
])
_FLARE = np.array([
    (0,  0,  2,  9,  9,  7,  5,  3,  0,  0, 0),
    (0,  3,  9, 14, 11,  8,  7,  4,  0,  0, 0),
    (0,  4, 13, 22, 15,  9,  8,  5,  2,  0, 0),
    (0,  8, 18, 23, 14,  7,  6,  5,  3,  0, 0),
    (0,  6, 17, 23, 10,  5,  6,  7,  5,  1, 0),
    (0,  2, 10, 14,  8,  5,  9,  9,  5,  1, 0),
    (0,  4,  8,  9,  6,  5, 11, 11,  6,  1, 0),
    (0,  2,  4,  2, -2,  0,  8, 11,  6,  1, 0),
    (0,  2,  0, -2, -5,  0,  6, 11,  7,  1, 0),
    (0,  1,  0,  0, -1,  1,  4,  5,  4,  1, 0),
])


def _curve(table, angle):
    # A uniform cubic B-spline keeps the tangents smooth between stations.
    t = np.clip(angle / 15. + 5., 0., 10.)
    i = t.astype(int)
    f = t - i
    a, b, c, d = (table[np.clip(i + k, 0, 10)] for k in (-1, 0, 1, 2))
    return (a * (1. - f)**3 + b * (4. - 6. * f**2 + 3. * f**3)
            + c * (1. + 3. * f + 3. * f**2 - 3. * f**3) + d * f**3) / 6.


# Pairs of source and fitted shaft centerlines in millimetres. The
# posterior sweep follows the slopes and section profiles of the standing
# Z-Anatomy ribs, registered at the sculpt's costovertebral joints.
_LOWER = {
    10: (
        ((20, 90, 1268), (32, 96, 1271), (44, 99, 1270), (60, 102, 1264),
         (75, 101, 1258), (92, 90, 1251), (109, 71, 1241), (120, 42, 1229)),
        ((22, 75, 1269), (32, 91.7, 1268), (44, 99, 1260), (60, 105, 1242),
         (75, 104, 1228), (94, 95, 1207), (110, 79, 1182), (122, 42, 1144)),
    ),
    11: (
        ((20, 80, 1245), (34, 83, 1244), (54, 88, 1239), (70, 91, 1233),
         (90, 82, 1225), (111, 58, 1211), (121, 26, 1196), (121, -10, 1186)),
        ((23, 60, 1245), (34, 74, 1239), (51, 87, 1224), (66, 91, 1208),
         (83, 84, 1183), (101, 66, 1153), (114, 42, 1127), (115, 10, 1105)),
    ),
    12: (
        ((20, 69, 1214), (32, 72, 1212), (47, 76, 1206), (58, 76, 1200),
         (70, 71, 1192), (83, 56, 1181), (88, 36, 1169), (89, 13, 1161)),
        ((24, 47, 1214), (31, 57, 1207), (43, 68, 1192), (54, 75, 1179),
         (64, 76, 1166), (74, 66, 1149), (82, 53, 1131), (84, 37, 1111)),
    ),
}


def _lower_shaft(points, base, number):
    """Carry full sections around the bend without shearing the rib neck."""
    before, after = _LOWER[number]
    ts, source, tangent = _spline(before)
    tt, target, _ = _spline(after)
    q = points.copy()
    q[:, 0] = np.abs(q[:, 0])
    k = np.argmin(np.sum((q[:, None] - source)**2, axis=2), axis=1)
    length = np.linalg.norm(np.diff(source, axis=0), axis=1).sum()
    t = np.clip(ts[k] + np.sum((q - source[k]) * tangent[k], axis=1) / length, 0., 1.)

    def frame(knots, centers):
        def sample(u):
            return np.column_stack([np.interp(u, knots, col) for col in centers.T])

        # Centered secants keep sections stable across the short neck.
        axis = _unit(sample(t + .045) - sample(t - .045))
        side = _unit(np.cross([0., 0., 1.], axis))
        return sample(t), np.stack([axis, side, np.cross(axis, side)], axis=1)

    a, basis = frame(ts, source)
    b, axes = frame(tt, target)
    local = np.einsum("ijk,ik->ij", basis, q - a)
    neck = np.array([(1.12, 1.34), (1.16, 1.35), (1.48, 1.62)])[number - 10]
    shaft = np.array([(1.14, 1.52), (1.14, 1.53), (1.20, 1.51)])[number - 10]
    scale = neck + _ramp(.10, .44, t)[:, None] * (shaft - neck)
    local[:, 1:] *= 1.16 + _ramp(.01, .095, t)[:, None] * (scale - 1.16)
    out = b + np.einsum("ij,ijk->ik", local, axes)
    out[:, 0] *= np.sign(points[:, 0])

    # Rib ten shares its anterior cartilage with the arch. Only its
    # posterior section follows the new centerline.
    if number != 10:
        return out
    w = _ramp(15., 38., np.degrees(np.arctan2(q[:, 1] - 25., q[:, 0])))
    return base + w[:, None] * (out - base)


def _fit(points, number, edges=None):
    if number >= 11:
        return _lower_shaft(points, points, number)
    x, y, z = points.T
    theta = np.arctan2(y - 25., np.abs(x))
    angle = np.degrees(theta)
    rho = np.hypot(x, y - 25.)
    drop = _curve(_DROP[number - 1], angle)
    flare = _curve(_FLARE[number - 1], angle)
    side = _ramp(22., 55., np.abs(x))
    if edges is not None:
        # Section scale relative to the slender shafts in the source.
        width = (2.38, 1.55, 1.30, 1.01, 1., 1.08, 1.16, 1.12, 1.18, 1.28)
        height = (1.82, 1.77, 1.68, 1.49, 1.49, 1.57, 1.79, 1.84, 1.99, 2.30)
        center_r, center_z = _axis(angle, rho, z, edges)
        section = _ramp(62., 31., angle) * _ramp(-55., -22. if number < 4 else -6., angle)
        flare += section * (width[number - 1] - 1.) * (rho - center_r)
        drop -= section * (height[number - 1] - 1.) * (z - center_z)

    if 6 <= number <= 10:
        # One continuous deformation across the shared cartilage. The
        # narrow anterior bridges must not acquire per-rib offsets.
        weight = _ramp(-16., -36., angle)
        slope = _curve(np.array([.02, .51, .62, .69, .66, .64, 0, 0, 0, 0, 0]), angle)
        pivot = _curve(np.array([1263., 1240., 1240., 1258., 1277., 1295.] + [1300.] * 5), angle)
        delta = _curve(np.array([0., 19., 47., 64., 73., 71., 55., 40., 22., 5., 0.]), angle)
        arch = delta + slope * (pivot - z)
        bend = _curve(np.array([0., 3., 6., 5., 3., 1., 0., 0., 0., 0., 0.]), angle)
        bend += .09 * (z - pivot)
        drop += weight * (arch - drop)
        flare += weight * (bend - flare)

    # Keep clearance for the blade of the scapula.
    blade = (0., 1., 1.10, 1.05, .83, .58, .15, 0., 0., 0.)[number - 1]
    dy = -15. * blade * np.exp(-((angle - 49.) / 22.) ** 2)
    dx = np.sign(x) * np.cos(theta) * flare
    p = points + side[:, None] * np.column_stack([dx, np.sin(theta) * flare + dy, -drop])
    if 6 <= number <= 10:
        # Broaden the infracostal rim along the medial edge. Return
        # to the original wall before reaching the lateral slips.
        x, y, z = p.T
        span = np.abs(x)
        medial = np.interp(z, [1090., 1130., 1180., 1230., 1260.],
                           [101., 82., 61., 39., 23.])
        width = _ramp(29., 1., span - medial) * _ramp(1089., 1119., z)
        width *= _ramp(1268., 1227., z) * _ramp(-37., -59., y)
        x -= 4.2 * np.sign(x) * width
    if number == 10:
        p = _lower_shaft(points, p, number)
    return p


def _axis(angle, rho, z, edges):
    # Intersect the mesh with radial planes and use the center of the
    # section rather than vertex density to recover the shaft axis.
    row = []
    a, b = edges.T
    for s in np.arange(-53., 68., 3.):
        cross = (angle[a] < s) != (angle[b] < s)
        if not cross.any():
            continue
        i, j = a[cross], b[cross]
        t = (s - angle[i]) / (angle[j] - angle[i])
        r = rho[i] + (rho[j] - rho[i]) * t
        h = z[i] + (z[j] - z[i]) * t
        row.append((s, .5 * (r.min() + r.max()), .5 * (h.min() + h.max())))
    samples, r, h = np.array(row).T
    return np.interp(angle, samples, r), np.interp(angle, samples, h)


def _sternum(points):
    # Increase depth across the plate along its local normal, preserving
    # the attachment surface under the sternoclavicular joint.
    x, y, z = points.T
    level = .47 * (y + 60.) + .883 * (z - 1330.) + 1330.
    profile = np.array([
        (1240, -668.), (1250, -668.), (1260, -672.), (1270, -675.5),
        (1280, -677.), (1300, -677.9), (1360, -678.),
        (1375, -677.), (1385, -675.5), (1395, -673.),
        (1405, -668.5), (1425, -662.),
    ])
    normal = .883 * y - .47 * z - np.interp(level, *profile.T)
    upper = _ramp(1370., 1410., level)
    lateral = _ramp(8., 23., np.abs(x))
    thickness = .57 + .11 * upper
    shift = (normal * thickness + 1.6 + 1.75 * upper) * (1. - .87 * upper * lateral)
    x *= 1. + .31 * _ramp(1340., 1270., level) + .075 * _ramp(1400., 1360., level)
    y += .883 * shift
    z -= .47 * shift
    return points


def _chest_depth(p):
    # The largest depth deficit relative to the standing reference is
    # around ribs 3 and 4. Translate the plate and the anterior wall as
    # one, tapering away at the clavicular seats and the costal margin.
    x, y, z = p.T
    height = _ramp(1150., 1340., z) * _ramp(1415., 1350., z)
    front = _ramp(34., -31., y) * _ramp(145., 33., abs(x))
    y -= 12. * height * front
    return p


# Radial displacement of the rib shafts at the same stations as _DROP.
# Take up the measured clearance behind the lower slips, leaving room for
# the scapula. Recess the upper lateral ribs under the thin first slips.
_CONTACT = np.array([
    (0, 0, 0,  0,   -.8,   0,    0,  0,  0, 0, 0),
    (0, 0, 0, -1.5, -5.5, -11,  -4,  0,  0, 0, 0),
    (0, 0, 0, -2.5, -4.5, -6,   -5,  0,  0, 0, 0),
    (0, 0, 0, -5.5, -6,   -4, -3.5,  0,  0, 0, 0),
    (0, 0, 0, -4.5, -5,   -3,   -3,  0,  0, 0, 0),
    (0, 0, 0, -4,   -6,   -4,   -1,  0,  0, 0, 0),
    (0, 0, 0, -3,   -4,  1.8,    1,  2,  0, 0, 0),
    (0, 0, 0, -2.5, -4,   -1,    2,  5,  2, 0, 0),
    (0, 0, 0, -2,   -4,    4,    7,  9,  8, 6, 0),
    (0, 0, 0, -2,   -4,    0,    8,  9,  7, 6, 0),
    (0, 0, 0,  0,    0,    0,  4.5, 10,  9, 6, 0),
    (0, 0, 0,  0,    0,    5,   12, 14, 13, 7, 0),
])


def _wall(p, number):
    x, y, _ = p.T
    angle = np.degrees(np.arctan2(y - 25., abs(x)))
    amount = _curve(_CONTACT[number - 1], angle)
    # Preserve the common cartilage and the costovertebral joints.
    if 7 <= number <= 10:
        amount *= _ramp(-37., -20., angle)
    if number >= 8:
        amount *= _ramp(39., 69., abs(x))
    scale = amount / np.hypot(x, y - 25.)
    x += scale * x
    y += scale * (y - 25.)
    return p


def guides(r):
    """Move the shaft and cartilage endpoints before installing constraints."""
    def endpoint(point, number=None):
        p = np.array([point]) * 1000.
        if number is None:
            return _chest_depth(p)[0] * .001
        return _wall(_chest_depth(_fit(p, number)), number)[0] * .001

    sternum = r.edit["Sternum"]
    sternum.tail = endpoint(sternum.tail)
    for side in "lr":
        for n in range(1, 13):
            shaft = r.edit[f"Rib{n}-Start.{side}"]
            guide = r.edit[f"Rib{n}-Guide.{side}"]
            # Move the pivot off the transverse process to the fitted
            # costovertebral contact, using the same map as the head.
            if n >= 10:
                shaft.head = endpoint(shaft.head, n)
            shaft.tail = endpoint(shaft.tail, n)
            guide.head = shaft.tail
            guide.tail = guide.head + .08 * (shaft.tail - shaft.head)
            guide.align_roll(shaft.z_axis)
            if n <= 10:
                arch = r.edit[f"Rib{n}.{side}"]
                tip = r.edit[f"Rib{n}-End.{side}"]
                offset = tip.tail - tip.head
                arch.tail = endpoint(arch.tail, n)
                tip.head = arch.tail
                tip.tail = tip.head + offset


def _points(obj):
    return _array(obj.data.vertices, "co", 3, np.float32).astype(float) * 1000.


def _write(obj, points):
    obj.data.vertices.foreach_set("co", (points * .001).astype(np.float32).ravel())
    obj.data.update()


def _seat_slip(obj, number, p, ribs):
    """Limit penetration across the entire slip, keeping the tip seated."""
    # Let the thin edges meet over the two small triangular openings
    # where adjacent slips interlock with external oblique.
    sign = 1 if obj["side"] == "L" else -1
    for n, center in ((5, (sign * 136., 5., 1274.)), (6, (sign * 145., 30., 1247.))):
        if number in (n, n + 1):
            span = np.linalg.norm(p - center, axis=1)
            direction = 1. if number == n else -1.
            p[:, 2] -= direction * 2.1 * _ramp(17., 3., span)

    tip = obj["serratus_tip"]
    span = np.linalg.norm(p - p[tip], axis=1)
    ray = p.copy()
    ray[:, 1] -= 25.
    ray[:, 2] = 0.
    ray = _unit(ray)
    # Cast from outside. A nearest-point query inside a thin rib can
    # return its inner wall, and a slip may cross more than one rib.
    depth = np.zeros(len(p))
    for i, (point, u) in enumerate(zip(p, ray, strict=True)):
        origin = point + 25. * u
        for rib in ribs:
            distance = rib.ray_cast(origin, -u, 25.)[3]
            if distance is not None:
                depth[i] = max(depth[i], 25. - distance)

    # Spread the correction across both sides of thin edges and along
    # the mesh, rather than pinching individual buried vertices.
    required = np.maximum(0., depth - .85 - .8 * _ramp(9., 3., span))
    required[tip] = 0.
    move = required.copy()
    for j in np.flatnonzero(required):
        move = np.maximum(move, required[j] - .44 * np.linalg.norm(p - p[j], axis=1))
    edges = _array(obj.data.edges, "vertices", 2)
    a, b = np.vstack((edges, edges[:, ::-1])).T
    weight = 1. / np.maximum(.1, np.linalg.norm(p[a] - p[b], axis=1))
    weight /= np.bincount(a, weights=weight)[a]
    for _ in range(10):
        smooth = np.bincount(a, weights=weight * move[b])
        move = np.minimum(.55 * span, np.maximum(move, .98 * smooth))
    for _ in range(2):
        move = .6 * move + .4 * np.bincount(a, weights=weight * move[b])
        move[tip] = 0.
    return p + ray * move[:, None]


def _seat_back(obj, ribs):
    """Close the uncovered gap behind ribs 9–12 with a smooth deep sheet."""
    p = _points(obj)
    tri = _array(obj.data.loop_triangles, "vertices", 3)
    muscle = BVHTree.FromPolygons(p.tolist(), tri.tolist(), all_triangles=True)
    sign = 1 if obj["side"] == "L" else -1
    samples = []
    for rib in ribs:
        for x in range(59, 119, 3):
            gaps = []
            for z in range(1110, 1315):
                hit, normal, _, _ = rib.ray_cast((sign * x, 180., z), (0., -1., 0.), 145.)
                if hit is None or normal.y < .35:
                    continue
                inner = muscle.ray_cast((sign * x, 10., z), (0., 1., 0.), 170.)[0]
                if inner is not None:
                    gaps.append((inner.y - hit.y, z))
            if gaps:
                gap, z = min(gaps)
                samples.append((x, z + .91 * x, min(17., gap + .38)))

    # Fit in oblique coordinates parallel to the lower ribs. Interpolate
    # across intercostal spaces instead of embossing each rib on the sheet.
    def kernel(dx, dh):
        return np.exp(-.5 * ((dx / 31.) ** 2 + (dh / 43.) ** 2))

    if not samples:
        raise ValueError(f"No posterior rib samples for {obj.name}")
    sx, sh, displacement = np.array(samples).T
    matrix = kernel(sx[:, None] - sx, sh[:, None] - sh)
    weights = np.linalg.solve(matrix + .11 * np.eye(len(sx)), displacement)
    x, y, z = p.T
    x = abs(x)
    h = z + .91 * x
    # Keep the spinal attachments, overlying scapular layers and outer
    # contour fixed. Approximate the deep face by a tilted parabola in mm.
    deep = 108. + .275 * (z - 1180.) - .009 * (x - 72. - .16 * (z - 1180.)) ** 2
    w = _ramp(26., 60., x) * _ramp(132., 102., x)
    w *= _ramp(1085., 1137., z) * _ramp(1372., 1338., h) * _ramp(25., 3., y - deep)
    mask = w > 0.
    shift = kernel(x[mask, None] - sx, h[mask, None] - sh) @ weights
    y[mask] -= w[mask] * np.clip(shift, 0., 17.)
    _write(obj, p)


def apply(r, parts):
    bones = {"L": {}, "R": {}}
    for obj in r.objects.values():
        if obj.name == "Sternum":
            _write(obj, _chest_depth(_sternum(_points(obj))))
            continue
        if not obj.name.startswith(("Rib ", "Costal arch ")):
            continue
        mesh = obj.data
        p = _points(obj)
        rest = p.copy()
        if "rib_number" in mesh.attributes:
            labels = _array(mesh.attributes["rib_number"].data, "value")
        else:
            labels = np.full(len(p), int(obj.name[4:6]))
        edges = _array(mesh.edges, "vertices", 2)
        side = obj.name[-1]
        for n in np.unique(labels):
            region = labels == n
            local = np.cumsum(region) - 1
            subset = edges[region[edges].all(axis=1)]
            p[region] = _fit(p[region], n, local[subset])

        # Fair the small notches along the lengthened anterior cartilage
        # and the sparse vertices of the floating tips.
        influence = _ramp(35., 68., np.abs(p[:, 0])) * _ramp(65., 10., p[:, 1])
        if labels.max() >= 11:
            influence = _ramp(26., 75., np.abs(p[:, 0]))
        a, b = np.vstack([edges, edges[:, ::-1]]).T
        degree = np.bincount(a)
        for _ in range(3):
            center = np.zeros_like(p)
            np.add.at(center, a, p[b])
            p += (.27 * influence)[:, None] * (center / degree[:, None] - p)
        if "rib_number" in mesh.attributes:
            # A row of very long quads under the scapula needs a shared
            # local deformation gradient to keep their diagonals coplanar.
            d = np.linalg.norm(np.abs(rest) - [110., 83., 1339.], axis=1)
            patch = (d < 12.) & (labels == 6)
            source = np.column_stack((rest[patch], np.ones(patch.sum())))
            fit = np.linalg.lstsq(source, p[patch], rcond=None)[0]
            # Allow a small overcorrection so the subsequent axial
            # proportion stretch cannot fold the long diagonals back.
            w = 1.35 * _ramp(12., 8.4, d[patch])
            p[patch] += w[:, None] * (source @ fit - p[patch])
        _chest_depth(p)
        for n in np.unique(labels):
            p[labels == n] = _wall(p[labels == n], n)
        _write(obj, p)
        tri = _array(mesh.loop_triangles, "vertices", 3)
        for n in np.unique(labels):
            faces = tri[(labels[tri] == n).all(axis=1)]
            bones[side][n] = BVHTree.FromPolygons(p.tolist(), faces.tolist(), all_triangles=True)

    # Take up the last few millimetres locally at each digitation, without
    # projecting the rest of the slip onto the rib or thinning its edge.
    for obj in parts:
        name = obj.get("anatomy", "")
        if name in {"Pectoralis major", "Rectus abdominis", "External oblique",
                    "Sternum", "Sternoclavicular joint", "Upper rib"}:
            _write(obj, _chest_depth(_points(obj)))
        if name == "Latissimus dorsi":
            ribs = bones[obj["side"]]
            _seat_back(obj, [ribs[n] for n in range(9, 13)])
        if not name.startswith("Serratus anterior slip "):
            continue
        number = int(name.rsplit(" ", 1)[1])
        ribs = bones[obj["side"]]
        p = _points(obj)
        # Lift the upper slips as a sheet rather than kinking their tips
        # down to the sculpture's original (lower) insertion.
        if number <= 3:
            span = np.linalg.norm(p - p[np.argmin(p[:, 1])], axis=1)
            p[:, 2] += (14., 7., 3.)[number - 1] * _ramp(102., 5., span)
            direction = p.copy()
            direction[:, 1] -= 25.
            direction[:, 2] = 0.
            # The narrow third tip runs along the lower rim of the rib.
            # Bring its upper edge clear while keeping the tip seated.
            rise = 7. if number == 3 else 18.
            lift = (1.6, 5., 2.)[number - 1] * _ramp(0., rise, span) * _ramp(78., 33., span)
            p += lift[:, None] * direction / np.linalg.norm(direction, axis=1)[:, None]
        _chest_depth(p)
        obj["serratus_tip"] = int(np.argmin(p[:, 1]))
        tip = p[obj["serratus_tip"]]
        # Query from outside so a tip already inside the rib cannot be
        # snapped through to its inner wall on a coarser remesh.
        radial = tip - [0., 25., tip[2]]
        outer = _wall(tip[None, :].copy(), number)[0] + 8. * radial / np.linalg.norm(radial)
        hit, normal, _, _ = ribs[number].find_nearest(outer)
        offset = np.array(hit) - np.array(normal) * .3 - tip
        weight = _ramp(39., 3., np.linalg.norm(p - tip, axis=1))
        p += weight[:, None] * offset
        _write(obj, _seat_slip(obj, number, p, ribs.values()))
