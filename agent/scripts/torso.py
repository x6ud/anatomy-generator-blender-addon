"""Four spline controls, rigid vertebrae and articulated costal cartilages."""

import heapq

import numpy as np

from surfaces import _components


# Inferior to superior. The Y/Z landmarks (mm) were measured in the midline
# through the vertebral bodies, excluding spinous processes and the dens.
_SPINE = (
    ("LowerBack", "L", ((49, 17, 1029), (51, 3, 1065), (54, -5, 1106), (56, -1, 1149), (57, 9, 1184))),
    ("Spine", "T", ((38, 27, 1217), (39, 42, 1249), (40, 55, 1279),
                    (41, 64, 1307), (42, 70, 1335), (43, 72, 1365))),
    ("Spine1", "T", ((44, 69, 1391), (45, 65, 1412), (46, 59, 1432),
                     (47, 53, 1453), (48, 43, 1470), (37, 34, 1486))),
    ("Neck1", "C", ((32, 23, 1502), (33, 15, 1518), (34, 11, 1535),
                    (35, 9, 1552), (36, 8, 1568), (31, 9, 1586), (30, 14, 1599))),
)

# L5/S1 through C1/occiput, in the same space. The last point is midway
# between the two articular facets under the occipital condyles.
_JOINTS = ((26, 1011), (21, 1199), (71, 1379), (28, 1495), (13.5, 1605))
_X = (1, 0, 0)


def _mid(y, z):
    return np.array((0., y, z)) * .001


def _handles(r):
    # Tangents fitted to the lumbosacral plate, C7/T1 and the skull base.
    # A separate neck handle prevents a turn of the head from rotating the
    # rib cage and shoulders through the connected upper thoracic spline.
    for name, parent, child, direction in (
        ("Lumbar-Base", "Hips", "LowerBack", (-15, 27)),
        ("Neck-Start", "Spine1", "Neck1", (-14, 27)),
        ("Neck-End", "Neck1", None, (9, 30)),
    ):
        point = np.array(r.edit[parent].tail)
        handle = r.bone(name, point, point + _mid(*direction), parent, x_axis=_X, deform=False)
        if parent != "Hips":
            r.edit[parent].bbone_handle_type_end = "TANGENT"
            r.edit[parent].bbone_custom_handle_end = handle
        if child:
            r.edit[child].bbone_handle_type_start = "TANGENT"
            r.edit[child].bbone_custom_handle_start = handle

    # Fit the rest splines to the centers of the bodies between handles.
    r.edit["LowerBack"].bbone_curveoutz = .034
    r.edit["LowerBack"].bbone_easeout = .90
    r.edit["Spine"].bbone_curveinz = -.015
    r.edit["Spine"].bbone_curveoutz = -.002
    r.edit["Spine1"].bbone_curveoutz = -.004
    r.edit["Neck1"].bbone_easeout = .75


def _spine(r):
    hips = _mid(26, 944)
    joints = [_mid(*p) for p in _JOINTS]
    r.bone("Hips", hips, joints[0], control=True, x_axis=_X, order="ZYX")
    r.bone("Pelvis", hips, joints[0], "Hips", x_axis=_X)
    r.bind(138, "Pelvis")
    parent = "Hips"
    follow = {}
    for i, (control, region, levels) in enumerate(_SPINE):
        shape = r.bone(control, joints[i], joints[i + 1], parent, control=True,
                       connect=True, x_axis=_X, order="ZYX")
        shape.bbone_segments = 10
        shape.bbone_mapping_mode = "CURVED"
        parent = control
        for j, (index, y, z) in enumerate(levels):
            number = len(levels) - j + (6 if control == "Spine" else 0)
            name = region + str(number)
            center = _mid(y, z)
            direction = (joints[i + 1] - joints[i]) / len(levels)
            # Blender's Armature constraint samples the B-Bone at the
            # owner's head. The rest offset retains the sculpted lordosis.
            r.bone(name, center, center + .45 * direction, x_axis=_X)
            r.bind(index, name)
            follow[name] = control
    _handles(r)
    for i, index in enumerate((50, 52, 53, 55, 58)):
        # Match opposite endplates of the thin lumbar discs separately.
        v = r.points[index]
        p = v - v.mean(axis=0)
        normal = np.linalg.eigh(p.T @ p)[1][:, 0]
        projection = p @ (normal * np.sign(normal[2]))
        lo, hi = np.percentile(projection, [10, 90])
        high = np.clip((projection - lo) / (hi - lo), 0, 1)
        r.bind(index, f"L{5 - i}", high)
        r.bind(index, f"L{6 - i}" if i else "Pelvis", 1.0 - high)

    def constrain(rig):
        for name, target in follow.items():
            c = rig.pose.bones[name].constraints.new("ARMATURE")
            c.name = "Follow spine"
            c.use_deform_preserve_volume = True
            t = c.targets.new()
            t.target, t.subtarget = rig, target
            t.weight = 1.0

    r.after(constrain)


# Approximate junction with the cartilage and medial end for each rib
# that reaches the sternum or the costal arch. Positive X is the left side.
_CARTILAGE = (
    ((54, -35, 1439), (25, -37, 1437)),
    ((60, -53, 1404), (14, -60, 1403)),
    ((67, -61, 1370), (17, -77, 1363)),
    ((79, -69, 1335), (19, -92, 1333)),
    ((89, -71, 1309), (17, -100, 1311)),
    ((104, -71, 1280), (12, -104, 1291)),
    ((111, -65, 1259), (12, -104, 1277)),
    ((122, -50, 1243), (52, -100, 1240)),
    ((131, -33, 1228), (76, -87, 1223)),
    ((130, -10, 1216), (96, -72, 1209)),
)


def _arch(v, edges):
    """Segment a fused costal arch along its surface, without jumping gaps."""
    # A coronal section passes through the five separate bony shafts.
    rear = v[:, 1] > -.060
    islands = _components(len(v), edges[rear[edges].all(axis=1)])
    groups = [np.flatnonzero(islands == i) for i in np.unique(islands[rear])]
    if len(groups) != 5:
        raise ValueError("Expected five posterior ribs in the costal arch")
    groups.sort(key=lambda g: -v[g, 2].mean())
    labels = np.zeros(len(v), dtype=np.int32)
    # Use multiple points on each cartilage where the anterior ends merge.
    seeds = (((13, 1290), (37, 1276), (58, 1262)), ((13, 1275), (37, 1257), (62, 1241)),
             ((57, 1230), (74, 1229)), ((83, 1217),), ((99, 1206),))
    xz = np.abs(v[:, [0, 2]]) * 1000
    for n, (group, landmarks) in enumerate(zip(groups, seeds), 6):
        labels[group] = n
        for point in landmarks:
            score = np.sum((xz - point) ** 2, axis=1)
            score[rear] = np.inf
            labels[score.argsort()[:10]] = n
    links = [[] for _ in v]
    for a, b in edges:
        length = np.linalg.norm(v[a] - v[b])
        links[a].append((b, length))
        links[b].append((a, length))
    dist = np.where(labels, 0., np.inf)
    queue = [(0., i) for i in np.flatnonzero(labels)]
    heapq.heapify(queue)
    while queue:
        cost, a = heapq.heappop(queue)
        if cost > dist[a]:
            continue
        for b, length in links[a]:
            if cost + length < dist[b]:
                labels[b] = labels[a]
                dist[b] = cost + length
                heapq.heappush(queue, (dist[b], b))
    return labels


def _rib_head(v):
    # Avoid confusing the anterior tip with the costovertebral joint.
    posterior = v[v[:, 1] > 0]
    x = np.abs(posterior[:, 0])
    return posterior[x < x.min() + .003].mean(0)


def _rib(r, n, side, shaft):
    source = f"T{n}"
    head = _rib_head(shaft)
    name = f"Rib{n}-Start.{side}"
    floating = n >= 11
    if floating:
        # The floating tips have no sternal attachment. The last member
        # of the arch gives their intercostal spacing as the spine bends.
        joint = shaft[np.argmin(shaft[:, 1])]
        frame = f"Rib10-Start.{side}"
    else:
        joint, end = np.asarray(_CARTILAGE[n - 1]) * .001
        if side == "r":
            joint[0] *= -1
            end[0] *= -1
        frame = "Sternum"
    guide = f"Rib{n}-Guide.{side}"
    # The guide shares the shaft's rest orientation. Tracking its position
    # alone would leave roll unconstrained, closing the intercostal gaps
    # during side bends even with a perfectly aligned anterior endpoint.
    r.bone(guide, joint, joint + .08 * (joint - head), frame, deform=False)
    r.bone(name, head, joint, source)

    def align(rig):
        roll = rig.pose.bones[name].constraints.new("COPY_ROTATION")
        roll.name = "Intercostal alignment"
        roll.target, roll.subtarget = rig, guide
        roll.owner_space = roll.target_space = "POSE"
        roll.influence = .9 if floating else .8
        turn = rig.pose.bones[name].constraints.new("DAMPED_TRACK")
        turn.name = "Costovertebral rotation"
        turn.target, turn.subtarget = rig, guide
        turn.influence = .8

    r.after(align)
    if floating:
        return {name: np.ones(len(shaft))}

    tip = f"Rib{n}-End.{side}"
    cartilage = f"Rib{n}.{side}"
    parent = "Sternum" if n <= 7 else f"Rib{n - 1}.{side}"
    r.bone(tip, end, end + _mid(0, 8), parent, deform=False)
    r.bone(cartilage, joint, end, name, connect=True)

    def constrain(rig):
        stretch = rig.pose.bones[cartilage].constraints.new("STRETCH_TO")
        stretch.name = "Costal cartilage"
        stretch.target, stretch.subtarget = rig, tip
        stretch.volume = "NO_VOLUME"
        stretch.keep_axis = "SWING_Y"
        stretch.rest_length = rig.data.bones[cartilage].length

    r.after(constrain)
    direction = end - joint
    # Transition across the junction, keeping the posterior arch rigid.
    t = (shaft - joint) @ direction / np.linalg.norm(direction)
    alpha = np.clip(.5 + t / .028, 0, 1)
    alpha[shaft[:, 1] > 0] = 0
    alpha = alpha * alpha * (3 - 2 * alpha)
    return {name: 1. - alpha, cartilage: alpha}


def _chest(r):
    top = _mid(-31, 1448)
    r.bone("Sternum-Offset", _mid(34, 1486), top, "T1", deform=False, x_axis=_X)
    r.bone("Sternum", top, _mid(-106, 1269), "Sternum-Offset", connect=True, x_axis=_X)
    r.bind(79, "Sternum")
    for side, parts in (("l", (76, 74, 73, 75, 72, 71, 78, 77)),
                        ("r", (68, 66, 65, 67, 64, 63, 70, 69))):
        for n, i in zip((1, 2, 3, 4, 5, 6, 11, 12), parts):
            p = r.points[i]
            if n != 6:
                for name, w in _rib(r, n, side, p).items():
                    r.bind(i, name, w)
                continue
            edges = r.edges[i]
            labels = _arch(p, edges)
            r.rib_numbers[i] = labels
            groups = {}
            for level in range(6, 11):
                region = labels == level
                for name, w in _rib(r, level, side, p[region]).items():
                    groups[name] = np.zeros(len(p))
                    groups[name][region] = w
            # Blend the original cartilage labels before interpolation onto
            # the remesh. The final transition is fitted on the joined arch.
            weights = np.column_stack(list(groups.values()))
            a, b = np.concatenate([edges, edges[:, ::-1]]).T
            degree = np.bincount(a)[:, None]
            for _ in range(10):
                neighbors = np.zeros_like(weights)
                np.add.at(neighbors, a, weights[b])
                weights = .5 * (weights + neighbors / degree)
            for name, w in zip(groups, weights.T):
                r.bind(i, name, w)


def blend_arch_weights(r):
    """Diffuse along the finished shell without crossing an intercostal gap."""
    for i in r.rib_numbers:
        values, p, edges = r.weights[i], r.points[i], r.edges[i]
        a, b = np.concatenate((edges, edges[:, ::-1])).T
        order = np.argsort(a)
        a, b = a[order], b[order]
        degree = np.bincount(a)
        offsets = degree.cumsum() - degree
        # Short edges on the concave side of an attachment need closer
        # weights than long edges on the shaft for the same local strain.
        coeff = 1. / np.maximum(.00035, np.linalg.norm(p[a] - p[b], axis=1))
        coeff /= np.add.reduceat(coeff, offsets)[a]
        w = np.column_stack(list(values.values()))
        for _ in range(36):
            w = .35 * w + .65 * np.add.reduceat(w[b] * coeff[:, None], offsets, axis=0)
        w[w < .0001] = 0.
        for name, column in zip(values, w.T, strict=True):
            r.bind(i, name, column)


def build(r):
    _spine(r)
    _chest(r)
