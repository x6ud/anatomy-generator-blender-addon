"""Build the leg hinges and a patellar track fitted to the sculpted condyles."""

from math import radians

import numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree

from surfaces import _array


# Femur, patella, tibia, fibula and talus in source component order.
SIDES = {"l": (139, 142, 143, 146, 148), "r": (140, 141, 144, 145, 147)}
FLEXION = 170
# Changes relative to full extension. Approximate flexion and medial shift in
# the sagittal and frontal planes, rounded from the data in PMCID PMC3740383.
# Extend the last measured flexion rate to the artistic maximum of 170 degrees.
BENDS = (0, 30, 90, 135, FLEXION)
PATELLA_FLEX = (0, 14, 58, 87, 109)
LATERAL_MM = (0, -1.5, .7, -.1, -.1)
FLEX_AXIS = (-1, 0, 0)


def _fit(points):
    """Fit a sphere in 3D or a circular articular arc in a sagittal section."""
    origin = points.mean(axis=0)
    local = points - origin
    system = np.column_stack((2 * local, np.ones(len(local))))
    solution = np.linalg.lstsq(system, (local ** 2).sum(axis=1), rcond=None)[0]
    center = origin + solution[:-1]
    return center, np.median(np.linalg.norm(points - center, axis=1))


def _landmarks(femur, tibia, talus, side):
    x, _, z = femur.T
    # Select the medial cap of the femoral head, excluding the neck.
    medial = (x - x.mean()) * side < 0
    hip, _ = _fit(femur[medial & (z > z.max() - .1 * np.ptp(z))])

    # Fit both posterior condyles. Set the height of the common hinge using
    # the tibial plateau under each condyle, excluding the intercondylar spine.
    distal = femur[z < z.min() + .074 * np.ptp(z)]
    x, y, _ = distal.T
    width = np.ptp(x)
    mid = x.min() + .5 * width
    posterior = y > y.max() - .425 * np.ptp(y)
    centers = []
    for offset in (-.285, .285):
        column = mid + offset * width
        band = np.abs(x - column) < .1 * width
        (cy, cz), radius = _fit(distal[band & posterior, 1:])
        plateau = tibia[np.abs(tibia[:, 0] - column) < .1 * width, 2].max()
        centers.append((mid, cy, max(cz, plateau + radius)))
    knee = np.mean(centers, axis=0)

    # The ankle hinge passes through the centre of curvature of the talar dome.
    x, y, z = talus.T
    dome = (z > z.min() + .63 * np.ptp(z)) & (y > y.min() + .36 * np.ptp(y))
    (ay, az), _ = _fit(talus[dome, 1:])
    return np.array([hip, knee, (x[dome].mean(), ay, az)])


def _track(surface, cap, side):
    """Sample trochlear clearance in the rotating patella frame at build time."""
    depth = np.ptp(cap[:, 1])
    # The superior pole slides proximally in the turning frame as the
    # patella rolls distally in the thigh frame.
    slide = .23 * np.ptp(cap[:, 2])
    path = [(0., 0., 0., 0., 0.)]
    for flexion in range(5, FLEXION + 1, 5):
        angle = radians(np.interp(flexion, BENDS, PATELLA_FLEX))
        lateral = side * np.interp(flexion, BENDS, LATERAL_MM) * .001
        proximal = slide * flexion / FLEXION
        rotation = np.array(Matrix.Rotation(angle, 3, "X"))
        normal = rotation[:, 1]
        starts = cap + (lateral, -depth, proximal)
        hits = (surface.ray_cast(point, normal)[3] for point in starts @ rotation.T)
        # Preserve the authored rest overlap at zero. Once the cap is in
        # motion, keep a small articular clearance along the trochlear groove.
        radial = min(hit for hit in hits if hit is not None) - depth - .00065
        # Local X points right and local Y anteriorly on both patella bones.
        path.append((-radians(flexion), -angle, -lateral, -radial, proximal))
    return np.array(path[::-1]).T


def _tracking(rig, suffix, path):
    """Native driver curves use the constrained shin angle, including Auto IK."""
    cap = rig.pose.bones["Patella." + suffix]
    pivot = rig.pose.bones["PatellaTrack." + suffix]
    curves = [pivot.driver_add("rotation_euler", 0)]
    curves.extend(cap.driver_add("location", axis) for axis in range(3))
    for curve, values in zip(curves, path[1:], strict=True):
        curve.driver.type = "AVERAGE"
        variable = curve.driver.variables.new()
        variable.type = "TRANSFORMS"
        target = variable.targets[0]
        target.id = rig
        target.bone_target = "ShinControl." + suffix
        target.transform_type = "ROT_X"
        target.transform_space = "LOCAL_SPACE"
        target.rotation_mode = "SWING_TWIST_X"
        for modifier in list(curve.modifiers):
            curve.modifiers.remove(modifier)
        curve.keyframe_points.clear()
        curve.keyframe_points.add(len(values))
        for key, angle, value in zip(curve.keyframe_points, path[0], values, strict=True):
            key.co = angle, value
            key.interpolation = "BEZIER"
            key.handle_left_type = key.handle_right_type = "AUTO_CLAMPED"
        curve.update()


def build(r):
    for suffix, (femur, patella, tibia, fibula, talus) in SIDES.items():
        left = suffix == "l"
        hip, knee, ankle = _landmarks(
            r.points[femur], r.points[tibia], r.points[talus], 1 if left else -1)
        thigh = "ThighControl." + suffix
        shin = "ShinControl." + suffix
        limits = ((-30, 150), (-45, 30) if left else (-30, 45), (-30, 45) if left else (-45, 30))
        r.bone(thigh, hip, knee, "Hips", control=True, x_axis=FLEX_AXIS, limits=limits, order="ZYX")
        r.bone(shin, knee, ankle, thigh, control=True, connect=True, x_axis=FLEX_AXIS,
               limits=((-FLEXION, 0), (0, 0), (0, 0)), order="ZYX")

        # The fibula shares the shin rotation, with its own anatomical shaft.
        shaft = r.points[fibula]
        z = shaft[:, 2]
        band = .06 * np.ptp(z)
        head = shaft[z > z.max() - band].mean(axis=0)
        tip = shaft[z < z.min() + band].mean(axis=0)
        for part, label, parent, root, end in (
                (femur, "Femur", thigh, hip, knee), (tibia, "Tibia", shin, knee, ankle),
                (fibula, "Fibula", shin, head, tip)):
            name = label + "." + suffix
            r.bone(name, root, end, parent, x_axis=FLEX_AXIS)
            r.bind(part, name)

        pivot = "PatellaTrack." + suffix
        center = r.points[patella].mean(axis=0)
        r.bone(pivot, knee, knee + (0, -.03, 0), thigh, deform=False, x_axis=FLEX_AXIS)
        r.bone("Patella." + suffix, center, center + (0, -.02, 0), pivot, x_axis=FLEX_AXIS)
        r.bind(patella, "Patella." + suffix)


def install_tracks(r):
    """Sample the finished joint surfaces after remeshing and rest fitting."""
    for side, (femur, patella, *_) in SIDES.items():
        knee_frame = r.rig.data.bones["PatellaTrack." + side]
        rotation = np.asarray(knee_frame.matrix_local)[:3, :3] * (-1., -1., 1.)
        center = np.array(knee_frame.head_local)
        thigh = r.objects[femur, None].data
        cap = r.objects[patella, None].data
        points = (_array(thigh.vertices, "co", 3, np.float32) - center) @ rotation
        triangles = _array(thigh.loop_triangles, "vertices", 3)
        tree = BVHTree.FromPolygons(points.tolist(), triangles.tolist(), all_triangles=True)
        # Sample the interiors of remeshed faces as well as the rim.
        verts = _array(cap.vertices, "co", 3, np.float32)
        faces = _array(cap.loop_triangles, "vertices", 3)
        probes = np.concatenate((verts, verts[faces].mean(axis=1)))
        path = _track(tree, (probes - center) @ rotation, 1 if side == "l" else -1)
        _tracking(r.rig, side, path)
