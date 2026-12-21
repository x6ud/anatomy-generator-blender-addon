"""Transfer a standing Z-Anatomy proportion study to the fitted 1.75 m sculpt."""

import numpy as np
from mathutils import Vector

from alignment import elbow_frames
from attachments import _ramp
from surfaces import _array


# Standing landmarks normalized from the floor to the parietal vault
# (1705.4 -> 1750 mm). Each row is (source height, target height, tangent).
# The shin and thigh change length in the shaft. Preserve the full knee
# interval and the slope through the ankle and both sides of the hip joint.
_LEVELS = np.array([
    (0., 0., .975),
    (130., 126.75, .975),
    (443., 407., 1.),
    (557., 521., 1.),
    (846., 825., 1.),
    (981., 960., 1.),
    (1196., 1162., 1.03),
    (1357., 1347., 1.20),
    (1462., 1477., 1.09),
    (1543., 1558., .928),
    (1750., 1750., .928),
])


def _height(z):
    i = np.clip(np.searchsorted(_LEVELS[:, 0], z) - 1, 0, len(_LEVELS) - 2)
    a, u, m = _LEVELS[i].T
    b, v, n = _LEVELS[i + 1].T
    t = (z - a) / (b - a)
    return (u + (v - u) * t * t * (3. - 2. * t)
            + (b - a) * t * (1. - t) * ((1. - t) * m - t * n))


def _axial(p):
    x, y, z = p.T
    # Broaden the iliac crests without spreading the acetabula. The
    # thoracic shift is relative to the pelvis, preserving the new nape.
    wing = _ramp(860, 985, z) * _ramp(1140, 1035, z)
    wing *= _ramp(85, 135, abs(x))
    chest = _ramp(1000, 1270, z) * _ramp(1500, 1410, z)
    head = _ramp(1430, 1510, z)
    width = x * (1. + .047 * wing + .027 * chest + .026 * head)
    depth = y - 22. * _ramp(990, 1355, z) - .07 * (y - 28.) * head
    # Keep the artist's foot turnout. Shorten the long forefoot toward
    # the ankle, with a smooth transition above the talar dome.
    foot = _ramp(175, 100, z)
    width -= .066 * (x - 118. * np.sign(x)) * foot
    depth -= .087 * (y - 92.) * foot
    depth -= 6. * _ramp(845, 560, z) + 3. * _ramp(430, 130, z)
    return np.column_stack((width, depth, _height(z)))


def _arm_landmarks(r):
    # Measure the arm chain in the fitted rest pose.
    arms = []
    for prefix in ("Left", "Right"):
        arm = r.edit[prefix + "Arm"]
        chain = np.array((arm.head, arm.tail, r.edit[prefix + "ForeArm"].tail)) * 1000.
        chain[:, 0] = np.abs(chain[:, 0])
        arms.append(chain)
    return np.mean(arms, axis=0)


def _is_arm(obj):
    # Subtools 7–9 are the arm, forearm and hand muscles. Apply the
    # same shortening to the deep guides and the overlying retinaculum.
    return (80 <= obj.get("source_island", -1) <= 137
            or obj.get("subtool") in {7, 8, 9}
            or obj.get("anatomy") in {"Deltoid", "Wrist retinaculum", "Ulna", "Radius",
                                      "Ulnar carpal", "Carpals", "Thumb", "Index finger",
                                      "Middle finger", "Ring finger", "Little finger"})


def _map(points, chain, arm):
    result = _axial(points)
    x, _, z = points.T
    # Bone and muscle shells touch in the axilla. Blend each side to
    # one shoulder field there. Keep the distal arm and hip independent
    # even when the hands hang at the height of the upper thighs.
    outer = _ramp(116., 205., np.abs(x)) * _ramp(1435., 1340., z)
    distal = _ramp(1365., 1205., z)
    blend = outer + distal * (arm - outer)
    ids = blend > 0.
    if not ids.any():
        return result
    p = points[ids].copy()
    sign = np.sign(p[:, 0])
    p[:, 0] *= sign
    shoulder, elbow, wrist = chain
    offset = _axial(chain[:1])[0] - shoulder
    q = p + offset
    # Ratios of shaft extents measured along each bone's principal axis:
    # humerus 328/349, forearm between 271/311 (ulna) and 252/278 (radius).
    for start, end, scale in ((shoulder, elbow, .94), (elbow, wrist, .89)):
        axis = end - start
        t = ((p - start) @ axis) / np.dot(axis, axis)
        q += (_ramp(.15, .85, t) * (scale - 1.))[:, None] * axis
    q -= .09 * (p - wrist) * _ramp(932., 866., p[:, 2])[:, None]
    q[:, 0] *= sign
    result[ids] += blend[ids, None] * (q - result[ids])
    return result


def prepare(r):
    """Update the edit skeleton before constraints and rest lengths are set."""
    chain = _arm_landmarks(r)
    bones = list(r.edit)
    endpoints = np.array([(b.head, b.tail) for b in bones]).reshape(-1, 3)
    arm = np.abs(endpoints[:, 0]) > .20
    moved = _map(endpoints * 1000., chain, arm).reshape(-1, 2, 3) * .001
    # Detach the connected chains while placing individual rest matrices.
    connected = [bone for bone in bones if bone.use_connect]
    axes = [bone.z_axis.copy() for bone in bones]
    for bone in connected:
        bone.use_connect = False
    for bone, (head, tail) in zip(bones, moved, strict=True):
        scale = np.linalg.norm(tail - head) / bone.length
        if bone.bbone_segments > 1:
            bone.bbone_curveinz *= scale
            bone.bbone_curveoutz *= scale
        bone.head, bone.tail = head, tail
    for bone in connected:
        bone.head = bone.parent.tail
        bone.use_connect = True
    for bone, axis in zip(bones, axes, strict=True):
        bone.align_roll(Vector(axis))
    # Do not warp the direction of a rotation target separately from the
    # shaft it drives. A difference would rotate the rib in the rest pose.
    for side in "lr":
        for i in range(1, 13):
            shaft = r.edit[f"Rib{i}-Start.{side}"]
            guide = r.edit[f"Rib{i}-Guide.{side}"]
            guide.head = shaft.tail
            guide.tail = shaft.tail + .08 * (shaft.tail - shaft.head)
            guide.align_roll(shaft.z_axis)
    elbow_frames(r)
    return chain


def surfaces(objects, chain):
    """Apply the same regional maps to visible shells and their hidden guides."""
    for obj in objects:
        mesh = obj.data
        p = _array(mesh.vertices, "co", 3, np.float32).astype(float) * 1000.
        q = _map(p, chain, _is_arm(obj)) * .001
        mesh.vertices.foreach_set("co", q.astype(np.float32).ravel())
        mesh.update()
