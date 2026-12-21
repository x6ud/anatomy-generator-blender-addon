"""Fit the complete rig and its surfaces to the resting sculpt, joint by joint."""

import numpy as np
from mathutils import Matrix, Vector

from fit_digits import fit
from registration import affine, frame, landmarks, move, segment
from surfaces import _array


def _blend(bottom, top, t):
    t = np.clip(t, 0., 1.)
    return (1. - t) * bottom + t * top


def _axial(r, maps):
    # The reference sculpt contains a sternum but no ribs. Keep the entire
    # costal arch in a common frame so both sides of each seam agree.
    chest = maps[79].copy()
    chest[0, 0] = .945
    front = np.array([0., -.093, 1.3])
    origin = move(chest, front)
    chest[1, 1] = .94
    chest[2, 1] = -.03
    chest[:3, 3] = origin - chest[:3, :3] @ front
    for index in range(63, 80):
        maps[index] = chest
    for index in range(1, 30):
        maps[index] = maps[0]
    for i in range(30, 59):
        z = np.mean(r.points[i][:, 2])
        if z < 1.20:
            local = _blend(maps[138], chest, (z - 1.011) / .189)
        elif z > 1.495:
            local = _blend(chest, maps[0], (z - 1.495) / .110)
        else:
            local = chest
        maps[i] = local

    return {
        "Hips": maps[138], "Lumbar-Base": maps[138], "Neck-Start": chest,
        "Neck-End": maps[0], "Head": maps[0], "Mandible": maps[0],
        "LowerBack": chest, "Spine": chest, "Spine1": chest, "Neck1": maps[0],
    }


def _limb(r, maps, support, side):
    left = side == "l"
    sign, prefix = (1, "Left") if left else (-1, "Right")
    cl, sc, hu, ul, ra = (60, 61, 81, 83, 84) if left else (59, 62, 80, 82, 85)
    femur, patella, tibia, fibula = (139, 142, 143, 146) if left else (140, 141, 144, 145)
    hand, talus = (112, 148) if left else (86, 147)

    def ends(name):
        b = r.edit[name]
        return np.array(b.head), np.array(b.tail)

    # Preserve the sternoclavicular and acromioclavicular contacts instead
    # of placing the two bones independently at their nearest surfaces.
    medial, ac = ends(prefix + "Shoulder")
    ac_fit = .48 * move(maps[cl], ac) + .52 * move(maps[sc], ac)
    ac_fit += (0., .001, -.003)
    medial_fit = .55 * move(maps[79], medial) + .45 * move(maps[cl], medial)
    maps[cl] = segment(medial, ac, medial_fit, ac_fit, .96, np.eye(3)[2], maps[cl][:3, 2])
    maps[sc] = maps[sc].copy()
    maps[sc][:3, :3] *= .964
    maps[sc][:3, 3] += ac_fit - move(maps[sc], ac)
    shoulder, elbow = ends(prefix + "Arm")
    _, wrist = ends(prefix + "ForeArm")
    shoulder_fit = move(maps[sc], shoulder)
    # Reconcile the missing humeral end with the two proximal forearm
    # surfaces. The converging shafts otherwise pull the hinge medially.
    elbow_fit = move(maps[ul], elbow) + (sign * .003, .003, -.002)
    # Wrist and ankle landmarks are measured on the distal radial surface
    # and the talar dome in SubTool 0. Preserve the small foot asymmetry.
    wrist_fit = np.array([sign * .312, .010, .837])
    ankle_fit = np.array([.121, .092, .081] if left else [-.114, .091, .082])
    x = np.eye(3)[0]
    hinge = maps[ul][:3, 0]
    maps[hu] = segment(shoulder, elbow, shoulder_fit, elbow_fit, .946, x, hinge)
    maps[ra] = maps[ul] = segment(elbow, wrist, elbow_fit, wrist_fit, 1.09, x, hinge)

    hip, knee = ends("ThighControl." + side)
    _, ankle = ends("ShinControl." + side)
    hip_fit = move(maps[138], hip)
    knee_fit = move(maps[tibia], knee) - (0., .006, .002)
    hinge = maps[tibia][:3, 0]
    maps[femur] = segment(hip, knee, hip_fit, knee_fit, .954, x, hinge)
    maps[fibula] = maps[tibia] = segment(knee, ankle, knee_fit, ankle_fit, .947, x, hinge)
    # The cap is rigid in the transverse knee frame. Its slide will be
    # sampled again from the actual resized condyles by legs._track.
    knee_rotation = frame(ankle_fit - knee_fit, hinge) @ frame(ankle - knee, x).T
    maps[patella] = affine(.954 * knee_rotation, knee_fit - .954 * knee_rotation @ knee)
    maps.update(fit(r.points, support, side, wrist_fit, ankle_fit, parents=maps))
    return {
        prefix + "Shoulder": maps[cl], "Scapula." + side: maps[sc],
        prefix + "Arm": maps[hu], prefix + "ForeArm": maps[ul],
        "ElbowLimit." + side: maps[ul], prefix + "Hand": maps[hand],
        "ThighControl." + side: maps[femur], "ShinControl." + side: maps[tibia],
        prefix + "Foot": maps[talus], "PatellaTrack." + side: maps[patella],
    }


def _rest_bones(r, maps, bindings):
    for i, groups in r.weights.items():
        if len(groups) == 1:
            name = next(iter(groups))
            if name.startswith("Rib"):
                continue
            bindings.setdefault(name, maps[i])
            parent = r.edit[name].parent
            if parent and r.settings[parent.name][0]:
                bindings.setdefault(parent.name, maps[i])

    # Detach first. Editing a connected child otherwise moves its parent's
    # endpoint and changes the input for all subsequent transforms.
    links = []
    for bone in r.edit:
        if bone.use_connect:
            links.append(bone.name)
            bone.use_connect = False
    axes = {}
    for bone in r.edit:
        name = bone.name
        mat = maps[79] if name.startswith(("Rib", "Sternum")) else bindings[name]
        axes[name] = mat[:3, :3] @ np.array(bone.z_axis)
        bone.head, bone.tail = move(mat, [bone.head, bone.tail])
    for name in links:
        bone = r.edit[name]
        bone.head = bone.parent.tail
        bone.use_connect = True
    for name, z in axes.items():
        r.edit[name].align_roll(Vector(z))
    elbow_frames(r)


def elbow_frames(r):
    # The elbow limit frame must share the reoriented hinge exactly,
    # including the roll introduced by the bent resting forearm.
    for side, prefix in (("l", "Left"), ("r", "Right")):
        name = prefix + "ForeArm"
        control = r.edit[name]
        pivot = r.edit["ElbowLimit." + side]
        center = np.deg2rad(np.mean(r.settings[name][1][2]))
        ref = control.matrix.to_3x3() @ Matrix.Rotation(center, 3, "Z")
        pivot.head = control.head
        pivot.tail = control.head + ref.col[1] * .025
        pivot.align_roll(ref.col[2])


def prepare(r, objects):
    """Prepare edit bones before constraints, keeping source meshes cacheable."""
    sculpt = {}
    for obj in objects:
        if obj["subtool"] == 0:
            mesh = obj.data
            points = _array(mesh.vertices, "co", 3, np.float32).astype(float)
            faces = _array(mesh.loops, "vertex_index").reshape(-1, 3).tolist()
            sculpt[obj["island"]] = points, faces
    if len(sculpt) != 88:
        raise ValueError("The sculpt support map no longer matches the reference")
    maps = landmarks((r.points, r.edges, r.loops, r.sizes), sculpt)
    support = {k: v[0] for k, v in sculpt.items()}
    bindings = _axial(r, maps)
    for side in "lr":
        bindings.update(_limb(r, maps, support, side))
    _rest_bones(r, maps, bindings)
    return maps


def _smooth(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3 - 2 * t)


def _clavicle_drop(span):
    # The lateral shaft crests too far above the line between the two
    # joints. Lower each section as a unit, starting clear of the first rib.
    return .0084 * _smooth((span - .072) / .054) * _smooth((.162 - span) / .030)


def clavicle_attachments(parts):
    """Carry the three superficial attachments with the clavicular shaft."""
    for obj in parts:
        if obj["anatomy"] not in {"Pectoralis major", "Deltoid", "Trapezius"}:
            continue
        mesh = obj.data
        points = _array(mesh.vertices, "co", 3, np.float32)
        x, y, z = points.T
        # Fade before reaching the scapular spine, humerus and neck.
        band = _smooth((z - 1.392) / .038) * _smooth((1.500 - z) / .046)
        band *= _smooth((.092 - y) / .036) * _smooth((y + .042) / .040)
        z -= _clavicle_drop(np.abs(x)) * band
        mesh.vertices.foreach_set("co", points.ravel())
        mesh.update()


def _contour(points, index):
    # The two skulls differ in vault shape even when their facial landmarks
    # coincide. Fit the sides and occiput without moving teeth or condyles.
    x, y, z = points.T
    if index == 0:
        vault = _smooth((z - 1.605) / .048)
        x *= 1. - .073 * vault
        y -= .0095 * _smooth((y - .048) / .074) * _smooth((z - 1.591) / .035)
        y += .004 * vault * _smooth((-y - .017) / .046)
    elif index in (59, 60):
        # Keep the medial lift over the first rib and the anterior bow.
        span = np.abs(x)
        ridge = _smooth((span - .032) / .068) * _smooth((.162 - span) / .030)
        z += .009 * ridge - _clavicle_drop(span)
        y -= .003 * ridge
    elif index in (61, 62):
        # The acromion turns posteriorly under the deltoid in this sculpt.
        tip = _smooth((np.abs(x) - .152) / .028) * _smooth((z - 1.405) / .035)
        z -= .009 * tip
        y += .006 * tip
    elif index in (82, 83, 84, 85):
        # Match the interosseous space, leaving both heads of the rotation
        # axis and the distal radioulnar joint unchanged.
        shaft = _smooth((z - .866) / .070) * _smooth((1.070 - z) / .068)
        y += (.007 if index in (82, 83) else -.004) * shaft
    elif index == 138:
        wing = _smooth((np.abs(x) - .082) / .030) * _smooth((z - .919) / .04)
        y += .006 * wing * _smooth((.006 - y) / .03)
    elif index in (143, 144, 145, 146):
        # Follow the slight medial curve of the sculpted shin shaft. The
        # dome of the ankle and the entire tibial plateau stay fixed.
        bow = _smooth((z - .103) / .063) * _smooth((.45 - z) / .21)
        x -= np.sign(x) * (.008 if index in (143, 144) else .004) * bow
        y += .006 * bow


def surfaces(r, maps):
    for (index, _), obj in r.objects.items():
        obj.data.transform(Matrix(maps[index]))
        if index in (0, 59, 60, 61, 62, 82, 83, 84, 85, 138, 143, 144, 145, 146):
            points = _array(obj.data.vertices, "co", 3, np.float32)
            _contour(points, index)
            obj.data.vertices.foreach_set("co", points.ravel())
        obj.data.update()
