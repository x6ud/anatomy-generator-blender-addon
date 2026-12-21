"""Triceps tendon wrap and humeral/scapular attachments."""

import bpy
import numpy as np

import skin_spans
from attachments import _ramp
from skin_elbow import _bend, _frame
from skin_keys import drive, drive_length, key
from surfaces import _array


def helpers(rig):
    """Route the long head from the glenoid to the posterior humeral shaft."""
    bone = rig.data.bones["Humerus.l"]

    def landmark(x, y, z):
        return np.asarray(bone.head_local) * 1000. + np.asarray(bone.matrix_local)[:3, :3] @ np.array((x, y, z))

    frames = []
    for side, sign in ((".l", 1.), (".r", -1.)):
        a = rig.data.bones["Humerus" + side]
        for label, axis, direction in (("Triceps guide", 0, sign), ("Triceps guide Z", 2, 1.)):
            start = np.asarray(a.head_local) * 1000. + np.asarray(a.matrix_local)[:3, axis] * direction * 144.
            frames.append((label + side, a.name, start, start + (0., 0., 10.), False))
    skin_spans.install(
        rig, [("Triceps", "Humerus.", landmark(21., 122., -36.), "ScapulaBlade.", landmark(29., 14., -20.))],
        frames=frames,
    )


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    x, y, _ = _frame(rig.data.bones["Humerus" + side], p).T
    root = _ramp(2., 14., sign * x) * _ramp(122., 32., y)
    # Spread extension across the whole distal sheet instead of loading
    # its centre almost exclusively during a deep bend.
    x, s, _ = _frame(rig.data.bones["Ulna" + side], p).T
    tip = _bend(s, -x * sign, -1.55, -.035, 140., ease=.16)
    return {"Span Triceps" + side: root, "Humerus" + side: 1. - root - tip, "Ulna" + side: tip}


def _surface(name, side, ulna, sign):
    mesh = bpy.data.objects[name + side.upper()].data
    xyz = _array(mesh.vertices, "co", 3, np.float32) * 1000.
    x, s, z = _frame(ulna, xyz).T
    mask = (np.abs(z) < 15.) & (s > -73.) & (s < (6 if name == "Ulna" else 25))
    return np.column_stack((-sign * x[mask], s[mask]))


def _profile(theta, *sections):
    """Intersect radial rays with the convex hull of the rotated sections."""
    normals = np.linspace(-np.pi, np.pi, 240, endpoint=False)
    support = np.zeros_like(normals)
    for points, turn, clearance in sections:
        axes = np.stack((np.cos(normals - turn), np.sin(normals - turn)))
        support = np.maximum(support, (points @ axes).max(axis=0) + clearance)
    projection = np.cos(theta[:, None] - normals)
    return np.min(np.where(projection > 0., support / np.maximum(projection, 1.e-8), np.inf), axis=1)


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    ulna = rig.data.bones["Ulna" + side]
    humerus = rig.data.bones["Humerus" + side]
    hx, y, hz = _frame(humerus, p).T
    x, s, z = _frame(ulna, p).T
    angle = np.arctan2(s, -x * sign)
    radius = np.hypot(s, x)
    hu = _surface("Humerus", side, ulna, sign)
    ul = _surface("Ulna", side, ulna, sign)
    # Both margins must follow the same radial correction as the centre.
    # Fading it with width leaves two raised fins along the tendon.
    gain = _ramp(-1.60, -1.23, angle) * _ramp(-108., -83., s) * _ramp(.03, -.34, angle)
    keep = gain > 0.
    phi = angle[keep]
    tip = weights["Ulna" + side][keep]
    # Outer radius of the unbent tendon sheet at each angular section.
    sheet = (abs(z) < 29.) & (s > -92.)
    section = np.column_stack((-sign * x[sheet], s[sheet]))
    envelope = _profile(phi, (section, 0., 0.))
    ratio = radius[keep] / envelope
    move = np.column_stack((-sign * np.cos(phi), np.sin(phi), np.zeros_like(phi)))

    # Pull the belly distally and narrow its cross section. Blend out the
    # pull where the sheet starts following the elbow profile.
    mask = _ramp(72., 212., y) * _ramp(-30., -108., s) * (1. - .8 * gain)
    draw = np.column_stack((-.095 * hx, np.full_like(y, 14.), -.14 * (hz + 10.)))
    draw = (mask[:, None] * draw) @ np.asarray(humerus.matrix_local)[:3, :3].T

    # Extend the supporting hull up to the stretched belly so the tendon
    # takes a straight path to the olecranon without dipping into the fossa.
    upper = section[section[:, 1] < -73.] + (-3., 0.)
    clearance = 2.4 * _ramp(8., 25., abs(z[keep])) * _ramp(-.25, -.78, phi)
    basis = np.asarray(ulna.matrix_local)[:3, :3]
    for deg in (35, 70, 105, 140):
        alpha = np.deg2rad(deg)
        phase = 2. * np.arctan2(tip * np.sin(alpha / 2.), 1. - tip + tip * np.cos(alpha / 2.))
        goal = _profile(phi + phase, (hu, 0., 6.), (ul, alpha, 3.), (upper, 0., 0.))
        change = ((goal + clearance) * ratio**.87 - radius[keep]) * gain[keep] * min(1., deg / 60.)
        shift = move * change[:, None]
        shift[:, 2] = -(z[keep] + 1.) * gain[keep] * alpha * .065
        result = p + draw * (deg / 140.)
        result[keep] += shift @ basis.T
        shape = key(obj, "Tendon " + str(deg), result)
        drive(shape, rig, ulna.name, "Z", f"max(0,1-abs({-sign/np.deg2rad(35):.7f}*angle-{deg//35}))")

    _long_head(obj, p, rig, humerus, side, sign, sign * hx, y, hz)


def _long_head(obj, p, rig, humerus, side, sign, x, y, z):
    """Let the scapular tendon straighten from the glenoid to the muscle belly."""
    basis = np.asarray(humerus.matrix_local)[:3, :3]
    medial, anterior = sign * basis[:, 0], basis[:, 2]

    # The long head is separate from the lateral head up to about 78 mm.
    # Reduce its radius with actual elongation about its fitted centreline.
    free = _ramp(14., 28., y) * _ramp(92., 55., y) * _ramp(4., 11., x)
    radial = (x - 32. + .18 * y)[:, None] * medial + (z + 16. + .2 * y)[:, None] * anterior
    stretch = key(obj, "Tendon stretch", p - .25 * free[:, None] * radial)
    drive_length(stretch, rig, "Span Triceps" + side, "4*(1-1/sqrt(max(1,length_ratio)))")

    def correction(label, delta, formula, *, depth=False, length=False):
        driver = key(obj, label, p + delta).driver_add("value").driver
        # Normalize distances by a humeral reference so rig scale cancels.
        for variable, start, end in (("w", "Humerus", "Triceps guide"),
                                     ("a", "Insertion Triceps", "Triceps guide"),
                                     ("b", "Insertion Triceps", "Triceps guide Z")):
            if variable == "b" and not depth:
                continue
            var = driver.variables.new()
            var.name, var.type = variable, "LOC_DIFF"
            for target, bone in zip(var.targets, (start, end)):
                target.id, target.bone_target = rig, bone + side
        if length:
            var = driver.variables.new()
            var.name, var.type = "length_ratio", "TRANSFORMS"
            target = var.targets[0]
            target.id, target.bone_target = rig, "Span Triceps" + side
            target.transform_type, target.transform_space = "SCALE_Y", "LOCAL_SPACE"
        driver.expression = formula

    # Allow transverse shear where the two heads would otherwise cross.
    lift = _ramp(4., 10., x) * np.clip((y - 14.) / 65., 0., 1.) * _ramp(145., 45., y)
    reach = "a/max(w,1e-6)*.144"
    glide = f"min(1,max(0,({reach}-.122)*18))"
    correction("Long head glide", lift[:, None] * (38. * medial - 13. * anterior), glide)

    # Under axial roll the shortened head passes behind the lateral head.
    long = _ramp(3., 12., x) * _ramp(10., 27., y) * _ramp(85., 40., y)
    lateral = _ramp(4., 2., x) * _ramp(56., 16., y)
    correction("Head separation", (5.12 * lateral - 16. * long)[:, None] * anterior,
               glide + "*min(1,max(0,(1.19-length_ratio)*8))", length=True)

    # The opposite roll can take the chord through the humeral head.
    # Allow a shallow turn at the shoulder, leaving both ends fixed.
    mask = _ramp(3., 13., x) * _ramp(14., 37., y) * _ramp(107., 35., y)
    clearance = f"min(1,max(0,({reach}-.117)*22))*min(1,max(0,(.164-b/max(w,1e-6)*.144)*30))"
    correction("Humeral clearance", mask[:, None] * (13. * medial + 3. * anterior), clearance, depth=True)

    # As the glenoid recedes, slide the lateral head along the posterior
    # shaft to make room for the taut tendon. Keep the compressed case
    # under Head separation and leave the common distal sheet untouched.
    slip = _ramp(6., 0., x) * _ramp(84., 26., y)
    correction("Axillary slip", slip[:, None] * (-15. * medial + 12. * basis[:, 1]),
               glide + "*min(1,max(0,(length_ratio-1.065)*11))", length=True)

    # Unload the long transverse shear under tension. Preserve a short
    # posterior turn over the humeral head and restore the full detour
    # when the origin rolls across to the far side of the shaft.
    taut = f"min(1,max(0,(length_ratio-1.15)*6))*min(1,max(0,(.18-{reach})*85))"
    support = _ramp(1., 26., y) * _ramp(76., 33., y) * _ramp(4., 12., x)
    shift = lift[:, None] * (-28. * medial + 8. * anterior) - support[:, None] * (6. * anterior)
    correction("Axillary glide", shift, glide + "*" + taut, length=True)
    # Make the short turn at the humeral head, ahead of the long
    # straight segment. Leave the glenoid end and the belly free.
    turn = _ramp(4., 12., x) * _ramp(13., 29., y) * _ramp(83., 32., y)
    shift = -mask[:, None] * (7. * medial + 7.5 * anterior)
    shift -= turn[:, None] * (9. * medial + 4. * basis[:, 1] + 5. * anterior)
    correction("Axillary support", shift,
               f"{clearance}*{taut}*min(1,max(0,({reach}-.145)*68))", depth=True, length=True)
