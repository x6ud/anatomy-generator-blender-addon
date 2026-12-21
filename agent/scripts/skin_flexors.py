"""Anterior upper arm spans for the proportioned sculpture."""

import numpy as np

from attachments import _islands, _ramp
from skin_keys import contract, drive, drive_length, key
import skin_spans


# Long-head centreline from the shaft, over the tubercles and across
# the humeral head to the glenoid. Coordinates are in the humerus frame.
_LONG_PATH = np.array([(-23., 86., 23.), (-22., 40., 19.), (-22., 0., 28.),
                       (-17., -20., 18.), (-6., -29., 4.), (19., -25., -2.)])
_GROOVE = np.array((-25., 0., 25.))


def helpers(rig):
    """Route the two scapular origins separately to the upper arm."""
    def anchor(name, xyz):
        bone = rig.data.bones[name + ".l"]
        frame = np.asarray(bone.matrix_local)
        return 1000. * frame[:3, 3] + frame[:3, :3] @ np.asarray(xyz)

    # Shared reference points follow the humerus, independent of forearm twist.
    frames = []
    for side in (".l", ".r"):
        humerus = rig.data.bones["Humerus" + side]
        axes = np.asarray(humerus.matrix_local)[:3, :3]
        for label, axis in (("O", np.zeros(3)), ("X", axes[:, 0]), ("Z", axes[:, 2])):
            start = 1000. * (np.asarray(humerus.tail_local) + .35 * humerus.length * axis)
            frames.append(("Humeral reference " + label + side, humerus.name, start, start + (0., 0., 8.), False))

        # Locate each scapular insertion relative to the humeral head,
        # independently of the shoulder girdle and the rig's world transform.
        sign = 1. if side == ".l" else -1.
        center = 1000. * np.asarray(humerus.head_local)
        for label, delta in (("X", (100., 0., 0.)), ("Y", (0., 100., 0.)),
                             ("Z", (0., 0., 100.)), ("Groove", _GROOVE)):
            point = center + axes @ (np.asarray(delta) * (sign, 1., 1.))
            frames.append(("Bicipital " + label + side, humerus.name, point, point + (0., 0., 8.), False))
    skin_spans.install(rig, [
        ("Biceps", "Humerus.", anchor("Humerus", (-12, 72, 28)), "Radius.", anchor("Ulna", (-3, 49, 15))),
        ("Brachialis", "Humerus.", anchor("Humerus", (-18, 157, 0)), "Ulna.", anchor("Ulna", (-3, 26, 4))),
        ("Long tendon", "Humerus.", anchor("Humerus", _LONG_PATH[0]),
         "ScapulaBlade.", anchor("Humerus", _LONG_PATH[-1])),
        ("Short tendon", "Humerus.", anchor("Humerus", (1, 86, 32)),
         "ScapulaBlade.", anchor("Humerus", (24, -41, 18))),
    ], frames=frames)


def _local(obj, p, rig):
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    base = rig.data.bones["Humerus" + side]
    frame = np.asarray(base.matrix_local)
    scale = base.length / .290
    x, y, z = (((p - 1000. * frame[:3, 3]) / scale) @ frame[:3, :3]).T
    return side, sign, base, scale, sign * x, y, z


def weights(obj, p, rig):
    side, _, base, _, x, y, _ = _local(obj, p, rig)
    if obj["anatomy"] == "Brachialis":
        span = _ramp(202., 301., y)
        end = .16 * _ramp(301., 315., y)
        return {base.name: 1. - span, "Span Brachialis" + side: span - end, "Ulna" + side: end}

    # The two paths merge into a continuous sheet above the belly.
    # Blend across its width before the islands meet.
    short = max(_islands(obj.data, y < 68.), key=lambda ids: x[ids].mean())
    origin = _ramp(93., 38., y)
    span = _ramp(103., 279., y)
    end = .16 * _ramp(310., 334., y)
    fields = {base.name: 1. - span - origin, "Span Biceps" + side: span - end, "Radius" + side: end}
    branch = np.zeros_like(y)
    branch[short] = 1.
    mix = _ramp(47., 82., y)
    share = branch * (1. - mix) + _ramp(-28., 6., x) * mix
    # A shared component restrains scissoring on combined lift and roll.
    fields["Span Short tendon" + side] = origin * (.11 + .62 * share)
    fields["Span Long tendon" + side] = origin * (.89 - .62 * share)
    return fields


def _track(obj, p, rig, weights, side, base):
    """Cancel the transverse insertion motion in the belly, retaining it at the tendon."""
    name = ("Brachialis" if obj["anatomy"] == "Brachialis" else "Biceps") + side
    span = rig.data.bones["Span " + name]
    along = np.asarray(span.matrix_local)[:3, 1]
    t = ((.001 * p - np.asarray(span.head_local)) @ along) / span.length
    tip = "Insertion " + name
    origin = "Humeral reference O" + side
    for label, index in (("X", 0), ("Z", 2)):
        marker = "Humeral reference " + label + side
        width = (rig.data.bones[marker].head_local - rig.data.bones[origin].head_local).length
        axis = np.asarray(base.matrix_local)[:3, index]
        # Return linearly to the insertion to keep the free tendon straight.
        start = .76 if name.startswith("Biceps") else .70 if index == 0 else .57
        fade = _ramp(start - .14, start + .14, t)
        free = np.maximum(0., .99 - t) * start / (.99 - start)
        support = weights[span.name] * (t + fade * (free - t))
        shape = key(obj, "Humeral tracking " + label, p - 1000. * width * support[:, None] * axis)
        shape.slider_min = -1.
        driver = shape.driver_add("value").driver
        for var_name, bones in (("a", (origin, tip)), ("b", (marker, tip)), ("w", (origin, marker))):
            var = driver.variables.new()
            var.name, var.type = var_name, "LOC_DIFF"
            for target, bone in zip(var.targets, bones):
                target.id = rig
                target.bone_target = bone
        # The law of cosines projects the tip onto the chosen humeral axis.
        # Normalize by the live marker spacing to cancel rig scale.
        rest = np.dot(np.asarray(span.tail_local - base.tail_local), axis) / width
        driver.expression = f"(a*a-b*b)/max(2*w*w,1e-12)+.5-({rest:.9f})"


def _distance(driver, rig, name, a, b):
    var = driver.variables.new()
    var.name, var.type = name, "LOC_DIFF"
    for target, bone in zip(var.targets, (a, b)):
        target.id, target.bone_target = rig, bone


def _shoulder(obj, p, rig, side, x, y, z, offset):
    """Unroll the long tendon as its glenoid attachment approaches the groove."""
    long, short = sorted(_islands(obj.data, y < 68.), key=lambda ids: x[ids].mean())
    # The path turns back on itself on the Y axis. Use an oblique coordinate
    # which increases monotonically towards the glenoid on both sides of the bend.
    direction = np.array((.60, -.72, -.32))
    levels = _LONG_PATH @ direction
    along = np.column_stack((x, y, z)) @ direction
    t = np.clip((along - levels[0]) / (levels[-1] - levels[0]), 0., 1.)
    center = np.column_stack([np.interp(along, levels, col) for col in _LONG_PATH.T])
    chord = _LONG_PATH[0] + t[:, None] * (_LONG_PATH[-1] - _LONG_PATH[0])
    # Keep clearance at the glenoid rim as the tendon straightens.
    chord[:, 0] -= 4. * _ramp(0., 19., x)
    support = np.zeros_like(y)
    support[long] = _ramp(67., 47., y[long])
    delta = (chord - center) * support[:, None]
    shape = key(obj, "Bicipital groove", p + offset(*delta.T))
    shape.slider_min = -.42
    driver = shape.driver_add("value").driver
    head = "Humerus" + side
    tip = "Insertion Long tendon" + side
    _distance(driver, rig, "a", "Bicipital Groove" + side, tip)
    _distance(driver, rig, "b", head, tip)
    # The two humeral frames differ slightly on the proportioned skeleton.
    bones = rig.data.bones
    insertion = bones[tip].head_local
    origin = bones[head].head_local
    rest = (bones["Bicipital Groove" + side].head_local - insertion).length / (origin - insertion).length
    ratio = f"(a/max(b,1e-6)/{rest:.8f})"
    driver.expression = f"min(.88,.99*(1-{ratio}*{ratio}))"

    def guide(label, branch, mask, shift, expression):
        # Resolve only the coordinates needed by this correction. Each
        # projection uses the live marker separation to cancel rig scale.
        shape = key(obj, label, p + offset(*shift) * mask[:, None])
        driver = shape.driver_add("value").driver
        tip = "Insertion " + branch + " tendon" + side
        _distance(driver, rig, "r", head, tip)
        _distance(driver, rig, "w", head, "Bicipital Y" + side)
        for axis, variable in zip("XYZ", "abc"):
            if axis in expression:
                _distance(driver, rig, variable, "Bicipital " + axis + side, tip)
                term = f"((r*r-{variable}*{variable})/max(2*w*w,1e-10)+.5)"
                expression = expression.replace(axis, term)
        driver.expression = expression

    front = support * _ramp(-27., -4., y) * _ramp(37., 3., y)
    z_axis = bones["Bicipital Z" + side].head_local - origin
    rest_z = (insertion - origin).dot(z_axis) / z_axis.length_squared
    guide("Long tendon glide", "Long", front, (0., 0., -5.), f"(Z-({rest_z:.8f}))/.26")
    medial = support * _ramp(42., -22., y) * _ramp(22., 2., x)
    guide("Long tendon wrap", "Long", medial, (0., -9., 21.),
          "min((X-.15)*8.,(Y+.105)*9.,(.20-Z)*6.)")
    coracoid = np.zeros_like(y)
    t = np.clip((y[short] + 43.) / 111., 0., 1.)
    coracoid[short] = 6.75 * t * (1. - t)**2
    # Clear the front of the head when the coracoid passes laterally.
    guide("Short tendon wrap", "Short", coracoid, (4., 0., 15.),
          "min((-Y+.18)*2.6,max((.18-Z)*3.,min(.4,(.2-X)*1.4,(-Y-.03)*2.)))")


def correctives(obj, p, rig, weights):
    side, sign, base, scale, x, y, z = _local(obj, p, rig)
    frame = np.asarray(base.matrix_local)[:3, :3]

    def offset(dx, dy, dz):
        return scale * np.column_stack(np.broadcast_arrays(sign * dx, dy, dz)) @ frame.T

    _track(obj, p, rig, weights, side, base)
    ulna = rig.data.bones["Ulna" + side]
    if obj["anatomy"] == "Brachialis":
        belly = _ramp(150., 214., y) * _ramp(304., 250., y)
        section = offset(.147 * (x + 14.), -2., 2. + .09 * (z - 4.))
        contract(obj, rig, side, p, section * belly[:, None])
        # Rest the lateral edge against the folded brachioradialis.
        band = _ramp(162., 245., y) * _ramp(320., 276., y) * _ramp(-9., -34., x)
        shift = np.asarray(ulna.matrix_local)[:3, :3] @ np.array((-6. * sign, 6., 1.))
        shape = key(obj, "Lateral contact", p + scale * band[:, None] * shift)
        drive(shape, rig, ulna.name, "Z", f"min(1,max(0,({-sign}*angle-1.)*.86))")
        return

    _shoulder(obj, p, rig, side, x, y, z, offset)

    # The biceps insertion moves with the radius. Use the evaluated length
    # ratio of the Stretch To bone so forearm roll affects both corrections.
    def shorten(name, shift, expression):
        drive_length(key(obj, name, p + shift), rig, "Span Biceps" + side, expression)

    # Distribute shortening along the belly rather than gathering the
    # distal half at the peak. Both tendon insertions stay on their bones.
    # Undo the axial scale applied by skinning to this rest-space shift.
    upper = _ramp(56., 141., y) * _ramp(190., 132., y)
    lower = _ramp(112., 248., y) * _ramp(327., 248., y)
    shorten("Belly redistribution", offset(0., 26. * lower - 19. * upper, 0.),
            "min(1,1.85*(1-length_ratio)/max(.63,length_ratio))")

    # Measured on the closed sculpture at about 35% span shortening.
    # Spread volume over the proximal taper and across the arm, with
    # less anterior projection and almost no lift from the humerus.
    belly = _ramp(60., 132., y) * _ramp(252., 168., y)
    belly *= 1. + .78 * _ramp(168., 127., y)
    section = offset(.108 * (x + 20.), 0., .060 * (z - 4.))
    shorten("Elbow flexion", section * belly[:, None], "min(1,(1-length_ratio)/.35)")

    # The forearm compresses the anterior distal belly in a closed elbow.
    # Spread the cross section medially without lifting the insertion.
    contact = _ramp(161., 237., y) * _ramp(294., 226., y)
    inner = _ramp(0., -46., x) * contact
    spread = _ramp(92., 184., y) * _ramp(271., 219., y)
    dx = 5. * inner + .040 * (x + 33.) * spread
    dz = -.19 * np.maximum(z - 6., 0.) * contact
    shape = key(obj, "Forearm contact", p + offset(dx, 0., dz))
    drive(shape, rig, ulna.name, "Z", f"min(1,max(0,({-sign}*angle-1.42)*1.34))")
