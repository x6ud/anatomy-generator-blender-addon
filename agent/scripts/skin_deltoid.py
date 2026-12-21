"""Shoulder cap between the clavicle, scapular spine and deltoid tuberosity."""

import bpy
import numpy as np

import deltoid_fit
from attachments import _ramp
from skin_elbow import _frame
from skin_fit import diffuse, posed_frame
from skin_keys import drive, key, rotation
from skin_spans import install


# Clavicular, two acromial and spinal lanes, separated by three sculpt cuts.
# Each entry gives the rest origin and insertion in the mirrored arm frame.
_FIBRES = (
    ("Anterior", "Clavicle-X", (18, -59, 32), (-26, 142, -7)),
    ("Middle front", "ScapulaBlade", (-24, -46, 12), (-23, 143, -9)),
    ("Middle rear", "ScapulaBlade", (-16, -43, -18), (-21, 143, -13)),
    ("Posterior", "ScapulaBlade", (75, -10, -38), (-18, 142, -17)),
)


def _fibres(rig):
    """Move each belly towards its own chord while retaining the arch's roll."""
    frames, links = [], []
    for side, sign in ((".l", 1.), (".r", -1.)):
        bone = rig.data.bones["Humerus" + side]
        axes = np.asarray(bone.matrix_local)[:3, :3].T
        scale = (bone.length / .290) * np.array((sign, 1., 1.))
        for label, parent, origin, tip in _FIBRES:
            name = "Deltoid " + label + side
            a, b = 1000. * np.asarray(bone.head_local) + (np.array([origin, tip]) * scale) @ axes
            short = .07 * (b - a)
            frames.extend((
                ("Origin " + name, parent + side, a, a + short, False),
                ("Insertion " + name, "Humerus" + side, b, b + short, False),
                (name, "Deltoid" + side, (a + b) / 2., b, True),
            ))
            links.append((name, "LeftArm" if side == ".l" else "RightArm"))
    install(rig, (), frames=frames)
    for name, arm in links:
        # Half the forward projection of the shaft goes to each anchor.
        # The second constraint scales the first by (1 - share), so divide
        # it out. This leaves the original arch intact in pure abduction.
        share = "max(0.,w*x+y*z)"
        for anchor, influence in (("Origin ", f"{share}/(1.-{share})"), ("Insertion ", share)):
            constraint = rig.pose.bones[name].constraints.new("COPY_LOCATION")
            constraint.target, constraint.subtarget = rig, anchor + name
            constraint.owner_space = constraint.target_space = "POSE"
            driver = constraint.driver_add("influence").driver
            for channel in "WXYZ":
                rotation(driver, rig, channel.lower(), arm, channel, "QUATERNION")
            driver.expression = influence


def helpers(rig):
    """A half-angle frame keeps the middle of the cap off the rotation axis."""
    layer = rig.data.collections.get("Muscle Deform") or rig.data.collections.new("Muscle Deform")
    layer.is_visible = False
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones
    for side in (".l", ".r"):
        arm = edit["Humerus" + side]
        cap = edit.new("Deltoid" + side)
        cap.head = arm.head
        cap.tail = arm.head.lerp(arm.tail, .21)
        cap.roll = arm.roll
        cap.parent = edit["ScapulaBlade" + side]
        cap.use_deform = True
        cap.inherit_scale = "NONE"
        for group in list(cap.collections):
            group.unassign(cap)
        layer.assign(cap)
    bpy.ops.object.mode_set(mode="OBJECT")
    _fibres(rig)
    for side in (".l", ".r"):
        cap = rig.pose.bones["Deltoid" + side]
        # The normalised sum with the identity quaternion gives half of
        # the arm rotation. Bias the hemisphere towards forward elevation
        # so the 180 degree joint stop cannot switch to the opposite arc.
        arm = "LeftArm" if side == ".l" else "RightArm"
        cap.rotation_mode = "QUATERNION"
        # During forward elevation let the shaft roll under the cap.
        # Multiply the arm quaternion by (1, 0, -roll, 0) on the right,
        # then add the norm to W to obtain the rotation bisector.
        # The cap must shed more shaft twist on a combined forward
        # and lateral swing, or its anterior fibres fold under the lip.
        sign = 1. if side == ".l" else -1.
        roll = f"(w*y*min(1.,max(0.,5.*w*x))*(1.55+max(0.,{50.*sign}*x*z-19.)))"
        components = (f"w+y*{roll}", f"x+z*{roll}", f"y-w*{roll}", f"z-x*{roll}")
        for i, component in enumerate(components):
            driver = cap.driver_add("rotation_quaternion", i).driver
            for channel in "WXYZ":
                rotation(driver, rig, channel.lower(), arm, channel, "QUATERNION")
            offset = f"sqrt(1.+{roll}*{roll})+" if not i else ""
            driver.expression = f"{offset}({component})*(-1. if w+.12*x<0. else 1.)"


def _coordinates(obj, p, rig):
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    bone = rig.data.bones["Humerus" + side]
    # Medial, distal, anterior in mm on a reference 290 mm humerus.
    scale = np.array((sign, 1., 1.)) * (.290 / bone.length)
    return side, bone, _frame(bone, p) * scale, scale


def _positive(x, width):
    """Round the transition through zero to avoid a ridge on the shoulder."""
    return .5 * (x + np.sqrt(x*x + width*width))


def weights(obj, p, rig):
    side, bone, q, _ = _coordinates(obj, p, rig)
    u, v, w = q.T
    # Grade rotation around the shoulder, then down the shaft. A radial
    # component lets the superficial fibres pass over the humeral head.
    medial = _positive(u, 14.)
    y = v - .55 * medial
    radius = np.sqrt(50.**2 + u*u + w*w)
    angular = (np.arctan2(y, radius) + 1.14) / 2.49
    along = np.clip(.48 * angular + .52 * (y + 52.) / 190., 0., 1.)
    radial = np.linalg.norm(q, axis=1) - .63 * medial
    t = .64 * along + .36 * np.clip((radial - 36.) / 101., 0., 1.)

    # Pin the oblique spine of the scapula and the anterior clavicular lip.
    t *= 1. - _ramp(-48., 42., u) * _ramp(66., -43., y) * _ramp(52., 0., w)
    t *= 1. - _ramp(-6., -57., v + .55 * (medial - u)) * _ramp(54., 26., w) * _ramp(-34., 3., u)
    t = np.minimum(1., t + .028 * _ramp(48., 140., v))

    # The rear sheet passes a pivot behind the socket before joining
    # the shaft. Bias its rotation towards one third of the upper arm.
    socket = np.exp(-((u - 5.)**2 + (v - 6.)**2 + (w + 43.)**2) / (2. * 38.**2))
    t += .6 * socket * _ramp(.04, .28, t) * (1. / 3. - t)

    t = deltoid_fit.spread(obj.data, q, t)
    distal = np.maximum(0., 2. * t - 1.)
    base = np.maximum(0., 1. - 2. * t)
    clavicle = base * _ramp(-4., 22., w) * _ramp(-33., 0., u)
    cap = 1. - distal - base
    # Transfer smoothly across the three cuts. The posterior sheet has
    # room to straighten, the anterior lip stays near the shared tendon.
    theta = np.degrees(np.arctan2(w, -u))
    cuts = [_ramp(19., -19., theta - np.interp(v, *np.transpose(path)))
            for path in deltoid_fit.GROOVES]
    lanes = np.column_stack((1. - cuts[0], cuts[0] - cuts[1], cuts[1] - cuts[2], cuts[2]))
    free = _ramp(-53., 32., v - .42 * u) * _ramp(138., 78., v)
    free *= .2 + .8 * _ramp(4., 59., np.hypot(u, w))
    share = diffuse(obj.data, lanes * free[:, None], 32)
    share *= (.037, .046, .094, .165) * (cap * (2. - cap))[:, None]
    return {bone.name: distal, "Clavicle-X" + side: clavicle, "ScapulaBlade" + side: base - clavicle,
            "Deltoid" + side: cap - share.sum(axis=1),
            **{"Deltoid " + row[0] + side: weight for row, weight in zip(_FIBRES, share.T, strict=True)}}


def correctives(obj, p, rig, weights):
    side, bone, q, scale = _coordinates(obj, p, rig)
    # The chord frames inherit the cap's rotation. Only their translations
    # differ, so the fitted arch can still use the same inverse rotation.
    cap = sum(w for name, w in weights.items() if name.startswith("Deltoid"))
    distal = weights[bone.name]
    t = distal + .5 * cap
    belly = (4. * t * (1. - t))[:, None]

    axes = np.asarray(bone.matrix_local)[:3, :3].T
    shifts = {}

    def add(name, offset, expression, channels="WXZ"):
        shifts[name] = belly * offset
        delta = (shifts[name] / scale) @ axes
        shape = key(obj, name, p + delta)
        drive(shape, rig, "Deltoid" + side, channels, expression, "QUATERNION")

    # Square the bisector quaternion to recover the arm swing. Saturate
    # translation before the shortening side folds over the acromion.
    forward = "max(0., 2*w*x)"
    lateral = "2*w*z" if side == ".l" else "-2*w*z"
    outward = f"max(0., {lateral})"
    u, v, w = q.T
    lift = (t - .81) * 59.
    medial, back = _positive(u, 12.), _positive(-w, 12.)
    add("Side raise", np.column_stack((-36. - .27 * medial, lift - .30 * medial, .19 * w)),
        f"min(.84, {outward})")
    add("Forward raise", np.column_stack((.06 * u, lift - .30 * back, 32. + .27 * back)),
        f"min(.70, {forward})")
    # Restore thickness mainly at high elevation without moving either end.
    add("Shoulder arch", q * (.16, 0., .145), f"4*w*w*(.56*{forward}*x*x + .8*{outward}*z*z)")

    # With the arm across the body the distal posterior fibres slide
    # laterally, clearing the stationary edge along the scapular spine.
    # A rolled shaft can press onto the same edge even before adduction.
    sign = 1. if side == ".l" else -1.
    twist = f"min(1.,max(0.,({-2. * sign}*w*y*(2*w*w-1.)-.335)*12.))"
    posterior = _ramp(-58., 87., u) * _ramp(16., -44., w)
    add("Posterior glide", posterior[:, None] * (-82., 0., -12.),
        f"max(max(0.,-({lateral}))*min(1.,.64+{forward}),.34*{twist}*min(1.,max(0.,-22.*w*x)))", "WXYZ")

    # Bake residuals after accounting for the four continuous corrections
    # and the dual-quaternion skinning that Blender applies after shape keys.
    proximal = v - .54 * u
    free = 1. - .85 * _ramp(-24., -47., proximal) * _ramp(46., 28., w)
    support = _ramp(-47., 19., proximal) * _ramp(139., 92., v)
    detail = deltoid_fit.relief(obj.data, q)
    for front, label, channel, other in (
            (False, "Side", "z" if side == ".l" else "-z", "x"),
            (True, "Forward", "x", "z")):
        for degrees in (50, 100, 150, 180):
            target = deltoid_fit.fit(obj.data, q, degrees, front)
            angle = np.deg2rad(degrees)
            delta = _unskin(target, distal, cap, angle, front) - q
            amount = np.sin(.5 * angle)
            lift = shifts[label + " raise"] * min(.70 if front else .84, amount)
            lift += shifts["Shoulder arch"] * amount**3 * (.56 if front else .8)
            delta -= lift
            if not front:
                # On the short side, spread the belly across the arm instead
                # of letting the anterior lip double back onto the acromion.
                pressure = support * _ramp(40., 155., degrees)
                delta[:, 0] -= 16. * pressure * _ramp(0., -60., u)
                delta[:, 2] += .19 * pressure * w + 9. * support * _ramp(92., 158., degrees)
            # Evaluate the whole posed target, including the bulge and
            # attachment masks, before distributing compression across it.
            # Undo the exact dual-quaternion rotation after relaxation.
            posed = _unskin(q + lift + free[:, None] * delta, distal, cap, -angle, front)
            posed = deltoid_fit.relax(obj.data, q, posed, degrees, detail, front)
            delta = _unskin(posed, distal, cap, angle, front) - q - lift
            shape = key(obj, f"{label} {degrees}", p + (delta / scale) @ axes)
            drive(shape, rig, "Deltoid" + side, "WXYZ", _influence(channel, other, degrees), "QUATERNION")

    # On a high lateral lift with opposing roll the distal rear edge
    # can double back over the belly. Unroll it towards the shaft and
    # spread the shortening over the outer wall, clear of the insertion.
    rear = _ramp(6., 82., v) * _ramp(144., 87., v) * _ramp(32., -32., w) * _ramp(18., -36., u)
    wall = _ramp(-55., 36., v) * _ramp(142., 55., v) * _ramp(40., -12., u) * _ramp(-48., 12., w)
    delta = rear[:, None] * (15., -6., 6.) + .23 * wall[:, None] * q * (1., 0., .65)
    arm = "LeftArm" if side == ".l" else "RightArm"
    posterior_roll = delta
    shape = key(obj, "Posterior roll", p + (posterior_roll / scale) @ axes)
    drive(shape, rig, arm, "XZ",
          f"min(1.,max(0.,{-4.8 * sign}*x*z))*min(1.,max(0.,(z*z-.30)*4.))", "QUATERNION")

    # With the forearm overhead the shaft rolls underneath the anterior
    # sheet. Carry the deep side across the tendon, leaving the acromion
    # and the insertion untouched. x*z-w*y is the transverse component
    # of the rotated shaft frame, mirrored on the right.
    cover = _ramp(-20., 56., v) * _ramp(131., 63., v) * _ramp(-28., 17., w) * _ramp(74., 3., w)
    coverage = cover[:, None] * (-18. * sign, -1., -13.)
    shape = key(obj, "Anterior coverage", p + coverage)
    drive(shape, rig, arm, "WXYZ",
          f"min(1.,max(0.,{2.9 * sign}*(x*z-w*y)-.36))*min(1.,max(0.,2.6*(x*x+z*z)-.86))", "QUATERNION")

    # Near full forward elevation a roll also contributes to the lateral
    # quaternion component. Release the duplicate lift on the front and
    # carry the tip around the shaft instead of crushing the distal lip.
    lateral = _ramp(-40., 4., w) * _ramp(-90., -8., u)
    tip = np.exp(-.5 * np.sum(((q - (-38., 104., 15.)) / (30., 26., 34.))**2, axis=1))
    tip *= _ramp(142., 114., v)
    delta = -.52 * lateral[:, None] * shifts["Side raise"] + tip[:, None] * (8., 0., -20.)
    shape = key(obj, "Overhead roll", p + (delta / scale) @ axes)
    drive(shape, rig, arm, "XZ",
          f"abs(z)*min(1.,max(0.,(x*x-.46)*5.))*min(1.,max(0.,({sign}*x*z-.2)*7.))", "QUATERNION")

    # With a rolled, abducted shaft, both raise keys push the deep face
    # through the biceps. Release the overlapping components together.
    # z*(w+.12*x) distinguishes the two arcs without a quaternion sign jump.
    release = -.38 * shifts["Forward raise"] - .35 * shifts["Side raise"]
    shape = key(obj, "Axial release", p + 1.17 * ((release / scale) @ axes - .83 * coverage))
    drive(shape, rig, arm, "WXZ",
          f"min(1.,max(0.,({sign}*x*z-.285)*11.5))*min(1.,max(0.,{40. * sign}*z*(w+.12*x)))"
          "*min(1.,max(0.,(.605-x*x)*10.))", "QUATERNION")

    # In full forward elevation the rear edge is already being carried
    # across the body by the posterior glide. Release the roll at its tip.
    release = -posterior_roll - .14 * _ramp(20., 65., v)[:, None] * shifts["Posterior glide"]
    shape = key(obj, "Posterior release", p + (release / scale) @ axes)
    driver = shape.driver_add("value").driver
    rotation(driver, rig, "swing", "Deltoid" + side, "Z", "QUATERNION")
    for axis in "XZ":
        rotation(driver, rig, axis.lower(), arm, axis, "QUATERNION")
    driver.expression = (f"min(1.,max(0.,(z*z-.485)*9.))*min(1.,max(0.,{-5. * sign}*swing))"
                         f"*min(1.,max(0.,({-sign}*x*z-.20)*6.))")

    # Forward elevation with positive roll shortens the lateral wall.
    overlap = .245 * shifts["Side raise"] + .15 * shifts["Forward raise"]
    shape = key(obj, "Forward release", p - (overlap / scale) @ axes)
    drive(shape, rig, arm, "XYZ",
          f"max(min(1.,max(0.,({sign}*x*z-.19)*14.))*min(1.,max(0.,(x*x-.57)*7.)),"
          f"min(1.,max(0.,({-sign}*x*y-.33)*10.))*min(1.,max(0.,{sign}*x*z*6.)))", "QUATERNION")

    # At the inward rotation stop the lower part of the posterior sheet
    # slides farther than its scapular origin. Spread that travel down
    # the shaft without displacing the spine or the tuberosity.
    slide = _ramp(10., -48., w) * _ramp(-50., 30., v - .50 * u) * _ramp(125., 65., v)
    delta = slide[:, None] * (-11., 0., 3.)
    shape = key(obj, "Posterior slide", p + (delta / scale) @ axes)
    drive(shape, rig, "Deltoid" + side, "WXYZ", f"{twist}*min(1.,max(0.,1.-4.8*w*x))", "QUATERNION")

    # In high oblique elevation the lateral and forward lifts compress
    # the distal sheet together. Draw it back towards the shaft while
    # allowing the upper lip to spread over the acromion.
    lower = _ramp(36., 108., v) * _ramp(149., 117., v) * _ramp(-35., 4., w)
    upper = np.exp(-.5 * np.sum(((q - (-16., -44., 10.)) / (12., 12., 13.))**2, axis=1))
    delta = lower[:, None] * (8., -4., -1.) + upper[:, None] * (-4., 0., 1.)
    shape = key(obj, "Oblique lift", p + (delta / scale) @ axes)
    drive(shape, rig, arm, "XYZ",
          f"min(1.,max(0.,({sign}*x*z-.23)*9.))*min(1.,max(0.,(z*z-.44)*6.))"
          "*min(1.,max(0.,(.32-abs(y))*10.))", "QUATERNION")

    _close_groove(obj, rig, side, p, q / scale)

    # The shaft can swing behind the torso even in a high Euler pose.
    # Sample the skinned motion before the seam, including the native
    # shoulder constraints. The distal skin frame gives the shaft rotation.
    posed, inverse = posed_frame(obj, p, rig, {arm: (145., 60. * sign, 80. * sign)})
    basis = axes * scale[:, None]
    shaft = basis @ np.linalg.inv(inverse[np.argmax(distal)]) @ np.linalg.inv(basis)
    offset = deltoid_fit.rear_glide(q, q + (posed - p) @ basis.T, shaft)
    delta = np.einsum("nij,nj->ni", inverse, (offset / scale) @ axes)
    shape = key(obj, "Scapular compression", p + delta)
    drive(shape, rig, "Deltoid" + side, "XZ",
          f"min(1.,max(0.,(-x-.12)*11.))*min(1.,max(0.,({-sign}*z-.15)*8.))", "QUATERNION")


def _close_groove(obj, rig, side, p, local):
    """Let the anterior lip follow the two ends of the deltopectoral groove."""
    arm = "LeftArm" if side == ".l" else "RightArm"
    sign = 1. if side == ".l" else -1.
    mirror = np.array((sign, 1., 1.))
    # Mask the top of the clavicle and the posterior fibres in humerus
    # space. The lower patch ends before the deltoid tuberosity.
    _, distal, anterior = local.T
    free = _ramp(-68., -39., distal) * _ramp(123., 36., distal) * _ramp(0., 34., anterior)

    def lip(name, center, radii, motion, expression, mask=1.):
        offset = (p * mirror - center) / radii
        influence = free * mask * np.exp(-np.sum(offset**2, axis=1))
        shape = key(obj, name, p + influence[:, None] * (mirror * motion))
        drive(shape, rig, arm, "WXYZ", expression, "QUATERNION")

    # Taper forward glide at the overhead stop as the pectoral edge
    # travels with the shaft. Products of quaternion components keep
    # the displacement continuous across a change of hemisphere.
    lip("Deltopectoral origin", (136, -9, 1412), (47, 40, 54), (-12., -11., 8.),
        "min(1.,max(0.,1.95*(x*x+z*z)-.42))*min(1.,max(0.,1.-1.6*x*x+8.*w*w))")
    lower = (173, -15, 1366)
    radii = (53, 56, 56)
    lip("Anterior fold", lower, radii, (-15., -8., -22.),
        "min(1.,max(0.,2.45*x*x+.38*w*x-.42-1.7*z*z))*min(1.,12*w*w)", _ramp(-54., 22., distal))
    lip("Forward roll", lower, radii, (-3., 2., -13.),
        f"min(1.,max(0.,{-3.6 * sign}*x*y-.11)*max(0.,min(1.,3.*w*x)))*min(1.,10*w*w)")


def _unskin(target, distal, cap, angle, forward):
    """Undo the rotation of each vertex about the shoulder in a pure lift."""
    # Scalar and axial components of the weighted rotation quaternion.
    real = 1. - distal - cap + distal * np.cos(.5 * angle) + cap * np.cos(.25 * angle)
    axial = distal * np.sin(.5 * angle) + cap * np.sin(.25 * angle)
    phase = 2. * np.arctan2(axial, real)
    axis = 2 if forward else 0
    c, s = np.cos(phase), np.sin(phase) * (1. if forward else -1.)
    out = target.copy()
    out[:, axis] = c * target[:, axis] - s * target[:, 1]
    out[:, 1] = s * target[:, axis] + c * target[:, 1]
    return out


def _influence(channel, other, degrees):
    # The support bone already carries half the elevation. Read its swing
    # about the sampled axis and taper the correction on oblique poses.
    angle = f"({np.rad2deg(4.):.9f}*atan2({channel},w))"
    low = degrees - (30 if degrees == 180 else 50)
    high = degrees + (30 if degrees >= 150 else 50)
    weight = f"max(0.,min(1.,({angle}-{low})/{degrees-low}.,({high}-{angle})/{high-degrees}.))"
    return weight + f"*max(0.,1.-2.7*(y*y+{other}*{other}))"
