"""Continuous hip attachments across the trochanter and iliotibial tract."""

import bpy
import numpy as np

import skin_knee
from attachments import _ramp
from skin_fit import posed_frame
from skin_keys import drive, key
from skin_legs import _blend
from skin_spans import install
from skin_torso import _mix, _to


# Straight fibre guides end on a sliding patch over the greater trochanter.
_LINES = (
    ("Gluteus maximus", "Pelvis", (32, 99, 928), "Trochanter.", (139, 54, 815)),
    ("Gluteus inferior", "Pelvis", (48, 119, 815), "Femur.", (128, 55, 735)),
    ("Gluteus medius", "Pelvis", (106, 47, 995), "Trochanter.", (146, 44, 850)),
    ("Tensor fasciae latae", "Pelvis", (129, -34, 959), "Trochanter.", (148, 16, 826)),
    ("Iliotibial tract", "Trochanter.", (148, 22, 830), "Femur.", (138, 40, 527)),
)


def helpers(rig):
    # The patch travels with the greater trochanter. Let the shaft rotate
    # under the fascia rather than winding all four insertions around it.
    frames = []
    for side in (".l", ".r"):
        thigh = rig.data.bones["Femur" + side]
        a = 1000. * np.array(thigh.head_local)
        b = 1000. * np.array(thigh.tail_local)
        patch = np.array((144. if side == ".l" else -144., 35., 852.))
        for label, parent, deform in (("Trochanter", "Pelvis", True), ("Gluteal anchor", "Femur" + side, False)):
            frames.append((label + side, parent, patch, patch + .16 * (b - a), deform))
        # Follow the moving tibial attachment, allowing the fascia to
        # slide across the lateral knee instead of coiling with the shin.
        end = np.array((135. if side == ".l" else -135., 47., 412.))
        frames.append(("Tract insertion" + side, "Tibia" + side, end, end + .12 * (b - a), True))
    install(rig, _LINES, frames=frames)
    bpy.ops.object.mode_set(mode="EDIT")
    for side in (".l", ".r"):
        edit = rig.data.edit_bones
        for name in ("Trochanter", "Tract insertion"):
            edit[name + side].roll = edit["Femur" + side].roll
    bpy.ops.object.mode_set(mode="OBJECT")
    for side in (".l", ".r"):
        bone = rig.pose.bones["Trochanter" + side]
        motion = bone.constraints.new("COPY_ROTATION")
        motion.name = "Fascial glide"
        motion.target = rig
        motion.subtarget = "Femur" + side
        motion.owner_space = motion.target_space = "POSE"
        motion.influence = .42
        slide = bone.constraints.new("COPY_LOCATION")
        slide.name = "Trochanter contact"
        slide.target = rig
        slide.subtarget = "Gluteal anchor" + side
        slide.owner_space = slide.target_space = "POSE"
        slide.influence = .90
        tip = rig.pose.bones["Tract insertion" + side]
        slip = tip.constraints.new("COPY_ROTATION")
        slip.name = "Lateral knee slide"
        slip.target = rig
        slip.subtarget = "Femur" + side
        slip.owner_space = slip.target_space = "POSE"
        slip.influence = .55


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    x = abs(x)
    # Continuous coordinates on both sides of each seam.
    lateral = _blend(33., 146., x)
    rear = _blend(58., 133., y)
    upper = _blend(967. + 40. * rear, 848. - 40. * rear, z) * lateral
    shaft = _blend(745., 700., z)
    lower = _blend(877., 734., z) * _blend(22., 145., x)
    # Distribute roll across the width of the two posterior layers.
    lower *= _ramp(148., 58., y)
    if obj["anatomy"] == "Deep gluteal tissue":
        lower *= .28
        upper *= .86
    lower = lower + shaft * (1. - lower)
    skin = _to({"Pelvis": 1.}, "Trochanter" + side, upper)
    if obj["anatomy"] == "Tensor fasciae latae":
        lower *= .62
    skin = _to(skin, "Femur" + side, lower)
    back = _ramp(39., 94., y)
    front = _ramp(26., -21., y)
    fan = {"Span Gluteus maximus" + side: back,
           "Span Gluteus medius" + side: 1. - front - back,
           "Span Tensor fasciae latae" + side: front}
    skin = _mix(skin, fan, (.40 + .05 * back) * _blend(740., 844., z) * 4. * upper * (1. - upper))
    band = _blend(579., 656., z) * _blend(812., 734., z) * _blend(80., 122., x)
    skin = _to(skin, "Span Iliotibial tract" + side, .10 * band)
    # The lower fan reaches the femoral shaft below the trochanter.
    # Carry the adjacent fascia on the same chord near the gluteal fold.
    fold = _ramp(888., 753., z) * _ramp(19., 100., y) * _ramp(32., 101., x)
    fold *= _ramp(667., 756., z)
    skin = _to(skin, "Span Gluteus inferior" + side, .295 * fold)
    return _to(skin, "Tract insertion" + side, _blend(565., 416., z))


def correctives(obj, p, rig, weights):
    x, y, z = p.T
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    x = abs(x)
    joint = "ThighControl" + side
    # Share the pull over the posterior half of the tract. Its anterior
    # edge can slide under the short tensor belly during flexion.
    pull = _ramp(884., 800., z) * _ramp(666., 761., z) * _ramp(89., 135., x)
    pull *= _ramp(105., 43., y) * _ramp(0., 39., y)
    if pull.max() > .03:
        shape = key(obj, "Upper thigh glide", p + pull[:, None] * (0., -12., 6.))
        drive(shape, rig, joint, "X", "max(0.,min(1.,angle*.56))", "ZYX")
    if obj["anatomy"] in ("Gluteus maximus", "Deep gluteal tissue"):
        edge = _ramp(983., 818., z) * _ramp(39., 150., y)
        edge *= _ramp(1., 64., x)
        shape = key(obj, "Gluteal tension", p + edge[:, None] * (sign * 2., -13., 5.))
        drive(shape, rig, joint, "X", "max(-.28,min(1.,angle*.56))", "ZYX")
        shape.slider_min = -.3
        return
    if obj["anatomy"] == "Iliotibial tract":
        skin_knee.lateral(obj, p, rig)
        return
    glide = _blend(957., 832., z) * _ramp(680., 814., z) * _ramp(36., -14., y)
    if glide.max() < .02:
        return

    def regularize(target, limit):
        # Blend towards a whole-belly affine fit, bounding its smallest
        # stretch so the two sides cannot flatten into one surface.
        fit = np.column_stack((p - p.mean(0), np.ones(len(p))))
        affine = np.linalg.lstsq(fit, target, rcond=None)[0]
        u, s, vh = np.linalg.svd(affine[:3])
        affine[:3] = (u * np.maximum(s, limit)) @ vh
        return fit @ affine - target

    def anchor(raised, shift):
        # Counter the translation of the narrow iliac attachment without
        # pinching the mesh where the belly merges into the fascia.
        base = z > 954.
        drift = (raised + shift - p)[base].mean(0)
        return shift - .90 * drift * _blend(817., 961., z)[:, None]

    # Fit the shared edge along the oblique boundary with gluteus medius.
    # Keep its motion small near the origin and let it fan out distally.
    rim = _blend(-42., 4., y + .43 * (z - 930.)) * _blend(969., 910., z)
    # Pull the fitted slide back to rest space. Interpolate through zero
    # and both offsets with a quadratic in flexion measured in quarter turns.
    bends = []
    for angle, reach, rise, expansion, relax in ((90., 31., 2., .16, .12), (150., 22., -2., .56, .52)):
        raised, inverse = posed_frame(obj, p, rig, {joint: (angle, 0., 0.)})
        shift = glide[:, None] * (sign * 4., -reach, rise)
        if obj["anatomy"] == "Tensor fasciae latae":
            shift[:, 0] += expansion * (p[:, 0] - sign * 143.) * _ramp(956., 900., z) * _ramp(793., 857., z)
            shift += relax * regularize(raised + shift, .55)
            shift = anchor(raised, shift)
            if angle == 150.:
                shift += rim[:, None] * (-sign * 2., 11., 1.)
        bends.append(np.einsum("nij,nj->ni", inverse, shift))
    u = "max(0.,angle*.63661977)"
    for tag, delta, expression in (("Tensor glide", bends[0], f"max(0.,(1.666667-{u})*{u}*1.5)"),
                                   ("Deep glide", bends[1], f"{u}*({u}-1.)*.9")):
        shape = key(obj, tag, p + delta)
        shape.slider_min = -.25
        drive(shape, rig, joint, "X", expression, "ZYX")
    if obj["anatomy"] == "Tensor fasciae latae":
        # Additional compression from axial rotation is strongest in
        # deep flexion. Taper the bulk translation at the iliac origin.
        raised, inverse = posed_frame(obj, p, rig, {joint: (137., sign * 30., sign * 10.)})
        correction = anchor(raised, regularize(raised, .53))
        correction += rim[:, None] * (-sign * 5., 11., 3.)
        offset = np.einsum("nij,nj->ni", inverse, correction)
        shape = key(obj, "Tensor compression", p + offset)
        drive(shape, rig, joint, "XY", f"min(1.,max(0.,{sign}*y*2.15))*min(1.,max(0.,x-.97))", "ZYX")
