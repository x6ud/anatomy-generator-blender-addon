"""Bind the rectus and external oblique as one continuous abdominal wall."""

import numpy as np

import skin_spans
from attachments import _ramp
from skin_fit import diffuse, surface_normals
from skin_keys import drive, drive_length, key, length, rotation
from skin_torso import _bands, _mix, _to


# Direction around the lower trunk, then the two ends of a strip of
# unsupported tissue in mm. The medial strip is shared across the linea alba.
_STRIPS = (
    (0., "Linea alba", (0, -43, 857), "Sternum", (0, -108, 1236)),
    (30., "Rectus abdominis", (37, -44, 876), "Rib7.", (56, -101, 1216)),
    (51., "Oblique anterior", (68, -38, 905), "Rib8.", (100, -72, 1156)),
    (71., "Oblique costal", (97, -21, 944), "Rib9-Start.", (126, -31, 1126)),
    (94., "Oblique lateral", (116, 4, 970), "Rib10-Start.", (139, 23, 1131)),
    (117., "Oblique posterior", (95, 55, 990), "Rib10-Start.", (104, 74, 1140)),
)


def helpers(rig):
    spans = [(name, "Pelvis", origin, bone, end) for _, name, origin, bone, end in _STRIPS]
    skin_spans.install(rig, spans[1:], midline=spans[:1], reverse=[s[0] for s in spans])


def _chest(side, x, y, z):
    # Follow the interdigitating teeth of serratus anterior on the
    # lateral wall and transfer the anterior edge onto the cartilage.
    levels = np.array([1072., 1109., 1149., 1196., 1242., 1285.])
    bands = _bands(z - .7 * y, levels[:, None], 69.)
    shaft = {f"Rib{i}-Start{side}": a for i, a in enumerate(bands[::-1], 5)}
    arch = _to({"Rib8" + side: 1.}, "Rib7" + side, _ramp(1115., 1215., z))
    arch = _to(arch, "Sternum", _ramp(81., 16., x))
    return _mix(shaft, arch, _ramp(137., 82., x) * _ramp(-24., -80., y))


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    x = abs(x)
    angle = np.degrees(np.arctan2(x, 10. - y))
    lanes = _bands(angle, np.array([row[0] for row in _STRIPS])[:, None], 39.)
    lateral = _ramp(28., 96., angle)
    skirt = _ramp(23., 99., angle)
    low = 877. + 106. * skirt + 20. * _ramp(-3., 73., y)
    high = 1148. - 43. * lateral + 44. * _ramp(84., 125., angle)
    s = (z - low) / (high - low)
    # Keep the free span linear, rounding only the first and last tenth.
    t = np.clip(s, .10, .90)
    t = np.where(s < .10, np.maximum(0., .10 + s)**2 / .4, t)
    t = np.where(s > .90, 1. - np.maximum(0., 1.10 - s)**2 / .4, t)
    # Blend both stretch directions to transport the twist between ends.
    spans = {}
    for i, (_, name, *_) in enumerate(_STRIPS):
        label = name + (side if i else "")
        spans["Span " + label] = lanes[i] * (1. - t)
        spans["Span Reverse " + label] = lanes[i] * t

    upper = _chest(side, x, y, z)
    base = _mix({"Pelvis": 1.}, upper, t)
    return _mix(base, spans, (.71 - .52 * lateral) * 4. * t * (1. - t))


def correctives(obj, p, rig, weights):
    # Thicken only the free portion when the strip shortens. Project the
    # two surfaces onto a common radial direction to keep the seams still.
    x, y, z = p.T
    r = np.hypot(x, y - 10.)
    axis = np.column_stack((x, y - 10., np.zeros(len(x)))) / r[:, None]
    normal = surface_normals(obj.data, diffuse(obj.data, p, 12))
    thickness = (normal * axis).sum(axis=1)
    front = _ramp(878., 965., z) * _ramp(1215., 1110., z) * _ramp(107., 39., abs(x))
    shape = key(obj, "Abdominal compression", p + (front * 16. * thickness)[:, None] * axis)
    drive_length(shape, rig, "Span Linea alba", "min(.32,max(-.2,1.-length_ratio))")

    if obj["anatomy"] == "External oblique":
        side = "." + obj["side"].lower()
        lateral = _ramp(67., 120., abs(x)) * _ramp(68., 26., y)
        flank = lateral * _ramp(952., 1012., z) * _ramp(1102., 1045., z)
        thickness = diffuse(obj.data, thickness[:, None], 12).ravel()
        shape = key(obj, "Flank compression", p + (flank * 15. * thickness)[:, None] * axis)
        # Opposite strips lengthen together during axial twist. Only
        # change the local thickness in response to asymmetric strain.
        driver = shape.driver_add("value").driver
        length(driver, rig, "Span Oblique lateral" + side)
        driver.variables[0].name = "near"
        length(driver, rig, "Span Oblique lateral" + (".r" if side == ".l" else ".l"))
        driver.expression = "min(.55,max(-.4,.5*(length_ratio-near)))"
        shape.slider_min = -.4
        # Push the compressed edge out over the crest instead of letting
        # the overhang fold back through the top of the pelvis.
        sign = 1 if side == ".l" else -1
        crest = _ramp(83., 134., abs(x)) * _ramp(916., 979., z) * _ramp(1122., 1018., z)
        crest *= _ramp(-72., -23., y) * _ramp(77., 34., y) * _ramp(155., 129., abs(x))
        shape = key(obj, "Iliac crest", p + crest[:, None] * (9. * sign, 0., 0.))
        drive(shape, rig, "LowerBack", "Z", f"min(1.,max(0.,{-sign}*angle*2.4))")
        flank_support(obj, p, rig)


def _posterior_crest(obj, p, rig, sign):
    """Keep the two overlapping muscles together on the posterior iliac crest."""
    span = "Span Oblique posterior." + obj["side"].lower()
    if span not in rig.data.bones:
        return
    x, y, z = p.T
    crest = _ramp(35., 76., abs(x)) * _ramp(146., 109., abs(x))
    crest *= _ramp(20., 53., y) * _ramp(108., 74., y) * _ramp(1064., 1020., z)

    # The oblique strip's extension predicts lift off the crest. Limit
    # rebound under compression to keep the tissue on the upper rim.
    shape = key(obj, "Posterior crest", p - (17. * crest)[:, None] * (.16 * sign, 0., 1.))
    drive_length(shape, rig, span, "min(1.,max(-.09,length_ratio-1.))")

    # Tangential skidding at the origin depends on the pivot. These
    # slopes were fitted to the drift while rotating each spinal control
    # separately. Lateral bend moves both sides in the same X direction.
    for label, offset, axes, expression in (
            ("Crest slide", (.22 * sign, -1., 0.), "XY", f"-.53*x0+1.25*x1+2.86*x2+{sign}*.88*(y0+y1+y2)"),
            ("Crest lateral", (1., 0., 0.), "Z", ".63*z0-.99*z1-2.30*z2")):
        shape = key(obj, label, p + (8. * crest)[:, None] * offset)
        shape.slider_min, shape.slider_max = -1.5, 1.5
        driver = shape.driver_add("value").driver
        for i, control in enumerate(("LowerBack", "Spine", "Spine1")):
            for axis in axes:
                rotation(driver, rig, axis.lower() + str(i), control, axis)
        driver.expression = expression


def flank_support(obj, p, rig):
    """Preserve the pelvic attachment and slide over the lower ribs in a twist."""
    x, y, z = p.T
    sign = 1 if obj["side"] == "L" else -1
    _posterior_crest(obj, p, rig, sign)
    x = abs(x)
    for name, turn, depth, profile, direction in (
            ("Costal margin", -sign, 8., ((x - 94.) / 36.) ** 2 + ((y + 70.) / 39.) ** 2,
             (.61 * sign, -.79, 0.)),
            ("Floating ribs", sign, 11., ((x - 119.) / 51.) ** 2 + ((y - 61.) / 54.) ** 2,
             (.90 * sign, .44, 0.))):
        support = depth * np.exp(-profile - ((z - 1087.) / 51.) ** 2)
        support *= _ramp(1000., 1050., z) * _ramp(1200., 1140., z)
        if support.max() < .05:
            continue
        shape = key(obj, name, p + support[:, None] * direction)
        shape.slider_max = 2.
        driver = shape.driver_add("value").driver
        for variable, control in zip(("a", "b", "c"), ("LowerBack", "Spine", "Spine1"), strict=True):
            rotation(driver, rig, variable, control, "Y")
        driver.expression = f"min(1.8,max(0.,({turn}*(a+b+c)-.32)*1.50))"


def drape(obj):
    """Let the lower costal arch and floating ends support the flank."""
    import bpy
    import skin_drape
    from bind import positions

    # The rectus already travels with the sternum along the linea alba.
    if obj["anatomy"] == "Rectus abdominis":
        return
    side = "." + obj["side"]
    ribs = [bpy.data.objects[label + side] for label in ("Costal arch 06-10", "Rib 11", "Rib 12")]
    x, y, z = positions(obj).T
    # Project along the normal to an elliptical section of the lower
    # trunk. The same field reaches across both sides of the dorsal seam.
    axis = np.column_stack((x, 1.45 * (y - 12.), np.zeros_like(x)))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    flank = _ramp(48., 90., abs(x)) * _ramp(110., 78., y)
    span = _ramp(999., 1051., z) * _ramp(1180., 1120., z)
    # The lowest serrations end in narrow folded lips. Keep the tooth
    # mobile on its rib without lifting it through the adjacent slip.
    if obj["anatomy"] == "External oblique":
        tooth = _ramp(1090., 1110., z) * _ramp(16., 37., y) * _ramp(75., 49., y)
        flank *= 1. - tooth
    # The anterior cartilage ends touch only a few quads. Spread those
    # small pressure peaks to the wider, unsupported area below the arch.
    front = _ramp(36., -5., y)
    ends = _ramp(1028., 1070., z) * _ramp(1120., 1089., z)
    margin = ends * (.56 + .62 * _ramp(102., 125., abs(x)))
    lift = span * flank * (.76 + front * (.99 + margin))
    skin_drape.install(obj, ribs, axis, lift, 8. + 2. * front, steps=16, limit=20.,
                       name="Costal support", preload=.65, rms=True)
