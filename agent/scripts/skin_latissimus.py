"""Independent costal and humeral stretch across the posterior axillary fold."""

import numpy as np

import skin_spans
from skin_abdomen import flank_support, weights as abdominal_wall
from attachments import _ramp
from skin_fit import posed_frame
from skin_keys import drive, drive_length, key, rotation
from skin_torso import _bands, _mix, _spine, _to


# Measured on the proportioned left sculpt, in mm. Both edges of the
# axillary fan converge on the same narrow strip in the humeral groove.
_INSERTION = (183, 30.5, 1358.5)
_SPANS = (
    ("Latissimus fold", "Rib9-Start.", (150, 64, 1119), "Humerus.", _INSERTION),
    ("Latissimus costal", "Rib9-Start.", (42, 101, 1111), "ScapulaBlade.", (138, 105, 1276)),
    ("Latissimus lumbar", "Pelvis", (51, 83, 1006), "T11", (75, 119, 1214)),
    ("Latissimus iliac", "Pelvis", (98, 64, 1017), "Rib9-Start.", (146, 91, 1199)),
    ("Latissimus posterior", "Rib9-Start.", (105, 115, 1210), "Humerus.", _INSERTION),
    ("Latissimus lateral", "Rib9-Start.", (141, 74, 1129), "Humerus.", _INSERTION),
)


def helpers(rig):
    skin_spans.install(rig, _SPANS)
    # Mild thinning of the exposed border during simultaneous elevation
    # and shrug. The broad base stays draped over the costal attachments.
    for label in ("posterior", "lateral", "fold", "costal"):
        for side in (".l", ".r"):
            bone = rig.pose.bones["Span Latissimus " + label + side]
            stretch = bone.constraints["Muscle length"]
            stretch.volume = "VOLUME_XZX"
            stretch.bulge = .49


def _thorax(rig, x, y, z, side):
    # Levels of ribs 12 through 5 near the posterior axillary line. Follow
    # the shaft towards the rib head as it turns around the lateral wall.
    level = z - .66 * (y - 60.) - .61 * (130. - x)
    centers = np.array([1106., 1118., 1136., 1165., 1207., 1253., 1298., 1338.])
    bands = _bands(level, centers[:, None], 64.)
    ribs = {f"Rib{i}-Start{side}": band for i, band in enumerate(bands[::-1], 5)}
    axial = _spine(rig, z, ("L5", "L3", "L1", "T11", "T9", "T7"), 91.)
    return _mix(axial, ribs, _ramp(11., 103., x) * _ramp(998., 1110., level))


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    x = np.abs(x)
    # The narrow lumbosacral origin remains on the pelvis. Blend the
    # free sheet across the gap between the iliac crest and lower ribs.
    lumbar = _ramp(976., 1060., z) * _ramp(1218., 1122., z)
    lumbar *= _ramp(3., 67., x) * _ramp(142., 83., x)
    base = _to(_thorax(rig, x, y, z, side), "Span Latissimus lumbar" + side, .72 * lumbar)
    iliac = _ramp(44., 123., x) * _ramp(1212., 1100., z)
    base = _to(base, "Span Latissimus iliac" + side, .92 * iliac)
    base = _to(base, "Pelvis", _ramp(1068., 990., z))

    # Follow the direction of each edge before blending the two spans.
    # Allow the shaft to roll under the tendon instead of turning the
    # whole armpit inside out with the arm.
    lateral = _ramp(136., 57., y)
    fan = {"Span Latissimus posterior" + side: 1. - lateral,
           "Span Latissimus lateral" + side: lateral}
    reach = _ramp(70., 161., x) * _ramp(1168., 1280., z + .63 * (x - 141.))
    sheet = _mix(base, fan, reach)

    # The sliding contact patch at the inferior angle moves through a
    # much larger arc than the acromion. Follow the actual blade here,
    # including its independent tilt. Share rotation broadly through
    # the sheet so its two surfaces cannot shear past one another.
    support = _ramp(1060., 1265., z) * _ramp(22., 107., x) * _ramp(-80., 85., y)
    # Keep a linear hand-off to the groove on the distal 20 mm of
    # tendon, rounding the transition at the wide edge of the fold.
    t = np.clip((1357. - z) / 20., 0., 1.35)
    taper = t - np.maximum(t - .65, 0.) ** 2 / 1.4
    free = .43 * support * taper

    # Keep only a sliding patch on the blade. The free sheet between
    # lower ribs and shoulder follows two long spans so scapular roll
    # cannot carry the lateral edge out along the blade's circular arc.
    fold = _ramp(165., 16., y - .18 * (x - 130.))
    region = {"Span Latissimus costal" + side: 1. - fold,
              "Span Latissimus fold" + side: fold}
    change = .90 * _ramp(1010., 1200., z) * _ramp(-37., 158., x)
    skin = _mix(_to(sheet, "ScapulaBlade" + side, free), region, change)
    if "Span Linea alba" in rig.data.bones:
        # Share the waist with the oblique, fading out before the blade.
        seam = _ramp(22., 96., x) * _ramp(133., 75., y) * _ramp(1205., 1125., z)
        seam *= _ramp(180., 134., x)
        skin = _mix(skin, abdominal_wall(obj, p, rig), seam * _ramp(988., 1010., z))
    # Retain pelvic rotation at the end of the posterior iliac crest
    # without shortening the shared strip all the way up to the ribs.
    crest = _ramp(37., 72., x) * _ramp(1078., 1018., z) * _ramp(88., 67., y)
    return _to(skin, "Pelvis", .28 * crest)


def correctives(obj, p, rig, weights):
    flank_support(obj, p, rig)
    side = "." + obj["side"].lower()
    arm = "LeftArm" if side == ".l" else "RightArm"
    x, y, z = p.T
    shoulder = "LeftShoulder" if side == ".l" else "RightShoulder"
    sign = 1. if side == ".l" else -1.
    lateral = np.abs(x)
    # Blade contact already contributes part of the local lift and pull.
    stretched = weights["Span Latissimus costal" + side] + weights["Span Latissimus fold" + side]
    blade = weights["ScapulaBlade" + side] + .59 * stretched
    glide = 1. - .7 * blade
    pull_scale = 1. - .8 * blade

    # The humeral spans end in the groove. Transport the whole free strip towards
    # their common line, with a linear approach over the last 34 mm. Round
    # only the junction to the belly, not the turn at the insertion.
    pull = _ramp(126., 170., lateral) * _ramp(1135., 1295., z)
    distance = np.clip((_INSERTION[2] - z) / 34., 0., 1.25)
    fade = distance - np.maximum(0., distance - .75) ** 2
    free = pull_scale * pull * fade * _ramp(136., 51., y)
    body = _ramp(1107., 1185., z) * _ramp(1301., 1202., z)
    body *= pull_scale * _ramp(130., 179., lateral) * _ramp(101., 59., y)
    q = p.copy()
    q[:, 0] -= sign * (body * 6. + free * .36 * (lateral - 175.))
    q[:, 1] += body * 5. - free * .35 * (y - 30.)
    shape = key(obj, "Straighten latissimus", q)
    drive(shape, rig, arm, "XZ", "min(1.,max(0.,2.1*(x*x+z*z)-.08))", "QUATERNION")

    # Spread the clearance for the humeral head over the same strip.
    # A local offset near the head would force an S-bend in the tendon.
    # Roll determines which side of the joint the insertion approaches.
    q = p.copy()
    q[:, 1] -= free * (15.5 + .21 * (y - 35.))
    q[:, 0] += sign * free * (14. + .24 * (187. - lateral))
    shape = key(obj, "Lateral pull", q)
    flip = "-" if side == ".l" else "+"
    drive(shape, rig, arm, "WXYZ", f"min(1.,max(0.,1.85*z*z{flip}1.6*x*z{flip}1.2*y*w-.44))", "QUATERNION")

    q = p.copy()
    q[:, 0] -= sign * free * _ramp(1170., 1310., z) * (15. + .23 * (lateral - 182.))
    q[:, 1] -= free * 11.
    # Keep the broad lip lateral to the blade while the narrow end
    # slips medially around the head during forward flexion.
    lip = free * _ramp(47., 76., y)
    q[:, 0] += sign * (13. * lip - 5. * free)
    q[:, 2] -= 6. * lip
    shape = key(obj, "Anterior pull", q)
    drive(shape, rig, arm, "WXY", f"min(1.,max(0.,1.9*x*x+.3*x*w{flip}.35*w*y-.22))", "QUATERNION")

    # Draw the broad superior rim up along the fan instead of hanging
    # the tendon from a fixed horizontal edge. In a shrug the scapular
    # glide below already supplies the lift along the inferior angle.
    rim = _ramp(14., 169., lateral) * _ramp(1100., 1286., z) * _ramp(33., 92., y)
    shape = key(obj, "Superior border", p + (glide * rim)[:, None] * (0., 4., 25.))
    driver = shape.driver_add("value").driver
    rotation(driver, rig, "x", arm, "X", "QUATERNION")
    rotation(driver, rig, "z", arm, "Z", "QUATERNION")
    rotation(driver, rig, "shrug", shoulder, "X")
    driver.expression = "min(1.,max(0.,1.7*(x*x+z*z)-.09))*max(0.,min(1.,1.-1.8*shrug))"

    # Contract the lateral sheet across its thickness on the long side
    # and restore fullness below the rib arc on the compressed side.
    radial = np.column_stack((x, y, np.zeros_like(z)))
    width = _ramp(1000., 1100., z) * _ramp(1260., 1150., z) * _ramp(45., 120., np.abs(x))
    distance = np.hypot(x / 153., y / 104.) - .96
    shape = key(obj, "Latissimus flank", p + radial * (width * distance)[:, None])
    drive_length(shape, rig, "Span Latissimus iliac" + side, ".48*(1./max(.48,length_ratio)-1.)")

    # Span the opening below the rising inferior angle. Let the margin
    # move up more than outwards so it continues to overlap the rib slips.
    edge = _ramp(1140., 1274., z) * _ramp(12., 80., np.abs(x)) * _ramp(34., 104., y)
    outer = _ramp(56., 128., lateral)
    motion = np.column_stack((np.sign(x) * (7. + 17. * outer),
                              8. + 8. * outer, 28. - 11. * outer))
    width = _ramp(1030., 1190., z) * _ramp(1330., 1260., z) * _ramp(12., 85., np.abs(x))
    distance = np.hypot(x / 160., y / 121.) - 1.15
    # Thin the sheet below the blade as it spreads around the rib cage.
    # This corrects the full thickness, including the deep surface.
    wall = _ramp(1040., 1155., z) * _ramp(1320., 1230., z) * _ramp(5., 75., lateral)
    shrink = .33 * width * distance * glide + .30 * wall * (distance + .03)
    q = p + (glide * edge)[:, None] * motion - shrink[:, None] * radial
    shape = key(obj, "Inferior angle glide", q)
    drive(shape, rig, shoulder, "X", "max(0.,min(1.,angle*1.85))")

    # Below the inferior angle the lateral sheet still lies on the ribs.
    # Taper this pull sooner on the medial side to clear the moving blade.
    limit = 1260. + 50. * _ramp(124., 180., lateral)
    flank = _ramp(30., 185., lateral) * _ramp(1020., 1150., z) * _ramp(limit, 1150., z)
    shape = key(obj, "Latissimus rib contact", p + flank[:, None] * (-10. * sign, 2., 8.))
    # Let the sheet slide when a shrug and blade rotation together
    # carry the inferior angle too far for a fixed rib contact.
    driver = shape.driver_add("value").driver
    rotation(driver, rig, "lift", shoulder, "X")
    rotation(driver, rig, "tilt", "Scapula" + side, "X")
    excess = "max(0.,lift-.6*tilt-.58)"
    driver.expression = f"min(1.,max(0.,1.85*lift))/(1.+12.*{excess}*{excess})"

    # Keep the broad support during isolated scapular movement. A raised
    # arm draws the free lip back over teres major and infraspinatus, so
    # only the patch crossing the inferior angle needs the full offset.
    back = _ramp(35., 100., y) * _ramp(1080., 1280., z) * _ramp(18., 115., lateral)
    flank = _ramp(105., 65., y) * _ramp(23., 75., y) * _ramp(1130., 1260., z) * _ramp(1340., 1280., z)
    clearance = back[:, None] * (27. * sign, 29., -11.) + flank[:, None] * (30. * sign, 12., -10.)
    angle = _ramp(1294., 1245., z + .5 * (y - 100.)) * _ramp(47., 124., lateral - .25 * (y - 100.))
    # Grade the same motion through the thickness, leaving the strip
    # turning around the humeral head free to follow the shaft.
    release = .95 * (1. - angle) * _ramp(43., 74., y + .27 * (lateral - 157.))
    # A blade rotating on its own needs less room than one carrying the
    # raised humerus. Pure axial roll acts chiefly at the narrow insertion.
    load = ("min(1.,max(0.,(.94*lift-.65*tilt)*(1.+min(.45,2.*(x*x+z*z)))+.34*(x*x+z*z)+.2*y*y))"
            "*max(0.,1.-4.*reach*reach-5.*turn*turn)")
    swing = "min(1.,5.*(x*x+z*z))*min(1.,max(0.,1.9+1.5*tilt))"
    for name, delta, expression in (
            ("Blade clearance", clearance, load),
            ("Posterior drape", -release[:, None] * clearance, load + "*" + swing)):
        shape = key(obj, name, p + delta)
        driver = shape.driver_add("value").driver
        for axis in "XYZ":
            rotation(driver, rig, axis.lower(), arm, axis, "QUATERNION")
        rotation(driver, rig, "lift", shoulder, "X")
        rotation(driver, rig, "tilt", "Scapula" + side, "X")
        rotation(driver, rig, "reach", shoulder, "Z")
        rotation(driver, rig, "turn", "Scapula" + side, "Z")
        driver.expression = expression

    # Independent scapular rotation can carry the inferior angle across
    # the fold. Let that edge slide around it, yielding during a shrug.
    patch = _ramp(1020., 1220., z) * _ramp(1358., 1260., z) * _ramp(95., 170., lateral)
    shape = key(obj, "Blade sweep", p + patch[:, None] * (6. * sign, -35., 0.))
    driver = shape.driver_add("value").driver
    rotation(driver, rig, "lift", shoulder, "X")
    rotation(driver, rig, "tilt", "Scapula" + side, "X")
    driver.expression = "min(1.,max(0.,-1.42*tilt-1.7*max(0.,lift)))"

    # Around the head, axial roll changes the necessary clearance
    # independently of the blade. Unload the insertion linearly.
    tip = _ramp(88., 45., y) * _ramp(1150., 1270., z) * np.clip((_INSERTION[2] - z) / 32., 0., 1.08)
    tip *= 1. - .63 * _ramp(42., 68., y)
    shape = key(obj, "Humeral clearance", p + tip[:, None] * (23. * sign, -7., 0.))
    drive(shape, rig, arm, "XY", "min(1.,1.15*x*x+2.7*y*y)", "QUATERNION")

    _protraction(obj, p, rig, shoulder, side, sign)


def _protraction(obj, p, rig, shoulder, side, sign):
    """Transfer protraction along the broad sheet instead of rotating it rigidly."""
    lateral = np.abs(p[:, 0])
    z = p[:, 2]

    # Large simultaneous protraction and upward rotation of the blade
    # can carry its lower tip across the lateral edge. Bake straight
    # transfer of insertion travel at either end of the shrug range.
    def fit(lift, tilt):
        angle = -30. * sign
        rotations = {shoulder: (lift, 0., 0.), "Scapula" + side: (tilt, 0., 0.)}
        raised, _ = posed_frame(obj, p, rig, rotations)
        rotations[shoulder] = (lift, 0., angle)
        turned, inverse = posed_frame(obj, p, rig, rotations)
        insertion = (turned - raised)[z > 1357.5].mean(axis=0)
        free = _ramp(1160., 1360., z) * _ramp(12., 164., lateral)
        target = raised + free[:, None] * insertion
        delta = np.einsum("nij,nj->ni", inverse, target - turned)
        return p + (_ramp(995., 1110., z) * _ramp(1358., 1320., z))[:, None] * delta

    rest = fit(0., -45.)
    high = fit(55., -55.)
    blend = "min(1.,max(0.,lift*1.05))"
    for name, result, factor in (("Protraction", rest, f"(1.-{blend})"), ("Raised protraction", high, blend)):
        shape = key(obj, name, result)
        driver = shape.driver_add("value").driver
        rotation(driver, rig, "lift", shoulder, "X")
        rotation(driver, rig, "tilt", "Scapula" + side, "X")
        rotation(driver, rig, "reach", shoulder, "Z")
        driver.expression = f"min(1.,max(0.,{-2. * sign}*reach))*min(1.,max(0.,-1.33*tilt))*{factor}"
