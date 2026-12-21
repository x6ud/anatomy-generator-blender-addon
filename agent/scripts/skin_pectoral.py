"""Bind the clavicular and sternocostal sheets of the pectoralis major."""

import numpy as np

from attachments import _ramp
from skin_fit import diffuse, posed_frame, relax_surface
from skin_keys import drive, drive_length, key, length, rotation
from skin_spans import install
from skin_torso import _mix, _to
from surfaces import _array


def helpers(rig):
    # The continuous tendon wraps around the shaft. A shared target on
    # the deep face follows the groove while the shaft rolls beneath it.
    insertion = (204, 40, 1315)
    install(rig, (
        ("Pectoral clavicular", "Clavicle-X.", (104, 9, 1440), "Humerus.", insertion),
        ("Pectoral sternal", "Sternum", (16, -85, 1326), "Humerus.", insertion),
    ))


def _clavicular_field(p):
    """Grade the free clavicular sheet from its costal base to the groove."""
    x, y, z = p.T
    x = np.abs(x)
    free = _ramp(33., 78., x) * _ramp(1240., 1340., z) * _ramp(1440., 1410., z)
    free *= _ramp(34., -25., y) * _ramp(207., 168., x)
    distance = np.hypot((x + z - 1546.) * np.sqrt(.5), y + 15.)
    # Diffuse the whole belly, tapering the filter through the clavicular
    # strip and away from the humeral insertion.
    sheet = _ramp(8., 60., x) * _ramp(189., 128., x) * _ramp(1440., 1380., z)
    sheet *= _ramp(1204., 1261., z) * _ramp(40., -25., y)
    blend = .5 * free * (1. - sheet) + .86 * sheet
    return blend[:, None], .22 * free * _ramp(105., 4., distance)


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    x = np.abs(x)
    collar = _ramp(1368., 1432., z) * _ramp(12., 48., x)
    # A single chest frame avoids peaks where individual rib weights meet.
    # Both spans end on the humerus. The seam handles local shaft rotation.
    base = _to({"Sternum": 1.}, "Clavicle-X" + side, collar)
    # Blend linearly along the oblique fibres. Steep changes in influence
    # can reverse the surface where a short clavicular line meets the fold.
    upper = np.clip((z + .24 * (x - 90.) - 1230.) / 229., 0., 1.)
    # Leave the medial and inferior edges on the chest and the superior
    # edge on the moving clavicle.
    reach = _ramp(26., 180., x + .41 * (y + 42.))
    reach *= _ramp(1205., 1272., z) * (1. - _ramp(1360., 1443., z) * _ramp(116., 76., x))

    # On the lower ribs the free length starts farther from the sternum.
    # Distribute pull along each fibre before it leaves the chest wall.
    origin = 4. + 80. * _ramp(1310., 1202., z)
    across = np.clip((x - origin) / (205. - origin), 0., 1.)
    belly = _ramp(1440., 1350., z) * _ramp(1202., 1258., z)
    reach += .56 * belly * _ramp(200., 146., x) * _ramp(14., -43., y) * (across - reach)
    fan = {"Span Pectoral clavicular" + side: upper, "Span Pectoral sternal" + side: 1. - upper}
    blend, share = _clavicular_field(p)
    field = _to(_mix(base, fan, reach), "Span Pectoral clavicular" + side, share)
    weights = np.column_stack(list(field.values()))
    weights += blend * (diffuse(obj.data, weights, 42) - weights)
    return dict(zip(field, weights.T, strict=True))


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    sign = 1. if side == ".l" else -1.
    x = np.abs(x)
    # Approximate the deep surface of the resting fan over the ribs.
    # Grading thickness from that surface keeps it supported during shortening.
    floor = -61. + .43 * (z - 1300.) + .002 * x**2
    depth = np.maximum(floor - y, 0.)
    width = _ramp(6., 57., x) * _ramp(208., 130., x)
    support = width * _ramp(1204., 1237., z) * _ramp(1432., 1370., z)
    delta = np.column_stack((.0019 * sign * x, -np.ones(len(p)), .19 * np.ones(len(p))))
    stretch = key(obj, "Chest thickness", p + (.32 * depth * support)[:, None] * delta)
    drive_length(stretch, rig, "Span Pectoral sternal" + side, "max(-.83,min(1.,(1.-length_ratio)*2.75))")
    stretch.slider_min = -.83

    # Close the deltopectoral groove from the moving edge of the fan.
    # The crest stays on the clavicle and the tip remains on the shaft.
    border = _ramp(90., 146., x) * _ramp(220., 164., x)
    border *= _ramp(1300., 1398., z + .85 * (x - 133.)) * _ramp(39., -1., y)
    q = p + border[:, None] * (26. * sign, 25., -10.)
    glide = key(obj, "Deltopectoral border", q)
    arm = "LeftArm" if side == ".l" else "RightArm"
    drive(glide, rig, arm, "WX", "min(1.,max(0.,2.2*w*x))", "QUATERNION")

    rim = _ramp(82., 121., x) * _ramp(190., 140., x)
    rim *= _ramp(1348., 1436., z + .55 * (x - 120.))
    # As the border rolls onto the shaft, the short fibres at the bone
    # must not be dragged down by the descending edge of the fan.
    descent = _ramp(84., 130., x)
    q = p + rim[:, None] * (5. * sign, 6., 0.)
    q[:, 2] -= 10. * rim * descent
    side_lift = key(obj, "Clavicular slide", q)
    drive(side_lift, rig, arm, "Z", "min(1.,max(0.,1.4*angle*angle-.05))", "QUATERNION")

    # As the arm passes overhead, the anterior edge rolls the rest of
    # the way towards the deltoid, even when the shaft points vertically.
    lip = np.exp(-((x - 150.) / 53.)**2 - ((z - 1390.) / 63.)**2 - ((y + 16.) / 49.)**2)
    lip *= _ramp(80., 134., x) * _ramp(78., 9., y)
    roll = np.column_stack((sign * (17. * _ramp(121., 176., x) + 1.), np.full_like(x, 16.), np.full_like(z, -6.)))
    slide = key(obj, "Overhead slide", p + lip[:, None] * roll)
    drive(slide, rig, arm, "XZ", "min(1.,max(0.,3.4*(x*x-.67)-1.6*z*z))", "QUATERNION")

    # Converge the free part of the fan towards the common insertion.
    # Move the costal fibres farther than the short clavicular fibres.
    wall = _ramp(0., 112., x) * _ramp(210., 133., x)
    spread = _ramp(1392., 1274., z + .24 * (x - 135.)) * (.8 + .2 * _ramp(12., -65., y))
    pull = _ramp(55., 160., x) * _ramp(215., 150., x) * spread * _ramp(1184., 1242., z)
    base = _ramp(5., 91., x) * _ramp(209., 118., x) * _ramp(1180., 1268., z)
    rise = base * _ramp(1440., 1270., z + .16 * (x - 113.)) * (.45 + .55 * _ramp(1., -67., y))
    rise += .58 * wall * _ramp(-21., -79., y) * _ramp(1290., 1375., z) * _ramp(1440., 1385., z)
    thickness = wall * _ramp(1436., 1358., z) * _ramp(1201., 1242., z)
    delta = np.column_stack((-39. * sign * pull, -.20 * thickness * depth - 9. * pull, 43. * rise))
    delta *= (1. - .3 * _ramp(-38., -2., y))[:, None]
    # Support the groove in the sculpt as its neighbouring bundles narrow.
    groove = np.exp(-((z - 1258. - .40 * (x - 93.)) / 23.)**2)
    delta[:, 1] -= 4. * _ramp(-28., -80., y) * wall * groove
    shape = key(obj, "Costal fan", p + delta)
    shape.slider_max = 1.22
    driver = shape.driver_add("value").driver
    for axis in "WXZ":
        rotation(driver, rig, axis.lower(), arm, axis, "QUATERNION")
    rotation(driver, rig, "shrug", "LeftShoulder" if side == ".l" else "RightShoulder", "X")
    driver.expression = f"min(1.22,.98*x*x+1.18*z*z+.27*max(0.,{sign}*w*z)+1.25*max(0.,shrug))"

    # Measure elevation on the line of pull, so shoulder and scapular
    # motion count as well. When the short bundle runs out of room, ease
    # the pull rather than forcing the belly back over the clavicle.
    def tension(name, offset, expression):
        shape = key(obj, name, p + offset * (sign, 1., 1.))
        driver = shape.driver_add("value").driver
        rotation(driver, rig, "e", "Span Pectoral sternal" + side, "X", "QUATERNION")
        length(driver, rig, "Span Pectoral clavicular" + side)
        driver.expression = expression

    # Lift the chest wall end and narrow the fold across its thickness.
    # Leave some width on the outermost fibres to cover the humeral head.
    belly = _ramp(0., 103., x) * _ramp(15., -75., y) * _ramp(1470., 1270., z) * _ramp(1190., 1248., z)
    free = _ramp(94., 180., x) * _ramp(42., -16., y) * _ramp(1460., 1325., z)
    outer = _ramp(1140., 1098., z - x) * _ramp(105., 180., x) * _ramp(31., -6., y)
    upper = np.exp(-((x - 129.) / 65.)**2 - ((z - 1355.) / 76.)**2) * _ramp(30., -68., y)
    delta = np.column_stack((
        -11. * belly * _ramp(167., 62., x) - 8. * free - 7. * upper,
        4. * free - .105 * depth * belly + upper * (5.5 + .185 * (-62. - y)),
        12. * belly + 11. * free + 12. * upper,
    ))
    delta += outer[:, None] * (7., -3., -10.)
    tension("Lift sternocostal fibres", delta,
            "min(1.,max(0.,5.65*e*e-.08))*min(1.,max(0.,(length_ratio-.32)*2.4))")

    # Shear the strip along its whole approach to the bicipital groove.
    # The displacement changes sign across the insertion and vanishes
    # on the centre of the attachment.
    tendon = _ramp(80., 188., x) * _ramp(-91., -16., y) * _ramp(1444., 1315., z)
    tendon *= np.clip((40. - y) / 47., -.40, 1.05)
    tension("Straighten pectoral tendon", tendon[:, None] * (-9., 7., -2.),
            "min(1.,max(0.,3.7*e-.38))*min(1.,max(.22,(length_ratio-.32)*2.5))")

    _upper_sheet(obj, p, rig, arm, side, sign)


def _upper_sheet(obj, p, rig, arm, side, sign):
    # Redistribute the original keys over the same neighbours as the
    # weights. Subtract the pull now carried by the clavicular bone.
    blend, share = _clavicular_field(p)
    for shape in list(obj.data.shape_keys.key_blocks)[1:]:
        delta = _array(shape.data, "co", 3, np.float32).astype(float) * 1000. - p
        delta *= 1. - share[:, None]
        delta += blend * (diffuse(obj.data, delta, 42) - delta)
        shape.data.foreach_set("co", (.001 * (p + delta)).astype(np.float32).ravel())

    # Relax the shortened upper sheet in a raised pose. Bake the residual
    # into a single key without moving the sternum, clavicle or tendon.
    posed, inverse = posed_frame(obj, p, rig, {arm: (0., 0., 128. * sign)})
    target = relax_surface(obj.data, posed, 130, 4.)
    x, y, z = p.T
    x = np.abs(x)
    free = _ramp(15., 62., x) * _ramp(1242., 1325., z) * _ramp(1444., 1414., z)
    free *= _ramp(36., -40., y) * _ramp(198., 139., x)
    delta = np.einsum("nij,nj->ni", inverse, target - posed)
    shape = key(obj, "Clavicular relief", p + (.9 * free)[:, None] * delta)
    driver = shape.driver_add("value").driver
    for axis in "XZ":
        rotation(driver, rig, axis.lower(), arm, axis, "QUATERNION")
    length(driver, rig, "Span Pectoral clavicular" + side)
    driver.expression = "min(1.,max(0.,1.8*(z*z+.6*x*x)-.22))*min(1.,max(0.,(length_ratio-.32)*5.))"

    # Forward elevation compresses the upper fibres across the lateral
    # pull. Fit the residual in that pose, including the lateral relief.
    # Filter the displacement across the mask edge to avoid a new crease.
    posed, inverse = posed_frame(obj, p, rig, {arm: (110., 20. * sign, 0.)})
    target = relax_surface(obj.data, posed, 132, 8.)
    surface = _ramp(10., 64., x) * _ramp(1245., 1325., z) * _ramp(183., 139., x)
    surface *= (1. - _ramp(1394., 1442., z) * _ramp(137., 82., x)) * _ramp(29., -23., y)
    delta = np.einsum("nij,nj->ni", inverse, target - posed)
    delta = diffuse(obj.data, delta * surface[:, None], 9)
    shape = key(obj, "Clavicular flexion", p + 1.08 * delta)
    drive(shape, rig, arm, "WX", "min(1.,max(0.,1.92*w*x+.56*x*x-.18))", "QUATERNION")
