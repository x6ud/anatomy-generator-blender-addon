"""Head-to-chest muscle spans on the proportioned Ecorche study."""

import numpy as np

import skin_spans
from attachments import _ramp
from skin_torso import _mix, _spine, _to, _CERVICAL, trunk


# Pair each muscular line of action with its two moving attachment frames.
# Points are measured on the left rest sculpture in mm and mirrored for R.
_SPANS = (
    ("SCM sternal", "Sternum", (14, -24, 1424), "Cranium", (53, 28, 1602)),
    ("SCM clavicular", "Clavicle-X.", (46, -11, 1441), "Cranium", (49, 38, 1604)),
    ("Scalene", "Rib1-Start.", (46, -5, 1423), "C2", (22, 30, 1575)),
    ("Lateral neck", "Rib1-Start.", (90, 23, 1424), "C3", (22, 37, 1553)),
    ("Levator scapulae", "ScapulaBlade.", (72, 84, 1440), "C1", (24, 42, 1591)),
    ("Posterior neck", "T2", (11, 89, 1435), "Cranium", (37, 53, 1607)),
    ("Trapezius", "T1", (11, 87, 1466), "Cranium", (14, 71, 1611)),
    ("Upper trapezius", "ScapulaBlade.", (92, 90, 1440), "Cranium", (23, 70, 1611)),
    ("Sternohyoid", "Sternum", (13, -12, 1426), "Hyoid", (7, -32, 1541)),
    ("Deep infrahyoid", "Sternum", (9, -9, 1429), "Hyoid", (14, -17, 1541)),
    ("Omohyoid", "ScapulaBlade.", (118, 51, 1414), "Hyoid", (22, -19, 1544)),
    ("Digastric anterior", "Lower jaw", (8, -80, 1533), "Hyoid", (19, -33, 1545)),
    ("Digastric posterior", "Cranium", (48, 10, 1606), "Hyoid", (19, -33, 1545)),
)


def helpers(rig):
    """Install muscle bones without changing the control chains."""
    skin_spans.install(
        rig, _SPANS,
        frames=(("Throat", None, (0, 1, 1563), (0, 1, 1580), False),
                ("Hyoid", "Throat", (0, 1, 1563), (0, -28, 1548), True)),
        midline=(("Airway", "Sternum", (0, -5, 1424), "Hyoid", (0, -18, 1539)),),
        reverse={"Airway", "Sternohyoid", "Deep infrahyoid", "Omohyoid",
                 "Digastric anterior", "Digastric posterior", "SCM sternal", "SCM clavicular",
                 "Posterior neck", "Trapezius", "Upper trapezius"},
    )
    # Move the throat with both the cervical column and the skull.
    # The shorter, lower hinge limits its excursion when opening the jaw.
    jaw = rig.pose.bones["Hyoid"].constraints.new("COPY_ROTATION")
    jaw.name = "Jaw depression"
    jaw.target, jaw.subtarget = rig, "Mandible"
    jaw.use_y = jaw.use_z = False
    jaw.owner_space = jaw.target_space = "LOCAL"
    jaw.influence = .83
    bone = rig.pose.bones["Throat"]
    follow = bone.constraints.new("ARMATURE")
    follow.name = "Suspended hyoid"
    follow.use_deform_preserve_volume = True
    for name, weight in (("C3", .56), ("Cranium", .44)):
        frame = follow.targets.new()
        frame.target, frame.subtarget, frame.weight = rig, name, weight


def _fiber(p, rig, label, start=.18, end=.20):
    """Use the measured length to taper into each rigid insertion."""
    name = "Span " + label
    bone = rig.data.bones[name]
    a = np.array(bone.head_local) * 1000.
    axis = np.array(bone.tail_local) * 1000. - a
    u = (p - a) @ axis / (axis @ axis)
    reverse = "Span Reverse " + label
    if reverse in rig.data.bones:
        w = _ramp(.01, .99, u)
        return {name: 1. - w, reverse: w}
    target = rig.data.bones["Insertion " + label].parent.name
    base = _ramp(start, .015, u)
    tip = _ramp(1. - end, .985, u)
    return {bone.parent.name: base, name: 1. - base - tip, target: tip}


def _nape(p, rig, side, trapezius):
    x, y, z = p.T
    x = abs(x)
    # Carry the nuchal midline with the spinous processes while allowing
    # the lateral fibres to take a shorter route to the occiput.
    neck = _spine(rig, z, _CERVICAL, 62.)
    neck = _to(neck, "Cranium", _ramp(1540., 1602., z))
    name = "Trapezius" if trapezius else "Posterior neck"
    direct = _fiber(p, rig, name + side)
    amount = .28 + .64 * _ramp(9., 36., x)
    neck = _mix(neck, direct, amount)
    base = _mix(trunk(p, rig), neck, _ramp(1400., 1484., z))
    if not trapezius:
        return base
    lateral = _fiber(p, rig, "Upper trapezius" + side)
    oblique = x + .38 * (z - 1460.)
    w = _ramp(12., 89., oblique) * _ramp(160., 88., oblique) * _ramp(1388., 1478., z)
    # A shrug shortens the path to the occiput. Gradually release
    # both scapular influences above the blade to avoid doubling
    # the posterior sheet back on itself near the cervical insertion.
    lift = 1. - .75 * _ramp(1430., 1525., z) * _ramp(175., 30., x)
    base = _mix(base, lateral, .76 * w * _ramp(9., 32., x) * lift)
    edge = _ramp(107, 40, y) * _ramp(65, 140, x)
    shoulder = {"ScapulaBlade" + side: 1. - edge, "Clavicle-X" + side: edge}
    return _mix(base, shoulder, _ramp(13., 124., x) * _ramp(1250., 1395., z) * lift)


def _throat(p, rig):
    """Share axial stretch and roll across the airway and the thin straps."""
    straps = _mix(_fiber(p, rig, "Sternohyoid.l"), _fiber(p, rig, "Sternohyoid.r"), .5)
    return _mix(_fiber(p, rig, "Airway"), straps, .64)


def _crossing(p, rig, side, throat):
    """Transport both slips and the tissue between them in the same frame."""
    x, y, z = p.T
    sternal = _fiber(p, rig, "SCM sternal" + side)
    clavicular = _fiber(p, rig, "SCM clavicular" + side)
    slips = _mix(sternal, clavicular, .52)
    # A chord to the mastoid alone cuts through the airway in rotation.
    # Share a fraction of the head's twist along the shaft. Let the
    # lower medial surface wrap with the larynx, clear of the jaw.
    t = np.clip((z - 1430. + .14 * (y + 20.)) / 186., 0., 1.)
    sheet = _mix({"Sternum": 1. - t, "Cranium": t}, slips, .75)
    medial = _ramp(65., 13., abs(x)) * _ramp(1578., 1490., z)
    return _mix(sheet, throat, .90 * medial)


def weights(obj, p, rig):
    name = obj["anatomy"]
    side = "." + obj["side"].lower()
    x, y, z = p.T
    if name == "Hyoid cartilage":
        # In this sculpt the two short pads lie against the mandible.
        return {"Lower jaw": 1.}
    if name == "Digastric":
        a = _fiber(p, rig, "Digastric anterior" + side)
        b = _fiber(p, rig, "Digastric posterior" + side)
        line = _mix(a, b, _ramp(-43., -23., y))
        return _to(line, "Lower jaw", .32 * _ramp(10., -18., y) * _ramp(-70., -36., y))
    if name == "Trapezius":
        return _nape(p, rig, side, True)
    if name in {"Posterior neck", "Levator scapulae"}:
        # Only the posterior contact travels with the trapezius.
        # Leave the cervical insertion and the spinal midline seated.
        if name == "Posterior neck":
            base = _nape(p, rig, side, False)
        else:
            w = _ramp(1438., 1490., z) * _ramp(1590., 1540., z)
            base = _mix(_fiber(p, rig, name + side), _spine(rig, z, _CERVICAL, 66.), .15 * w)
        rear = _ramp(1375., 1457., z) * _ramp(1615., 1555., z) * _ramp(24., 64., y)
        gain = .80 if name == "Posterior neck" else .70
        return _mix(base, _nape(p, rig, side, True), gain * rear)

    throat = _throat(p, rig)
    if name == "Airway":
        return throat
    if name in {"Sternohyoid", "Deep infrahyoid"}:
        return _mix(throat, _fiber(p, rig, name + side), .06)
    sheet = _crossing(p, rig, side, throat)
    if name.startswith("Sternocleidomastoid"):
        label = "SCM " + name.split()[-1] + side
        free = _ramp(1418., 1476., z) * _ramp(1612., 1560., z)
        return _mix(_fiber(p, rig, label), sheet, .95 * free)
    if name == "Omohyoid":
        # Follow the larynx up to the hyoid, then pass under both slips.
        # Release towards the scapular end of this oblique strap.
        crossing = _mix(sheet, throat, _ramp(54., 21., abs(x)))
        strap = _mix(_fiber(p, rig, name + side), crossing, .96 * _ramp(120., 38., abs(x)))
        lateral = _lateral(p, rig, side, "Lateral neck", sheet)
        over = _ramp(45., 67., abs(x)) * _ramp(105., 73., abs(x))
        return _mix(strap, lateral, .76 * over)
    return _lateral(p, rig, side, name, sheet)


def _lateral(p, rig, side, name, sheet):
    x, y, z = p.T
    # The lateral muscles share the superficial motion on their front
    # side only. Their back edge is carried by the nuchal sheet.
    name = "Scalene" if name == "Scalene group" else name
    neck = _spine(rig, z, _CERVICAL, 82.)
    w = _ramp(1438., 1490., z) * _ramp(1590., 1540., z)
    base = _mix(_fiber(p, rig, name + side), neck, .48 * w)
    sheet = _mix(sheet, neck, .48 * _ramp(-17., 36., y))
    sheet = _mix(sheet, _nape(p, rig, side, True), .68 * _ramp(11., 56., y))
    belly = _ramp(1417., 1456., z) * _ramp(1588., 1536., z) * _ramp(103., 61., abs(x))
    return _mix(base, sheet, .78 * belly)
