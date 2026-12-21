"""Redistribute deltoid torsion and narrow the raised deltopectoral fold."""

import numpy as np

import skin_clavicle
import skin_insertion
from attachments import _ramp
from bind import positions
from skin_deltoid import _coordinates
from skin_keys import drive


FIRST = skin_clavicle.FIRST + 2
_FIELD = "Acromial mobility"
_SIDE = "Lateral component"
_LIFT = "Shaft elevation"
_TWIST = "Axial compensation"
_LOAD = "Roll tension"
TRAIL = "Posterior reach"


def markers(rig, side, chest):
    # The second marker defines superior with the sternal origin at
    # index 11. Reverse it on the right to keep posterior positive.
    head = rig.data.bones["Humerus" + side].head_local
    return [head, chest + (0., 0., .05 if side == ".l" else -.05)]


def interface(group):
    for name in (_SIDE, _LIFT, _TWIST, _LOAD, TRAIL):
        group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")


def bind(mod, rig, obj, cap):
    sign = 1. if obj["side"] == "L" else -1.
    arm = "LeftArm" if sign > 0. else "RightArm"

    def driver(name, expr):
        identifier = mod.node_group.interface.items_tree[name].identifier
        drive(getattr(mod.properties.inputs, identifier), rig, arm, "WXYZ", expr, "QUATERNION")

    # Read abduction and elevation from the shaft direction. Neither
    # changes with roll. Fade the swing-twist split near a half-turn.
    driver(_SIDE, f"{2. * sign}*(w*z-x*y)")
    driver(_LIFT, "x*x+z*z")
    driver(_TWIST, "-.58*atan2(w*y,max(.19,w*w))")
    # Reverse rotation already pulls the anterior sheet taut.
    driver(_LOAD, f"min(1.,max(.16,.5+{-1.7 * sign}*w*y))")
    # As the shaft sweeps behind the chest, the anterior sheet is
    # already stretched. Its forward projection lets us release pressure
    # and seam pull earlier. Exclude reverse roll and the vertical arm.
    driver(TRAIL, "max(0.,min(1.,(.10-2.*(w*x+y*z))*1.65))"
           f"*max(0.,min(1.,{8. * sign}*(w*z-x*y)-2.,{-9. * sign}*w*y,"
           "(x*x+z*z-w*x-y*z-.38)*3.4,(.85-x*x-z*z)*7.))")
    p = positions(obj)
    # Follow the same line on both sides of the groove, spreading
    # motion over a broader area on the pectoral fan.
    u, v, w = _coordinates(obj, p, rig)[2].T
    across = v - .38 * u
    if cap:
        # Spare the deep face already seated against the biceps. Use
        # material coordinates so this contact does not jump on roll.
        radius = np.hypot(u, w)
        belly = _ramp(-62., 16., across)
        lower = _ramp(54., 113., v)
        free = belly * _ramp(147., 96., v) * (1. - lower * _ramp(65., 30., radius))
        twist = belly * _ramp(146., 70., v) * (1. - lower * _ramp(54., 25., radius))
        # Sign also orients the superior axis of the mirrored arm.
        cover = sign * _ramp(-60., 20., v - .54 * u) * _ramp(148., 113., v)
    else:
        x, _, z = p.T
        free = _ramp(-71., 24., across) * _ramp(43., 148., abs(x)) * _ramp(1285., 1395., z)
        twist = .35 * free
        cover = np.zeros_like(free)
    tendon = np.linalg.norm(p - (sign * 204., 40., 1315.), axis=1)
    free *= _ramp(12., 44., tendon)
    field = obj.data.attributes.new(_FIELD, "FLOAT_VECTOR", "POINT")
    field.data.foreach_set("vector", np.column_stack((free, twist, cover)).astype(np.float32).ravel())


def shortening(group, node, src):
    """Recruit the deltoid fibres before redistributing their bulk."""
    gain = node("ShaderNodeMapRange", "Rearward swing", 18160, -2150, interpolation_type="SMOOTHSTEP")
    group.links.new(src.outputs[TRAIL], gain.inputs["Value"])
    gain.inputs["From Max"].default_value = .54
    active = node("ShaderNodeMath", "Shoulder shortening", 18380, -2110, operation="MULTIPLY")
    group.links.new(gain.outputs[0], active.inputs[0])
    group.links.new(src.outputs["Shoulder"], active.inputs[1])
    return active.outputs[0]


def finish(group, node, src, guide, geometry, shortening):
    """Resolve the surface in a frame that follows the arm but never rolls with it."""
    link = group.links.new
    pos = node("GeometryNodeInputPosition", "Shoulder surface", 22100, -100).outputs[0]

    def point(label, index, y):
        n = node("GeometryNodeSampleIndex", label, 22310, y, domain="POINT", data_type="FLOAT_VECTOR")
        link(guide, n.inputs["Geometry"])
        link(pos, n.inputs["Value"])
        n.inputs["Index"].default_value = index
        return n.outputs[0]

    def op(kind, label, x, y, *values, **settings):
        n = node(kind, label, x, y, **settings)
        for i, value in enumerate(values):
            name = "Scale" if i == 1 and settings.get("operation") == "SCALE" else i
            if isinstance(value, (float, tuple)):
                n.inputs[name].default_value = value
            else:
                link(value, n.inputs[name])
        scalar = settings.get("operation") in ("DOT_PRODUCT", "LENGTH")
        return n.outputs["Value" if scalar else 0]

    def vec(label, x, y, mode, *inputs):
        return op("ShaderNodeVectorMath", label, x, y, *inputs, operation=mode)

    def math(label, x, y, mode, *inputs):
        return op("ShaderNodeMath", label, x, y, *inputs, operation=mode)

    def mul(label, x, y, a, b):
        return math(label, x, y, "MULTIPLY", a, b)

    def ramp(label, x, y, value, start, end, lo=0., hi=1.):
        return op("ShaderNodeMapRange", label, x, y, value, start, end, lo, hi, interpolation_type="SMOOTHSTEP")

    origin = point("Humeral head", FIRST, -40)
    a = point("Arm frame", skin_insertion.FIRST, -370)
    b = point("Arm direction", skin_insertion.FIRST + 2, -690)
    chest = point("Sternal base", 11, -1010)
    top = point("Sternal vertical", FIRST + 1, -1330)
    arm = vec("Shaft", 22530, -400, "SUBTRACT", b, a)
    axis = vec("Longitudinal", 22750, -400, "NORMALIZE", arm)
    vertical = vec("Thorax", 22530, -1050, "SUBTRACT", top, chest)
    back = vec("Across", 22970, -1050, "CROSS_PRODUCT", vertical, axis)
    rear = vec("Posterior", 23190, -1050, "NORMALIZE", back)
    delta = vec("Lever", 22530, -40, "SUBTRACT", pos, origin)
    level = vec("Down arm", 22970, -370, "DOT_PRODUCT", delta, axis)
    along = vec("Axis point", 23190, -370, "SCALE", axis, level)
    radial = vec("Cross section", 23410, -40, "SUBTRACT", delta, along)
    radius = vec("Radius", 23630, -370, "LENGTH", radial)
    depth = vec("Front to back", 23630, -1050, "DOT_PRODUCT", radial, rear)

    lateral = ramp("Abduction", 22530, -1710, src.outputs[_SIDE], .48, .93)
    rise = ramp("Leave rest", 22530, -2060, src.outputs[_LIFT], .055, .31)
    overhead = ramp("Pass overhead", 22530, -2410, src.outputs[_LIFT], .93, .58)
    load = mul("Lateral raise", 22970, -1710, lateral, mul("Elevation", 22750, -2120, rise, overhead))
    field = node("GeometryNodeInputNamedAttribute", _FIELD, 22970, -2050, data_type="FLOAT_VECTOR")
    field.inputs["Name"].default_value = _FIELD
    bands = node("ShaderNodeSeparateXYZ", "Glide and torsion", 23190, -2050)
    link(field.outputs[0], bands.inputs[0])
    ease = ramp("Allow excursion", 22750, -2600, src.outputs[TRAIL], 0., 1., 1., .20)
    amount = mul("Roll pressure", 22970, -2580, ease, src.outputs[_LOAD])
    active = mul("Loaded belly", 23190, -1710, load, amount)
    free = mul("Free belly", 23410, -1710, active, bands.outputs[0])
    twist = mul("Mobile arc", 23410, -2120, active, bands.outputs[1])

    # Let the middle and spinal fibres unwind gradually. The muscle
    # next to the shaft stays with its insertion and the biceps.
    outer = ramp("Clear of shaft", 23850, -680, radius, .018, .056)
    advance = ramp("Distal arc", 23850, -350, level, .012, .128)
    posterior = ramp("Back wall", 23850, -1050, depth, -.072, .034)
    turn = mul("Shaft roll", 23850, -2070, twist, src.outputs[_TWIST])
    shell = mul("Outer fibres", 24070, -380, outer, advance)
    arc = mul("Release posterior", 24070, -1050, turn, posterior)
    angle = mul("Distributed turn", 24290, -530, shell, arc)
    rotated = op("ShaderNodeVectorRotate", "Unwind about shaft", 24510, -40, radial, (0., 0., 0.), axis, angle)

    # A bounded inward slide moves both faces together. Preserve more
    # relief across the top of the cap than on its anterior and rear walls.
    weight = mul("Cover", 24070, -1440, free, ramp("Deep face", 23850, -1410, radius, 0., .031))
    reach = ramp("Fibre extension", 24290, -1410, level, -.012, .112, 0., .005)
    length = mul("Along arm", 24510, -1430, reach, weight)
    extend = vec("Lengthen", 24730, -1430, "SCALE", axis, length)
    pressure = ramp("Raised relief", 23850, -2410, src.outputs[_LIFT], .29, .61, .009, .013)
    distal = ramp("Across belly", 24070, -2070, level, 0., .124, .78, 1.)
    slide = mul("Radial travel", 24510, -2070, mul("Taper", 24290, -2070, pressure, distal), weight)
    direction = vec("Outward", 24730, -400, "NORMALIZE", rotated)
    projection = vec("Sagittal", 24950, -580, "DOT_PRODUCT", direction, rear)
    # The anterior fibres are already compressed by axial rotation.
    # Let them keep their height as the posterior wall draws inward.
    relief = ramp("Anterior relief", 24730, -790, depth, .031, -.052, .38, 1.10)
    lower = math("Lower crest", 24950, -890, "SUBTRACT", 1., relief)
    flat = vec("Crest", 25170, -330, "SCALE", direction, lower)
    width = mul("Width", 25170, -620, projection, relief)
    slim = vec("Narrow", 25390, -610, "SCALE", rear, width)
    inward = vec("Draw in", 25610, -400, "ADD", flat, slim)
    retract = vec("Taper sleeve", 25830, -400, "SCALE", inward, slide)
    # Tension the anterior seam in the same direction on both meshes.
    anterior = ramp("Anterior", 24290, -2520, depth, 0., -.058)
    proximal = ramp("Proximal", 24510, -2510, level, .097, .014)
    border = mul("Common edge", 24730, -2480, anterior, proximal)
    draw = ramp("Seam tension", 24730, -2910, src.outputs[_LIFT], .29, .61, .005, .009)
    pull = mul("Shared glide", 25170, -2470, border, mul("Seam motion", 24950, -2920, weight, draw))
    straighten = vec("Align border", 25390, -2460, "SCALE", rear, pull)
    roll = vec("Roll offset", 24950, -40, "SUBTRACT", rotated, radial)
    contour = vec("Cross section offset", 26050, -40, "SUBTRACT", roll, retract)
    tension = vec("Shared tension", 26050, -800, "ADD", extend, straighten)
    offset = vec("Cap displacement", 26270, -40, "ADD", contour, tension)
    # Follow the actual cross section after contact. The outer belly
    # must taper *before* the deltoid insertion. Slide it proximally and
    # recover thickness over the acromion, leaving the inner face seated.
    moved = vec("After roll", 26490, -180, "ADD", delta, offset)
    s = vec("Axial distance", 26710, -440, "DOT_PRODUCT", moved, axis)
    line = vec("Projection", 26930, -400, "SCALE", axis, s)
    cross = vec("Section", 27150, -180, "SUBTRACT", moved, line)
    r = vec("Section radius", 27370, -470, "LENGTH", cross)
    direction = vec("Section normal", 27370, -180, "NORMALIZE", cross)
    depth = vec("Rear extent", 27370, -780, "DOT_PRODUCT", cross, rear)
    sign = math("Side", 26490, -1180, "SIGN", bands.outputs[2])
    up = vec("Section vertical", 26490, -860, "CROSS_PRODUCT", axis, rear)
    top = vec("Superior", 26710, -900, "SCALE", up, sign)
    height = vec("Crest height", 27370, -1090, "DOT_PRODUCT", cross, top)
    sleeve = math("Belly mobility", 26490, -1500, "ABSOLUTE", bands.outputs[2])
    mobile = mul("Raised arm", 26930, -1450, sleeve, shortening)
    outside = ramp("Protect deep face", 27590, -1480, r, .019, .077)
    weight = mul("Outer deltoid", 27810, -1490, outside, mobile)
    distal = ramp("Approach insertion", 27590, -110, s, .019, .157)
    rearward = ramp("Spinal wall", 27590, -580, depth, -.060, .044)
    high = ramp("Upper fibres", 27590, -1000, height, -.022, .040, .007, .011)
    shorten = mul("Return from shaft", 27810, -160, distal, -.018)
    broaden = mul("Support rear", 27810, -520, rearward, .003)
    support = mul("Proximal support", 27810, -840, rearward, .006)
    size = op("ShaderNodeMix", "Taper to shaft", 28030, -840, distal, data_type="FLOAT")
    link(support, size.node.inputs[2])
    size.node.inputs[3].default_value = -.010
    proximal = vec("Shorten sleeve", 28250, -150, "SCALE", axis, shorten)
    back = vec("Keep width", 28250, -450, "SCALE", rear, broaden)
    arch = vec("Recover arch", 28250, -740, "SCALE", top, high)
    normal = vec("Redistribute thickness", 28250, -1070, "SCALE", direction, size)
    shift = vec("Belly glide", 28470, -150, "ADD", proximal, back)
    rise = vec("Restore section", 28470, -740, "ADD", normal, arch)
    change = vec("Transfer load", 28690, -150, "ADD", shift, rise)
    move = vec("Seat on arm", 28910, -150, "SCALE", change, weight)
    final = vec("Shoulder displacement", 29130, -40, "ADD", offset, move)
    apply = node("GeometryNodeSetPosition", "Shape raised shoulder", 29350, 400)
    link(geometry, apply.inputs["Geometry"])
    link(final, apply.inputs["Offset"])
    return apply.outputs[0]
