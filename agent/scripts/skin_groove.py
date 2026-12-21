"""Align the two sides of the deltopectoral groove in the moving chest frame."""

import numpy as np

from attachments import _ramp
from skin_keys import length, rotation


_FIELD = "Groove support"
_PATH = np.array([(125., -3., 1427.), (174., -21., 1350.), (217., 18., 1330.)])


def samples(pec, points):
    """Extend the paired guide to the far side of the humeral tendon."""
    sign = 1. if pec["side"] == "L" else -1.
    ids = [int(np.argmin(np.linalg.norm(points - p * (sign, 1., 1.), axis=1))) for p in _PATH]
    # Two points on the sternum define the normal to the oblique chest
    # wall. Reverse their order on the right to keep the cross product up.
    origin = np.array((0., -.085, 1.326))
    outward = np.array((.032 * sign, -.1, .015))
    return ids, [pec.data.vertices[i].co for i in ids] + [origin, origin + sign * outward]


def support(obj, p, free=None):
    """Distribute the pull across the whole thickness, clear of both anchors."""
    x, y, z = p.T
    along = (x - z + 1320.) * np.sqrt(.5) - 94.
    across = (x + z - 1535.) * np.sqrt(.5)
    chest = free is None
    if chest:
        free = _ramp(6., 47., np.linalg.norm(p - (204., 40., 1315.), axis=1)) * _ramp(70., 126., x)
    weight = free * np.exp(-.5 * ((along / 37.)**2 + (across / 64.)**2 + ((y + 16.) / 60.)**2))
    border = free * np.exp(-.5 * (((along + 5.) / 77.)**2 + (across / 72.)**2 + ((y + 18.) / 62.)**2))
    sign = 1. if obj["side"] == "L" else -1.
    profile = np.column_stack((weight * (.80 if chest else .58),
                               border * (-.59 if chest else .68), weight * sign * .005))
    attr = obj.data.attributes.new(_FIELD, "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", profile.astype(np.float32).ravel())


def tension(mod, rig, side):
    """Release the shared tangent when the shaft rolls away or the span shortens."""
    socket = mod.node_group.interface.items_tree["Abduction"].identifier
    driver = getattr(mod.properties.inputs, socket).driver_add("value").driver
    sign = 1. if side == "L" else -1.
    arm = "LeftArm" if side == "L" else "RightArm"
    for axis in "WXZ":
        rotation(driver, rig, axis.lower(), arm, axis, "QUATERNION")
    length(driver, rig, "Span Pectoral clavicular." + side.lower())
    # Match the half-angle frame at the 180 degree forward stop.
    lateral = "(z if w+.12*x>=0. else -z)"
    driver.expression = (f"min(1.,max(0.,{4.5 * sign}*{lateral}-.16))*min(1.,max(0.,1.35+{5. * sign}*x*z))"
                         "*min(1.,max(0.,(length_ratio-.34)*5.5))")


def align(group, node, src, guide, geometry, mix, trail):
    """Measure bow in the chest frame and bring both lips to one tangent."""
    link = group.links.new
    position = node("GeometryNodeInputPosition", "Position", -700, -2870).outputs[0]

    def op(label, x, y, mode, *inputs):
        vector = mode in ("SUBTRACT", "CROSS_PRODUCT", "NORMALIZE", "SCALE", "DOT_PRODUCT", "ADD")
        kind = "ShaderNodeVectorMath" if vector else "ShaderNodeMath"
        n = node(kind, label, x, y, operation=mode)
        for index, value in enumerate(inputs):
            dest = n.inputs["Scale" if mode == "SCALE" and index == 1 else index]
            if isinstance(value, float):
                dest.default_value = value
            else:
                link(value, dest)
        return n.outputs["Value" if mode == "DOT_PRODUCT" else 0]

    points = []
    for i, label in enumerate(("Clavicle", "Free edge", "Humeral lip", "Sternum", "Chest axis")):
        n = node("GeometryNodeSampleIndex", label, -440, -2400 - 300 * i,
                 domain="POINT", data_type="FLOAT_VECTOR")
        link(guide, n.inputs["Geometry"])
        link(position, n.inputs["Value"])
        n.inputs["Index"].default_value = 8 + i
        points.append(n.outputs[0])

    start, middle, end, origin, axis = points
    chord = op("Full tendon", -200, -2450, "SUBTRACT", end, start)
    front = op("Chest normal", -200, -3500, "SUBTRACT", axis, origin)
    normal = op("Outward", 40, -3500, "NORMALIZE", front)
    cross = op("Transverse", 40, -2510, "CROSS_PRODUCT", front, chord)
    up = op("Across groove", 270, -2510, "NORMALIZE", cross)
    offset = op("Middle to origin", -200, -3000, "SUBTRACT", start, middle)
    bow = op("Projected bow", 505, -2600, "DOT_PRODUCT", offset, up)
    positive = op("Taut edge", 740, -2600, "MAXIMUM", bow, 0.)
    limit = op("Travel limit", 980, -2600, "MINIMUM", positive, .029)
    fields = node("GeometryNodeInputNamedAttribute", "Groove support", 500, -3100, data_type="FLOAT_VECTOR")
    fields.inputs["Name"].default_value = _FIELD
    channels = node("ShaderNodeSeparateXYZ", "Lift, side, depth", 740, -3100)
    link(fields.outputs["Attribute"], channels.inputs[0])
    lift, side, depth = channels.outputs
    rise = op("Distribute lift", 1210, -2600, "MULTIPLY", limit, lift)

    # Limit excursions to the other side of the tangent gradually.
    # Signed weights let the two surfaces overlap slightly at the crease.
    relative = op("From clavicle", 500, -3800, "SUBTRACT", position, start)
    height = op("Across tangent", 990, -3730, "DOT_PRODUCT", relative, up)
    projected = op("After lift", 1450, -2760, "MULTIPLY_ADD", rise, 1., height)
    overlap = op("Contact allowance", 1670, -2760, "MULTIPLY_ADD", projected, -1., -.002)
    which = op("Contact side", 1210, -3150, "SIGN", side)
    excess = op("Opposing lip", 1900, -2940, "MULTIPLY", overlap, which)
    # Smooth maximum of zero and the signed distance, clamped for deep rolls.
    correction = op("Soft contact", 2120, -2940, "SMOOTH_MAX", excess, 0., .018)
    bounded = op("Limit slide", 2350, -2940, "MINIMUM", correction, .030)
    amount = op("Lateral travel", 2590, -2550, "MULTIPLY_ADD", bounded, side, rise)
    vertical = op("Lift lip", 2820, -2560, "SCALE", up, amount)
    forward = op("Spread over joint", 2820, -3190, "SCALE", normal, depth)
    shift = op("Groove displacement", 3050, -2560, "ADD", vertical, forward)
    # Let the border tilt over the clavicle as the two lips shorten.
    release = op("Anterior stretch", 2590, -3610, "MULTIPLY_ADD", trail, -.66, 1.)
    across = op("Tangent tension", 2820, -3610, "MULTIPLY", release, src.outputs["Abduction"])
    travel = mix("Allow clavicular glide", 3040, -3240, across, .42)
    mixed = op("Abduction", 3280, -2560, "SCALE", shift, travel)
    apply = node("GeometryNodeSetPosition", "Align the groove", 3520, 400)
    link(geometry, apply.inputs["Geometry"])
    link(mixed, apply.inputs["Offset"])
    return apply.outputs[0]
