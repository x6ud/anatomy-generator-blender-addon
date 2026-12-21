"""Let the deltoid and pectoral sheets pivot together at the clavicle."""

import numpy as np

import skin_insertion
from attachments import _ramp
from bind import positions
from skin_keys import drive
from skin_shoulder_relief import overhead


FIRST = skin_insertion.FIRST + skin_insertion.COUNT
_ANGLE = "Clavicular rotation"
_REACH = "Forward reach"
_FIELD = "Clavicular fibres"


def axis(side):
    # Line through the shared attachment, in the proportioned sculpt.
    # Both markers follow the clavicle even in an independent shrug.
    sign = 1. if side == ".l" else -1.
    return [(sign * .110, .012, 1.443), (sign * .160, .036, 1.443)]


def bind(mod, rig, obj):
    sign = 1. if obj["side"] == "L" else -1.
    arm = "LeftArm" if sign > 0. else "RightArm"

    def channel(name):
        return getattr(mod.properties.inputs, mod.node_group.interface.items_tree[name].identifier)

    # The shaft's swing gives the lift independently of roll. A forward
    # reach already tensions the upper sheet, particularly near the arm.
    projection = "max(0.,2.*(w*x+y*z))"
    forward = f"({projection}*{projection})"
    drive(channel(_REACH), rig, arm, "WXYZ", forward, "QUATERNION")
    pivot = f"{-.66 * sign}*min(1.,max(0.,(x*x+z*z-.06)*1.65))*(1.-.44*{forward})"
    drive(channel(_ANGLE), rig, arm, "WXYZ", f"{pivot}*(1.+.20*{overhead(sign)})", "QUATERNION")

    # Weight in material space so the insertion cannot be recruited
    # when it rolls close to the clavicle. Cover the whole thickness.
    p = positions(obj)
    x, y, z = p.T
    band = _ramp(55., 105., abs(x)) * _ramp(228., 167., abs(x))
    band *= _ramp(65., 19., y) * _ramp(1225., 1350., z)
    distance = np.linalg.norm(p - (204. * sign, 40., 1315.), axis=1)
    for name, start, end in ((_FIELD, 21., 67.), (_FIELD + " forward", 53., 119.)):
        attr = obj.data.attributes.new(name, "FLOAT", "POINT")
        attr.data.foreach_set("value", (band * _ramp(start, end, distance)).astype(np.float32))


def interface(group):
    group.interface.new_socket(name=_ANGLE, in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket(name=_REACH, in_out="INPUT", socket_type="NodeSocketFloat")


def finish(group, node, src, guide, geometry):
    """Rotate the two layers about the live line after contact and relaxation."""
    link = group.links.new
    position = node("GeometryNodeInputPosition", "Fibre position", 19700, 20).outputs[0]

    def marker(i, name, y):
        sample = node("GeometryNodeSampleIndex", name, 19920, y, domain="POINT", data_type="FLOAT_VECTOR")
        link(guide, sample.inputs["Geometry"])
        link(position, sample.inputs["Value"])
        sample.inputs["Index"].default_value = FIRST + i
        return sample.outputs[0]

    def math(label, x, y, operation, *values, vector=False):
        n = node("ShaderNodeVectorMath" if vector else "ShaderNodeMath", label, x, y, operation=operation)
        for socket, value in zip(n.inputs, values):
            if isinstance(value, float):
                socket.default_value = value
            else:
                link(value, socket)
        return n.outputs["Value" if operation == "DOT_PRODUCT" else 0]

    origin = marker(0, "Clavicular origin", -20)
    lateral = marker(1, "Clavicular axis", -340)
    axis = math("Attachment line", 20140, -350, "SUBTRACT", lateral, origin, vector=True)
    offset = math("Lever", 20140, -25, "SUBTRACT", position, origin, vector=True)
    tangent = math("Unit tangent", 20360, -350, "NORMALIZE", axis, vector=True)
    radial = math("Moment arm", 20360, -25, "CROSS_PRODUCT", offset, tangent, vector=True)
    # Use the full rotation down to the axis so the normal is free there.
    # Bound arc travel farther out by scaling with 1 / sqrt(1 + (r/14mm)^2).
    radius2 = math("Squared radius", 20580, -25, "DOT_PRODUCT", radial, radial, vector=True)
    reach = math("Arm of rotation", 20800, -25, "MULTIPLY_ADD", radius2, 1. / .014**2, 1.)
    gain = math("Limit travel", 21020, -25, "INVERSE_SQRT", reach)
    band = node("ShaderNodeMix", "Reach along fibres", 21020, -380, data_type="FLOAT")
    link(src.outputs[_REACH], band.inputs[0])
    for i, name in enumerate((_FIELD, _FIELD + " forward")):
        field = node("GeometryNodeInputNamedAttribute", name, 20800, -380 - i * 285, data_type="FLOAT")
        field.inputs["Name"].default_value = name
        link(field.outputs[0], band.inputs[2 + i])
    weight = math("Free attachment", 21240, -25, "MULTIPLY", gain, band.outputs[0])
    angle = math("Roll from origin", 21460, -25, "MULTIPLY", weight, src.outputs[_ANGLE])
    rotate = node("ShaderNodeVectorRotate", "Lift around clavicle", 21680, -25)
    for name, value in (("Vector", position), ("Center", origin), ("Axis", tangent), ("Angle", angle)):
        link(value, rotate.inputs[name])
    result = node("GeometryNodeSetPosition", "Turn clavicular fibres", 21900, 400)
    link(geometry, result.inputs["Geometry"])
    link(rotate.outputs[0], result.inputs["Position"])
    return result.outputs[0]
