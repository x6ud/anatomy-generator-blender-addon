"""Carry the pectoral insertion and the anterior deltoid around the upper arm."""

import numpy as np

import skin_contact
from skin_keys import drive


FIRST = 13
COUNT = 9


def frames(rig, side):
    """Three initially identical frames on the shaft, support and tendon."""
    sign = 1. if side == ".l" else -1.
    origin = np.array((.204 * sign, .040, 1.315))
    axes = np.asarray(rig.data.bones["Humerus" + side].matrix_local)[:3, :3]
    markers = [origin, origin + .05 * axes[:, 0], origin + .05 * axes[:, 1]]
    return markers * 3


def bind_frames(weights, side):
    # Each tripod has a common weight field, so the two differences
    # measure orientation independently of the position of its origin.
    for i, name, share in ((0, "Humerus", 1.), (3, "Deltoid", 1.),
                           (6, "Span Pectoral sternal", .54), (6, "Span Pectoral clavicular", .46)):
        weights.setdefault(name + side, np.zeros_like(weights["Sternum"]))[FIRST + i:FIRST + i + 3] = share


def mobility(obj, values):
    """Keep the opposite end fixed even when it comes close to the shaft."""
    attr = obj.data.attributes.new("Insertion mobility", "FLOAT", "POINT")
    attr.data.foreach_set("value", values.astype(np.float32))


def interface(group):
    skin_contact.interface(group)
    for name in ("Roll", "Swing", "Reach", "Tendon relief"):
        group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket(name="Shoulder", in_out="INPUT", socket_type="NodeSocketBool")


def drivers(mod, rig, side, cap):
    def channel(name):
        return getattr(mod.properties.inputs, mod.node_group.interface.items_tree[name].identifier)

    sign = 1. if side == "L" else -1.
    arm = "LeftArm" if sign > 0. else "RightArm"
    channel("Shoulder").value = cap
    # Twist about local Y comes from the evaluated quaternion. Near a
    # half-turn the swing/twist decomposition is singular. Limit its gain
    # continuously and let the free end yield in full overhead flexion.
    half = "(1. if w+.12*x>=0. else -1.)"
    roll = f"2.*atan2(y*{half},max(.42,w*{half}))"
    lateral = f"min(1.,max(0.,{2. * sign}*z*{half}))"
    share = f"(.58-.25*{lateral})" if cap else f"(.52-.26*{lateral})*min(1.,max(0.,(abs(w)-.24)*5.))"
    drive(channel("Roll"), rig, arm, "WXYZ", roll + "*" + share, "QUATERNION")
    if not cap:
        drive(channel("Swing"), rig, arm, "WXZ",
              f".31+.69*max(0.,min(1.,(w*{half}-.12)/.41+1.03*max(0.,{sign}*x*z)))", "QUATERNION")
        # The biceps sweeps under the tendon in flexion with positive roll.
        crossing = f"min(1.,max(0.,({sign}*x*y-.045)*6.))*min(1.,max(0.,(w*x-.22)*7.))"
        drive(channel("Reach"), rig, arm, "WXY",
              f".041+.031*max(0.,min(1.,(abs(w)-.32)*2.5))+.079*{crossing}*min(1.,max(0.,(abs(w)-.47)*7.))",
              "QUATERNION")
        drive(channel("Tendon relief"), rig, arm, "WY",
              "min(.65,2.*abs(y))*min(1.,max(0.,(abs(w)-.24)*6.))", "QUATERNION")


def align(group, node, src, guide, geometry, mix):
    """Rotate concentric shells about the insertion after the shared glide."""
    link = group.links.new
    position = node("GeometryNodeInputPosition", "Skinned surface", 3810, 40).outputs[0]

    def wire(dest, value):
        if isinstance(value, (float, tuple)):
            dest.default_value = value
        else:
            link(value, dest)

    def op(kind, label, x, y, *values, **kwargs):
        n = node(kind, label, x, y, **kwargs)
        for socket, value in zip(n.inputs, values):
            wire(socket, value)
        return n.outputs[0]

    def vector(label, x, y, mode, a, b):
        return op("ShaderNodeVectorMath", label, x, y, a, b, operation=mode)

    def mul(label, x, y, a, b):
        return op("ShaderNodeMath", label, x, y, a, b, operation="MULTIPLY")

    def ramp(label, x, y, value, start, end):
        return op("ShaderNodeMapRange", label, x, y, value, start, end, 0., 1., interpolation_type="SMOOTHSTEP")

    def tripod(i, label, y):
        points = []
        for j, name in enumerate(("origin", "medial", "distal")):
            n = node("GeometryNodeSampleIndex", label + " " + name, 3790, y - j * 310,
                     domain="POINT", data_type="FLOAT_VECTOR")
            link(guide, n.inputs["Geometry"])
            link(position, n.inputs["Value"])
            n.inputs["Index"].default_value = FIRST + i + j
            points.append(n.outputs[0])
        origin, a, b = points
        u = vector(label + " X", 4030, y, "SUBTRACT", a, origin)
        v = vector(label + " Y", 4030, y - 320, "SUBTRACT", b, origin)
        rotation = op("FunctionNodeAxesToRotation", label, 4260, y, v, u, primary_axis="Y", secondary_axis="X")
        return origin, rotation, v

    center, shaft, axis = tripod(0, "Shaft", -400)
    _, support, _ = tripod(3, "Support", -1430)
    _, fascia, _ = tripod(6, "Tendon", -2460)
    radius = node("ShaderNodeVectorMath", "Distance to insertion", 4280, 60, operation="DISTANCE")
    link(position, radius.inputs[0])
    link(center, radius.inputs[1])
    distance = radius.outputs["Value"]

    mask = node("GeometryNodeInputNamedAttribute", "Arm-side fibres", 4500, -1100, data_type="FLOAT")
    mask.inputs["Name"].default_value = "Insertion mobility"
    mobile = mask.outputs["Attribute"]

    def rotate(label, x, y, points, direction, angle):
        return op("ShaderNodeVectorRotate", label, x, y, points, center, direction, angle)

    def relative_turn(label, x, y, a, b):
        # Split the orientation change at the moving support. A single
        # shortest arc can reverse at full shoulder elevation.
        inv = op("FunctionNodeInvertRotation", label + " inverse", x, y, a)
        turn = op("FunctionNodeRotateRotation", label + " relative", x + 220, y, inv, b)
        aa = node("FunctionNodeRotationToAxisAngle", label + " axis", x + 440, y)
        link(turn, aa.inputs[0])
        shortest = op("ShaderNodeMath", label + " principal angle", x + 430, y - 210,
                      aa.outputs["Angle"], 3.14159265, -3.14159265, operation="WRAP")
        return aa.outputs["Axis"], shortest

    # The shear between the two frames is a measure of how far the
    # tendon has folded back on itself, independent of root rotation.
    first_axis, first = relative_turn("Tendon", 4590, -3420, fascia, support)
    next_axis, second = relative_turn("Shaft", 4630, -2730, support, shaft)
    strain = op("ShaderNodeMath", "Absolute bend", 5260, -3480, first, operation="ABSOLUTE")
    width = ramp("Unfolded", 5690, -3540, strain, 1.25, .78)
    cuff = op("ShaderNodeMath", "Spread torsion", 5910, -3540, width, .008, .0135, operation="MULTIPLY_ADD")
    # Spread the shaft rotation over the tendon when the arm is raised.
    # Keep the deep insertion lock independent of this surface response.
    span = mix("Tendon approach", 5170, -3850, src.outputs["Reach"], .079)
    swing = mix("Release tangent", 4800, -2890, src.outputs["Swing"], .52)
    narrow = ramp("Unstretched", 5430, -3830, span, .11, .07)
    extension = mul("Tendon reach", 5660, -3900, narrow, mul("Spread", 5400, -4070, width, .014))
    reach = op("ShaderNodeMath", "Fibre length", 5910, -3820, extension, span, operation="ADD")
    contact = ramp("Tendon cuff", 4590, -2220, distance, reach, cuff)
    attached = mul("Near humerus", 4810, -2210, contact, mobile)
    base = mul("Attachment", 5050, -2260, attached, swing)
    # As the sheet yields in deep flexion, retain the orientation at
    # the insertion. A reciprocal falloff distributes the remaining twist
    # over the tendon instead of concentrating it in a narrow ring.
    d2 = mul("Radius squared", 4830, -4300, distance, distance)
    width2 = op("ShaderNodeMath", "Falloff", 5050, -4300, d2, .0017, operation="ADD")
    lock = op("ShaderNodeMath", "Attachment core", 5270, -4300, .0017, width2, operation="DIVIDE")
    pin = mul("Fibre lock", 5490, -4300, lock, ramp("Free radius", 5170, -4620, distance, .112, .012))
    stiffness = ramp("Girdle", 5690, -4300, strain, 1.4, 1.84)
    rigid = mul("Retain orientation", 5930, -4300, pin, stiffness)
    amount = op("ShaderNodeMath", "Rotating contact", 6180, -4300, base, rigid, operation="MAXIMUM")
    initial = mul("Swing to support", 6420, -3280, first, amount)
    half = rotate("Follow support", 6650, -3260, position, first_axis, initial)
    final = mul("Swing to shaft", 6430, -3710, second, amount)
    tip = rotate("Follow shaft", 6890, -3240, half, next_axis, final)
    free = op("ShaderNodeMath", "Outside cuff", 5110, -1960, 1., amount, operation="SUBTRACT")
    feather = ramp("Spread twist", 5430, -1770, distance, .113, .014)
    roll = mul("Twist outside cuff", 5680, -1770, feather, free)
    weight = mul("Free fibres", 5910, -1770, roll, mobile)
    angle = mul("Free tendon", 6140, -1770, weight, src.outputs["Roll"])
    chest = rotate("Roll the sheet", 6690, -1980, tip, axis, angle)

    # Remove the ridge across the transition to the mobile sheet. Keep
    # the deep attachment and the rest pose free of smoothing.
    relaxed = node("GeometryNodeBlurAttribute", "Relax outer lip", 6940, -1970, data_type="FLOAT_VECTOR")
    relaxed.inputs["Iterations"].default_value = 10
    link(chest, relaxed.inputs["Value"])
    relief = ramp("Clear of bone", 6720, -2490, distance, .006, .041)
    area = mul("Outer lip", 6980, -2440, mobile, relief)
    glide = mix("Taut tendon", 6980, -2780, src.outputs["Tendon relief"], .77)
    blend = mul("Allow slide", 7210, -2410, area, glide)
    smooth = vector("Remove ridge", 7210, -1940, "SUBTRACT", relaxed.outputs[0], chest)
    pull = node("ShaderNodeVectorMath", "Lip correction", 7440, -2030, operation="SCALE")
    link(smooth, pull.inputs[0])
    link(blend, pull.inputs["Scale"])
    chest = vector("Pectoral surface", 7680, -1890, "ADD", chest, pull.outputs[0])

    # Taper the axial component to zero before the deltoid tuberosity.
    back = op("FunctionNodeInvertRotation", "Into shaft frame", 4570, -380, shaft)
    relative = vector("From insertion", 4570, -620, "SUBTRACT", position, center)
    local = op("FunctionNodeRotateVector", "Shaft coordinates", 4800, -380, relative, back)
    level = op("ShaderNodeSeparateXYZ", "Down the shaft", 5020, -380, local).node.outputs["Y"]
    radius_weight = ramp("Around the shaft", 5040, 40, distance, .122, .018)
    anchor = ramp("Release distal tip", 5250, -340, level, .064, -.006)
    cap_roll = mul("Anterior roll", 5490, -220, radius_weight, anchor)
    rotation = mul("Roll distribution", 5250, -760, mobile, src.outputs["Roll"])
    turn = mul("Cap angle", 5730, -220, cap_roll, rotation)
    turned = rotate("Follow axial roll", 5970, -110, position, axis, turn)
    target = op("GeometryNodeSwitch", "Insertion surface", 7920, -450,
                src.outputs["Shoulder"], chest, turned, input_type="VECTOR")
    apply = node("GeometryNodeSetPosition", "Follow upper arm", 8160, 400)
    link(geometry, apply.inputs["Geometry"])
    link(target, apply.inputs["Position"])
    return skin_contact.solve(group, node, src, apply.outputs[0], shaft, strain, mobile)
