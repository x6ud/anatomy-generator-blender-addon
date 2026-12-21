"""Spread shortening along the pectoral fan and deltoid after contact."""

import numpy as np

import deltoid_fit
from attachments import _ramp
from bind import positions
from skin_deltoid import _coordinates
from skin_fit import surface_normals
from skin_keys import drive
from surfaces import _array


_GAIN = "Fibre tension"
_BIAS = "Fibre samples"
_RESTORE = "Fibre relief"
_STEPS = 52


def interface(group):
    group.interface.new_socket(name=_GAIN, in_out="INPUT", socket_type="NodeSocketFloat")


def _heat(mesh, values, steps):
    """Same point-domain stencil as Blur Attribute at unit weight."""
    edges = _array(mesh.edges, "vertices", 2)
    i, j = np.vstack((edges, edges[:, ::-1])).T
    degree = 1. + np.bincount(i)
    for _ in range(steps):
        sums = np.column_stack([np.bincount(i, channel[j]) for channel in values.T])
        values = (values + sums) / degree[:, None]
    return values


def _bundle(obj, rig, cap):
    mesh = obj.data
    p = positions(obj)
    if cap:
        # Oblique coordinate from the scapular spine to the tuberosity.
        local = _coordinates(obj, p, rig)[2]
        u, v, w = local.T
        along = v - .43 * u
        free = _ramp(-58., -12., along) * _ramp(138., 83., v)
        free *= .82 + .18 * _ramp(-38., 22., w)
        # Leave the deep strip on the biceps under the contact solver.
        free *= 1. - .68 * _ramp(35., 11., np.hypot(u + 18., w - 15.)) * _ramp(9., 54., v)
    else:
        x, y, z = p.T
        # All rays of the fan converge at the humeral tendon.
        insertion = (204. if obj["side"] == "L" else -204., 40., 1315.)
        along = 150. - np.linalg.norm(p - insertion, axis=1)
        # Fade through depth towards the humeral groove. A narrow radial
        # falloff can make the two faces of the thin tendon cross in roll.
        free = _ramp(21., 76., abs(x)) * _ramp(1445., 1417., z)
        free *= _ramp(1220., 1315., z) * _ramp(11., -60., y)

    # Bias the same surface neighbourhood toward opposite attachments.
    # Transport the weights with the mesh, even when two sheets touch.
    k = .075 if cap else .041
    bias = np.exp(k * np.column_stack((-along, along)))
    bias = np.clip(bias, 1.e-7, 1.e7)
    packed = np.column_stack((bias, p * bias[:, :1], p * bias[:, 1:]))
    mass, origin, insertion = np.split(_heat(mesh, packed, _STEPS), (2, 5), axis=1)
    start, end = origin / mass[:, :1], insertion / mass[:, 1:]
    # Keep the rest fraction along each short chord. Smooth it across
    # neighbouring fibres so mesh density changes cannot draw new folds.
    chord = end - start
    t = np.sum((p - start) * chord, axis=1) / (np.sum(chord**2, axis=1) + 1.e-5)
    t = np.clip(t, .18, .82)
    t = _heat(mesh, t[:, None], 22)[:, 0]
    base = start + t[:, None] * chord
    normal = surface_normals(mesh, _heat(mesh, p, 22))
    relief = np.sum(normal * (p - base), axis=1)
    height = _heat(mesh, np.clip(relief, -.5, 12.)[:, None], 30)[:, 0]
    if cap:
        height = 1.23 * height + 1.22 * deltoid_fit.relief(mesh, local)[:, 0]
    else:
        height = 2.5 + .25 * height
    # The topology and biases are constant. Bake the two denominators of
    # blur(bias * position) / blur(bias) into the interpolation coefficients.
    factors = np.column_stack(((1. - t) / mass[:, 0], t / mass[:, 1], .001 * height))
    return np.column_stack((bias, free)), factors


def bind(mod, rig, obj, cap):
    arm = "LeftArm" if obj["side"] == "L" else "RightArm"
    socket = getattr(mod.properties.inputs, mod.node_group.interface.items_tree[_GAIN].identifier)
    # Project the arm axis, independent of roll. The cap also responds
    # to axial twist, with less pull as the arm goes behind the trunk.
    forward = "2*(w*x+y*z)"
    tension = f"({forward}-.25)*1.65"
    if cap:
        turn = "(abs(w*y)*min(1.5,1.5+w*x+y*z)-.18)*1.85"
        # Keep some tangential relaxation in a nearly vertical lateral
        # lift after the arch unloads. A stronger twist needs its own wrap.
        side = "1" if obj["side"] == "L" else "-1"
        high = f"min(.55,(.37-abs(x))*8.,(x*x+z*z-.76)*5.,({side}*x*z-.09)*6.)"
        tension = f"max({tension},{turn},{high})"
    drive(socket, rig, arm, "WXYZ", tension, "QUATERNION")
    for name, values in zip((_BIAS, _RESTORE), _bundle(obj, rig, cap), strict=True):
        attr = obj.data.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", values.astype(np.float32).ravel())


def finish(group, node, src, geometry, mix, raised, shortening):
    link = group.links.new

    def vector(label, x, y, operation, a, b):
        n = node("ShaderNodeVectorMath", label, x, y, operation=operation)
        link(a, n.inputs[0])
        link(b, n.inputs["Scale" if operation == "SCALE" else 1])
        return n.outputs[0]

    def blur(label, x, y, field, steps):
        n = node("GeometryNodeBlurAttribute", label, x, y, data_type="FLOAT_VECTOR")
        n.inputs["Iterations"].default_value = steps
        link(field, n.inputs["Value"])
        return n.outputs[0]

    def fields(name, x, y):
        attr = node("GeometryNodeInputNamedAttribute", name, x, y, data_type="FLOAT_VECTOR")
        attr.inputs["Name"].default_value = name
        n = node("ShaderNodeSeparateXYZ", name, x + 210, y)
        link(attr.outputs[0], n.inputs[0])
        return n.outputs

    pos = node("GeometryNodeInputPosition", "After contact", 16840, -35).outputs[0]
    weights = fields(_BIAS, 16840, -270)
    shape = fields(_RESTORE, 16840, -780)
    anchors = []
    for i, name in enumerate(("Origin", "Insertion")):
        y = -35 - 355 * i
        weighted = vector(name, 17270, y, "SCALE", pos, weights[i])
        point = blur(name + " moment", 17480, y, weighted, _STEPS)
        mean = vector(name + " centre", 17700, y, "SCALE", point, shape[i])
        anchors.append(mean)
    target = vector("Straightened", 17940, -100, "ADD", anchors[0], anchors[1])
    normal = node("GeometryNodeInputNormal", "Live normal", 17270, -1230).outputs[0]
    smooth = blur("Mean normal", 17500, -1240, normal, 22)
    axis = node("ShaderNodeVectorMath", "Relief direction", 17720, -1240, operation="NORMALIZE")
    link(smooth, axis.inputs[0])
    depth = mix("Lift thickness", 17100, -1750, 1., raised[1])
    height = node("ShaderNodeMath", "Arch height", 17480, -790, operation="MULTIPLY")
    link(depth, height.inputs[0])
    link(shape[2], height.inputs[1])
    relief = vector("Restore depth", 17940, -800, "SCALE", axis.outputs[0], height.outputs[0])
    surface = vector("Reconstruct", 18160, -100, "ADD", target, relief)
    surface = blur("Settle", 18380, -100, surface, 6)
    delta = vector("Displacement", 18600, -100, "SUBTRACT", surface, pos)
    glide = mix("Free collar", 17940, -1670, 0., raised[0])
    mobility = node("ShaderNodeMath", "Mobile area", 18200, -900, operation="MAXIMUM")
    link(glide, mobility.inputs[0])
    link(weights[2], mobility.inputs[1])
    free = vector("Mobile area", 18820, -100, "SCALE", delta, mobility.outputs[0])
    gain = node("ShaderNodeMapRange", "Recruitment", 18580, -760, interpolation_type="SMOOTHSTEP")
    # Share shortening along each fibre before moving its outer wall.
    # The pectoral fan is already taut in this direction.
    stretch = node("ShaderNodeMath", "Stretch over shaft", 18580, -1300, operation="MAXIMUM")
    link(src.outputs[_GAIN], stretch.inputs[0])
    link(shortening, stretch.inputs[1])
    link(stretch.outputs[0], gain.inputs["Value"])
    amount = mix("Lift tension", 18820, -760, gain.outputs[0], 1.)
    offset = vector("Tension", 19040, -100, "SCALE", free, amount)
    apply = node("GeometryNodeSetPosition", "Fibre contour", 19260, 400)
    link(geometry, apply.inputs["Geometry"])
    link(offset, apply.inputs["Offset"])
    enabled = node("ShaderNodeMath", "Loaded", 19260, -700, operation="GREATER_THAN")
    link(amount, enabled.inputs[0])
    enabled.inputs[1].default_value = 0.
    switch = node("GeometryNodeSwitch", "Fibre strain", 19480, 400, input_type="GEOMETRY")
    link(enabled.outputs[0], switch.inputs["Switch"])
    link(geometry, switch.inputs["False"])
    link(apply.outputs[0], switch.inputs["True"])
    return switch.outputs[0]
