"""Apply compliant contact between the biceps and the two axillary sheets."""

import numpy as np

from bind import positions


# Rest samples in the shaft frame (medial, distal, anterior), in mm.
# On the pectoral sheet the last two follow the visible deltoid edge.
_CHEST = ((-18, 49, 21), (-19, 89, 39), (-27, 94, 13), (-14, 42, 36), (-4, 4, 61))
_CAP = ((-15, 50, 19), (-34, 91, 26), (-30, 113, 12), (-18, 85, 8), (-15, 76, -7))


def interface(group):
    for name in ("Biceps", "Neighbour"):
        group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketObject")
    for name in ("Tip", "Origin"):
        group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketInt")
    for j in range(len(_CAP)):
        for name in ("Pair", "Offset"):
            group.interface.new_socket(name=f"{name} {j}", in_out="INPUT", socket_type="NodeSocketVector")


def bind(mod, rig, obj, biceps, cap):
    """Keep material correspondence even when adjacent surfaces slide past one another."""
    def set_input(name, value):
        identifier = mod.node_group.interface.items_tree[name].identifier
        getattr(mod.properties.inputs, identifier).value = value

    shoulder = obj == cap
    side = obj["side"].lower()
    bone = rig.data.bones["Humerus." + side]
    axes = np.asarray(bone.matrix_local)[:3, :3]
    origin = np.asarray(bone.head_local) * 1000.
    sign = np.array((1. if side == "l" else -1., 1., 1.))

    def local(mesh):
        return (positions(mesh) - origin) @ axes

    def nearest(points, target):
        return int(np.argmin(np.sum((points - target)**2, axis=1)))

    # Dependencies run in one direction. The biceps retains its
    # independent two-tendon skinning, the cap follows it, and the
    # pectoral sheet follows both. Avoid pose-dependent nearest queries.
    neighbour = biceps if shoulder else cap
    set_input("Biceps", biceps)
    set_input("Neighbour", neighbour)
    rest, belly, lip = map(local, (obj, biceps, neighbour))
    tip = (-19, 142, 3) if shoulder else (-10, 82, 12)
    set_input("Tip", nearest(rest, tip * sign))
    set_input("Origin", nearest(rest, (28, -61, 28) * sign))
    for j, point in enumerate(_CAP if shoulder else _CHEST):
        other = belly if j < 3 else lip
        a = nearest(rest, point * sign)
        b = nearest(other, rest[a])
        radius = .033 if shoulder else (.036 if j == 4 else .027)
        # Pack the two vertex indices and the radius into one vector.
        set_input(f"Pair {j}", (a, b, radius))
        set_input(f"Offset {j}", tuple(.001 * (rest[a] - other[b])))


def solve(group, node, src, geometry, shaft, strain, mobile):
    """Integrate short-range elastic pulls in posed space, restarting from skinning each frame."""
    link = group.links.new

    def op(kind, name, x, y, *inputs, **settings):
        n = node(kind, name, x, y, **settings)
        for socket, value in zip(n.inputs, inputs):
            if isinstance(value, float):
                socket.default_value = value
            else:
                link(value, socket)
        return n.outputs[0]

    def vec(mode, x, y, a, b):
        return op("ShaderNodeVectorMath", mode.title(), x, y, a, b, operation=mode)

    def scale(x, y, a, b):
        n = node("ShaderNodeVectorMath", "Scale", x, y, operation="SCALE")
        link(a, n.inputs[0])
        link(b, n.inputs["Scale"])
        return n.outputs[0]

    def dot(x, y, a, b):
        return vec("DOT_PRODUCT", x, y, a, b).node.outputs["Value"]

    def math(mode, x, y, a, b):
        return op("ShaderNodeMath", mode.title(), x, y, a, b, operation=mode)

    def ramp(label, x, y, value, lo, hi):
        return op("ShaderNodeMapRange", label, x, y, value, lo, hi, 0., 1., interpolation_type="SMOOTHSTEP")

    def choose(label, x, y, chest, cap):
        return op("GeometryNodeSwitch", label, x, y, src.outputs["Shoulder"], chest, cap, input_type="FLOAT")

    def sample(label, x, y, surface, idx):
        n = node("GeometryNodeSampleIndex", label, x, y, domain="POINT", data_type="FLOAT_VECTOR")
        link(surface, n.inputs["Geometry"])
        link(position, n.inputs["Value"])
        link(idx, n.inputs["Index"])
        return n.outputs["Value"]

    def surface(label, x, y):
        n = node("GeometryNodeObjectInfo", label, x, y, transform_space="RELATIVE")
        link(src.outputs[label], n.inputs["Object"])
        return n.outputs["Geometry"]

    position = node("GeometryNodeInputPosition", "Material point", 8350, -520).outputs[0]
    belly = surface("Biceps", 8350, -950)
    lip = surface("Neighbour", 8350, -1450)
    targets = []
    for j in range(len(_CAP)):
        y = -2150 - 950 * j
        pair = op("ShaderNodeSeparateXYZ", f"Pair {j}", 8390, y, src.outputs[f"Pair {j}"])
        a, b, radius = pair.node.outputs
        other = sample("Contact", 8610, y, belly if j < 3 else lip, b)
        offset = op("FunctionNodeRotateVector", "Rest offset", 8610, y - 340, src.outputs[f"Offset {j}"], shaft)
        target = vec("ADD", 8870, y, other, offset)
        inv = math("DIVIDE", 8840, y - 490, 1., math("MULTIPLY", 8620, y - 640, radius, radius))
        targets.append((a, target, inv))

    # The cap is thick enough to redistribute compression sideways.
    # Let the much thinner tendon yield more freely across its thickness.
    transverse = choose("Transverse response", 8850, -950, .12, .48)
    # If the short pectoral bundle runs out of free length, let the
    # deltoid slide rather than pushing it through the shortened sheet.
    load = op("ShaderNodeMath", "Free length", 8060, -260, src.outputs["Tension"], .38, .24,
              operation="MULTIPLY_ADD")
    gain = choose("Step size", 8600, -440, .36, load)
    limit = choose("Compression limit", 8310, -204, 1.54, 1.92)
    release = ramp("Allow slip at full flexion", 8620, -720, strain, limit, 1.04)
    release = math("MAXIMUM", 8630, -1290, release, choose("Maintain contact", 8400, -1790, .03, .32))
    strength = math("MULTIPLY", 8850, -510, gain, release)

    begin = node("GeometryNodeRepeatInput", "Resample contact", 9200, 400)
    end = node("GeometryNodeRepeatOutput", "Relax contact", 14400, 400)
    begin.pair_with_output(end)
    begin.inputs["Iterations"].default_value = 5
    link(geometry, begin.inputs["Geometry"])
    current = begin.outputs["Geometry"]

    def fixed(name, y, start, length):
        anchor = sample(name, 9430, y, current, src.outputs[name])
        distance = vec("DISTANCE", 9650, y, position, anchor).node.outputs["Value"]
        return ramp("Protect " + name, 9890, y, distance, start, length)

    tip = fixed("Tip", -300, choose("Tip width", 9200, -480, .006, .015),
                choose("Tip reach", 9200, -750, .031, .042))
    root = fixed("Origin", -1040, .015, .065)
    free = math("MULTIPLY", 10420, -520, tip, choose("Protect root", 10140, -1050, mobile, root))
    amplitude = math("MULTIPLY", 10640, -530, free, strength)
    total = mass = None
    for j, (idx, target, inv) in enumerate(targets):
        y = -2150 - 950 * j
        center = sample("Carried point", 9440, y, current, idx)
        travel = vec("SUBTRACT", 9680, y, target, center)
        size = op("ShaderNodeVectorMath", "Travel", 9910, y, travel, operation="LENGTH").node.outputs["Value"]
        limit = math("MAXIMUM", 10140, y, size, .018)
        force = scale(10600, y, travel, math("DIVIDE", 10370, y, .018, limit))
        # A Gaussian translation alone loses volume on its leading side.
        # Add r x (r x force) / (2 radius^2) for a divergence-free field
        # at transverse response 0.5. All springs share a bounded step.
        r = vec("SUBTRACT", 9680, y - 340, position, center)
        d = math("MULTIPLY", 10140, y - 340, dot(9910, y - 340, r, r), inv)
        exponent = math("MULTIPLY", 10370, y - 340, -.5, d)
        w = op("ShaderNodeMath", "Falloff", 10600, y - 340, exponent, operation="EXPONENT")
        torque = vec("CROSS_PRODUCT", 10830, y, r, force)
        pressure = vec("CROSS_PRODUCT", 11060, y, r, torque)
        correction = scale(11290, y, pressure, math("MULTIPLY", 11060, y - 430, inv, transverse))
        spring = scale(11750, y, vec("ADD", 11520, y, force, correction), w)
        if j == 0:
            total, mass = spring, w
        else:
            total = vec("ADD", 11750 + j * 220, y, total, spring)
            mass = math("ADD", 11750 + j * 220, y - 420, mass, w)
    drag = math("ADD", 13100, -1320, 1., math("MULTIPLY", 12870, -1320, .23, mass))
    amount = math("DIVIDE", 13330, -810, amplitude, drag)
    offset = scale(13560, -610, total, amount)
    apply = node("GeometryNodeSetPosition", "Distribute pull", 13970, 370)
    link(current, apply.inputs["Geometry"])
    link(offset, apply.inputs["Offset"])
    link(apply.outputs[0], end.inputs["Geometry"])
    return end.outputs["Geometry"]
