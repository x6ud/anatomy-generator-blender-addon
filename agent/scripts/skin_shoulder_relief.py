"""Relax oblique shoulder compression in the contact-corrected mesh."""

import numpy as np
from mathutils import Euler

import deltoid_fit
from attachments import _ramp
from bind import positions
from skin_deltoid import _coordinates
from skin_fit import posed_frame
from skin_keys import drive, key
from surfaces import _array


_REGION = "Oblique fibres"
_GAIN = "Oblique compression"
_TRACK = ("Spine origin", "Spinal belly", "Spinal insertion")
_LIFT = "Raised shoulder"
_FIELD = "Clavicular glide"


def overhead(sign):
    """Keep the arch engaged as the outward swing passes above the head."""
    # The lateral projection w*z - x*y must still point outwards.
    # Fade out before a half turn or a purely forward reach, where
    # the two edges of the deltoid are no longer loaded together.
    return (f"max(0.,min(1.,(x*x+z*z-.76)*9.,(.97-x*x-z*z)*12.,(.52-x*x)*11.,"
            f"{11.*sign}*w*z-.57,{10.*sign}*(w*z-x*y)-2.18,{5.*sign}*x*z-.65))")


def _elevation(sign):
    # Use the raised shaft and the outward part of the swing together.
    # Unload near a half turn and when the forward fibres already carry
    # the arm. All products are invariant to quaternion sign changes.
    oblique = (f"max(0.,min(1.,(x*x+z*z-.51)*5.,(.89-x*x-z*z)*15.,({sign}*x*z-.10)*6.,"
               f"({sign}*w*z-.16)*11.,(.32-w*x-y*z)*4.65))")
    return f"max({oblique},{overhead(sign)})"


def arch(rig, obj, shoulder):
    """Spread shortening into the belly while leaving the bony lip seated."""
    sign = 1. if obj["side"] == "L" else -1.
    arm = "LeftArm" if sign > 0. else "RightArm"
    p = positions(obj)
    # Measure the inverse skinning map once in mid-lift. Both the render
    # mesh and the seam guide then carry the same correction under roll.
    _, inverse = posed_frame(obj, p, rig, {arm: (55., 34. * sign, 100. * sign)})
    if shoulder:
        u, v, w = _coordinates(obj, p, rig)[2].T
        belly = _ramp(-66., -22., v - .28 * u) * _ramp(126., 37., v) * _ramp(-23., 35., w)
        lip = _ramp(-65., -30., v) * _ramp(54., 3., v) * _ramp(0., 39., w)
        delta = belly[:, None] * (0., -11., 17.) + lip[:, None] * (-4. * sign, -5., -5.)
        root = _ramp(3., 27., w) * _ramp(-25., 28., u) * _ramp(0., -53., v)
        seat = root[:, None] * (-6. * sign, 3., -2.)
    else:
        x, y, z = p.T
        belly = _ramp(78., 142., abs(x)) * _ramp(220., 139., abs(x))
        belly *= _ramp(1260., 1380., z) * _ramp(29., -19., y)
        delta = belly[:, None] * (sign, -3., 10.)
        root = _ramp(82., 116., abs(x)) * _ramp(162., 115., abs(x)) * _ramp(1378., 1430., z)
        seat = root[:, None] * (3. * sign, 4., 3.)
    # Roll the two cut edges towards each other in the clavicle's own
    # frame. Only the arch is measured in the lifted arm frame.
    offset = np.einsum("nij,nj->ni", inverse, delta) + seat
    if shoulder:
        # Recover some of the posterior tension lost to the anterior
        # release, without changing its response in pure forward flexion.
        release = obj.data.shape_keys.key_blocks["Axial release"]
        axial = _array(release.data, "co", 3, np.float32) * 1000. - p
        rear = _ramp(26., -30., w)
        # Leave full axial freedom at the insertion. Counter the
        # proximal roll mostly on the spinal side of the cap.
        proximal = _ramp(131., 60., v)
        offset -= (.34 * rear + .40 * (.35 + .65 * rear) * proximal)[:, None] * axial
    shape = key(obj, "Clavicular arch", p + offset)
    drive(shape, rig, arm, "WXYZ", _elevation(sign), "QUATERNION")


def interface(group):
    for label in _TRACK:
        group.interface.new_socket(name=label, in_out="INPUT", socket_type="NodeSocketInt")
    group.interface.new_socket(name=_GAIN, in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket(name=_LIFT, in_out="INPUT", socket_type="NodeSocketFloat")


def transition(group, node, src):
    """Share one load across the groove, attachment and surface solvers."""
    def mix(label, x, y, base, raised):
        n = node("ShaderNodeMix", label, x, y, data_type="FLOAT")
        group.links.new(src.outputs[_LIFT], n.inputs[0])
        for socket, value in zip(n.inputs[2:4], (base, raised), strict=True):
            if isinstance(value, float):
                socket.default_value = value
            else:
                group.links.new(value, socket)
        return n.outputs[0]

    return mix


def bind(mod, rig, obj, shoulder):
    def socket(name):
        return getattr(mod.properties.inputs, mod.node_group.interface.items_tree[name].identifier)

    sign = 1. if obj["side"] == "L" else -1.
    arm = "LeftArm" if sign > 0 else "RightArm"
    # Quaternion distance is symmetric in roll and continuous across Euler wraps.
    ref = Euler(np.deg2rad((42., 60. * sign, 84. * sign)), rig.pose.bones[arm].rotation_mode)
    dot = "+".join(f"({v:.8f})*{c}" for v, c in zip(ref.to_quaternion(), "wxyz"))
    drive(socket(_GAIN), rig, arm, "WXYZ", f"abs({dot})", "QUATERNION")
    drive(socket(_LIFT), rig, arm, "WXYZ", _elevation(sign), "QUATERNION")

    p = positions(obj)
    if shoulder:
        q = _coordinates(obj, p, rig)[2]
        for name, site in zip(_TRACK, ((80, -7, -37), (43, 74, -63), (-18, 143, -12)), strict=True):
            socket(name).value = int(np.argmin(np.linalg.norm(q - site, axis=1)))
        u, v, w = q.T
        rear = _ramp(23., -38., w) * _ramp(-32., 43., v - .40 * u) * _ramp(141., 92., v)
        front = _ramp(-61., -35., v) * _ramp(136., 84., v) * _ramp(-8., 35., w)
        outer = _ramp(-24., -58., u) * _ramp(-45., 7., v) * _ramp(120., 66., v)
        smooth = np.maximum(.94 * front, .43 * np.maximum(outer, rear))
        # A thickening offset through the thin clavicular lip can itself
        # make a ridge. Keep that transition tangential near the origin.
        depth = _ramp(-49., 7., v - .38 * u)
        height = depth * (2.4 + 3.2 * rear + 4. * outer + 1.2 * deltoid_fit.relief(obj.data, q)[:, 0])
        # Release the surface tangent next to the clavicle. Move the
        # deep and superficial sides of the posterior sheet together.
        along = v - .43 * u
        collar = _ramp(71., 31., v) * _ramp(0., 32., w) * _ramp(-79., -45., u)
        glide = .83 * collar * _ramp(-76., -41., along)
        lip = _ramp(56., 0., v) * _ramp(-4., 28., w) * _ramp(-48., 4., u)
        depth_gain = 1.17 * (1. + .22 * collar)
        draw = .315 * _ramp(42., -23., w) * _ramp(-36., 46., along) * _ramp(142., 80., v)
    else:
        p *= (sign, 1., 1.)
        x, y, z = p.T
        smooth = _ramp(32., 110., x) * _ramp(1445., 1416., z)
        smooth *= _ramp(14., 56., np.linalg.norm(p - (204., 40., 1315.), axis=1))
        smooth *= _ramp(1210., 1293., z) * _ramp(43., -4., y)
        # The thin clavicular edge travels farther than the sternal
        # sheet. Spread that change of direction right up to its lip.
        root = _ramp(1395., 1440., z) * _ramp(46., 90., x) * _ramp(165., 137., x)
        smooth = np.minimum(1., smooth + .60 * root)
        rear = np.zeros(len(p))
        height = 1.85 + .8 * root
        collar = _ramp(1318., 1398., z) * _ramp(49., 107., x) * _ramp(174., 140., x) * _ramp(47., 9., y)
        glide = .83 * collar * _ramp(1451., 1419., z)
        lip = _ramp(77., 112., x) * _ramp(1397., 1438., z) * _ramp(172., 130., x)
        depth_gain = 1. + .22 * collar
        draw = rear
    field = np.column_stack((smooth, .001 * height, .155 * rear))
    attr = obj.data.attributes.new(_REGION, "FLOAT_VECTOR", "POINT")
    attr.data.foreach_set("vector", field.astype(np.float32).ravel())
    attr = obj.data.attributes.new(_FIELD, "FLOAT_VECTOR", "POINT")
    glide = np.maximum(glide, .63 * lip)
    attr.data.foreach_set("vector", np.column_stack((glide, depth_gain, draw)).astype(np.float32).ravel())


def finish(group, node, src, geometry, mix):
    """Draw the posterior wall toward its live chord, then redistribute creases."""
    link = group.links.new

    def vector(label, x, y, mode, a, b):
        n = node("ShaderNodeVectorMath", label, x, y, operation=mode)
        link(a, n.inputs[0])
        second = n.inputs["Scale" if mode == "SCALE" else 1]
        if isinstance(b, float):
            second.default_value = b
        else:
            link(b, second)
        return n.outputs[0]

    pos = node("GeometryNodeInputPosition", "Contact pose", 14550, -50).outputs[0]
    samples = []
    for i, name in enumerate(_TRACK):
        n = node("GeometryNodeSampleIndex", name, 14800, -350 * i, domain="POINT", data_type="FLOAT_VECTOR")
        link(geometry, n.inputs["Geometry"])
        link(pos, n.inputs["Value"])
        link(src.outputs[name], n.inputs["Index"])
        samples.append(n.outputs[0])
    start, belly, end = samples
    chord = vector("Chord", 15000, 40, "ADD", start, end)
    mid = vector("Midpoint", 15200, 40, "SCALE", chord, .5)
    pull = vector("Rear tension", 15400, 40, "SUBTRACT", mid, belly)
    region = node("GeometryNodeInputNamedAttribute", "Muscle fields", 14800, -1050, data_type="FLOAT_VECTOR")
    region.inputs["Name"].default_value = _REGION
    fields = node("ShaderNodeSeparateXYZ", "Relief, depth, tension", 15030, -1050)
    link(region.outputs[0], fields.inputs[0])
    slide = node("GeometryNodeInputNamedAttribute", _FIELD, 14800, -1880, data_type="FLOAT_VECTOR")
    slide.inputs["Name"].default_value = _FIELD
    raised = node("ShaderNodeSeparateXYZ", "Glide, depth, tension", 15030, -1880)
    link(slide.outputs[0], raised.inputs[0])
    draw = mix("Rear sheet", 15400, -860, fields.outputs[2], raised.outputs[2])
    rear = vector("Spinal fibres", 15600, 40, "SCALE", pull, draw)
    normal = node("GeometryNodeInputNormal", "Surface", 14800, -1500).outputs[0]

    def blur(data, label, steps, y):
        n = node("GeometryNodeBlurAttribute", label, 15100, y, data_type="FLOAT_VECTOR")
        n.inputs["Iterations"].default_value = steps
        link(data, n.inputs["Value"])
        return n.outputs[0]

    mean = blur(pos, "Relax compressed surface", 38, -430)
    direction = blur(normal, "Outer direction", 16, -1420)
    delta = vector("Crease", 15340, -430, "SUBTRACT", mean, pos)
    depth = vector("Restore relief", 15340, -1100, "SCALE", direction, fields.outputs[1])
    correction = vector("Correct surface", 15560, -530, "ADD", delta, depth)
    front = vector("Mobile area", 15770, -530, "SCALE", correction, fields.outputs[0])
    total = vector("Combined displacement", 15980, 40, "ADD", rear, front)
    # Ease in over a cone about the oblique arm direction and skip the
    # two neighbourhood filters entirely for all other orientations.
    gain = node("ShaderNodeMapRange", "Ease into compression", 15980, -530, interpolation_type="SMOOTHSTEP")
    link(src.outputs[_GAIN], gain.inputs["Value"])
    gain.inputs["From Min"].default_value = .943
    gain.inputs["From Max"].default_value = .996
    amount = mix("Elevation", 16200, -530, gain.outputs[0], 1.)
    offset = vector("Oblique roll", 16200, 40, "SCALE", total, amount)
    apply = node("GeometryNodeSetPosition", "Restore shoulder contour", 16400, 400)
    link(geometry, apply.inputs["Geometry"])
    link(offset, apply.inputs["Offset"])
    enabled = node("ShaderNodeMath", "Engaged", 16400, -530, operation="GREATER_THAN")
    link(amount, enabled.inputs[0])
    enabled.inputs[1].default_value = 0.
    active = node("GeometryNodeSwitch", "Oblique elevation", 16600, 400, input_type="GEOMETRY")
    link(enabled.outputs[0], active.inputs["Switch"])
    link(geometry, active.inputs["False"])
    link(apply.outputs[0], active.inputs["True"])
    return active.outputs[0], raised.outputs
