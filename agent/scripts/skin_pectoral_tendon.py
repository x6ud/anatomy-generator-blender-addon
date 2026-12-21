"""Tension the free pectoral tendon after the upper arm has turned."""

import numpy as np

from attachments import _ramp
from bind import positions
from skin_keys import length, rotation


_SITES = "Pectoral tendon sites"
_LOAD = "Sternal traction"
_UNWRAP = "Bicipital release"
_FIELD = "Free pectoral tendon"
_TURN = "Bicipital turn"


def interface(group):
    group.interface.new_socket(name=_SITES, in_out="INPUT", socket_type="NodeSocketVector")
    for name in (_LOAD, _UNWRAP):
        group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")


def bind(mod, rig, obj):
    def socket(name):
        return getattr(mod.properties.inputs, mod.node_group.interface.items_tree[name].identifier)

    left = obj["side"] == "L"
    sign = 1. if left else -1.
    p = positions(obj) * (sign, 1., 1.)
    # Follow the same three material points even when the tendon slides
    # underneath the biceps. The last point sits on the bicipital groove.
    sites = ((154., -56., 1242.), (197., 0., 1295.), (204., 40., 1315.))
    socket(_SITES).value = tuple(int(np.argmin(np.linalg.norm(p - site, axis=1))) for site in sites)

    # Translate both faces together. Taper across the fan and stop before
    # the short cuff that wraps the humerus and carries axial rotation.
    x, y, z = p.T
    along = .40 * (204. - x) + .92 * (40. - y)
    free = _ramp(5., 44., along) * _ramp(170., 54., along) * _ramp(90., 158., x)
    free *= 1. - .70 * _ramp(1290., 1374., z + .14 * (x - 185.))
    # The short turn around the biceps is already present in the sculpt.
    # Ease the upper lip of that turn. Keep the deep, lower edge in contact
    # and fade out at the groove so the insertion still rolls with the shaft.
    turn = _ramp(-5., 22., along) * _ramp(100., 50., along) * _ramp(110., 172., x)
    turn *= .34 + .66 * _ramp(1295., 1335., z)
    # Let the outer face unfold farther than the biceps-facing wall.
    # Share this taper across both passes to keep the deep edge seated.
    glide = 1. - .44 * _ramp(220., 195., x) * _ramp(-10., 17., y)
    for name, values in ((_FIELD, free), (_TURN, turn)):
        field = obj.data.attributes.new(name, "FLOAT", "POINT")
        field.data.foreach_set("value", (glide * values).astype(np.float32))

    def drive(name, expression):
        driver = socket(name).driver_add("value").driver
        length(driver, rig, "Span Pectoral sternal." + ("l" if left else "r"))
        for axis in "WXYZ":
            rotation(driver, rig, axis.lower(), "LeftArm" if left else "RightArm", axis, "QUATERNION")
        driver.expression = expression

    # The sternal span recruits the tendon on stretch. Leave room for
    # the biceps when the shaft rolls across it or reaches full elevation.
    lateral = f"{2. * sign}*(w*z-x*y)"
    drive(_LOAD, f"max(0.,min(1.,(length_ratio-1.)*4.5,({lateral}-.42)*3.,"
                 "(x*x+z*z-.13)*3.,(.79-x*x-z*z)*7.,(.546-abs(y))*4.6))")
    # Beyond horizontal, the sternal span can still be taut while the
    # lateral arm clears the wrap. Suppress release on axial roll.
    drive(_UNWRAP, f"max(0.,min(1.,(length_ratio-1.04)*10.,({lateral}-.58)*4.,"
                   "(x*x+z*z-.60)*8.,(.38-abs(y))*5.))")


def finish(group, node, src, geometry, x):
    link = group.links.new

    def op(kind, label, col, y, *values, **settings):
        n = node(kind, label, x + 205 * col, y, **settings)
        for i, value in enumerate(values):
            target = n.inputs["Scale" if i == 1 and settings.get("operation") == "SCALE" else i]
            if isinstance(value, float):
                target.default_value = value
            else:
                link(value, target)
        scalar = settings.get("operation") in ("LENGTH", "DISTANCE")
        return n.outputs["Value" if scalar else 0]

    def vector(name, col, y, mode, *inputs):
        return op("ShaderNodeVectorMath", name, col, y, *inputs, operation=mode)

    def math(name, col, y, mode, a, b):
        return op("ShaderNodeMath", name, col, y, a, b, operation=mode)

    position = node("GeometryNodeInputPosition", "Turned tendon", x, -60).outputs[0]
    ids = node("ShaderNodeSeparateXYZ", "Material indices", x, -400)
    link(src.outputs[_SITES], ids.inputs[0])
    anchors = []
    for i, label in enumerate(("Costal fan", "Free turn", "Shaft attachment")):
        sample = node("GeometryNodeSampleIndex", label, x + 205, -60 - 330 * i,
                      domain="POINT", data_type="FLOAT_VECTOR")
        link(geometry, sample.inputs["Geometry"])
        link(position, sample.inputs["Value"])
        link(ids.outputs[i], sample.inputs["Index"])
        anchors.append(sample.outputs[0])

    # Keep the bend at its fraction of the live two-segment path. Moving
    # toward that point on the chord releases the bend without dragging
    # the attachment or locking the tangent to the resting sculpt.
    base, turn, tip = anchors
    a = vector("Free span", 2, -340, "DISTANCE", base, turn)
    b = vector("Tendon span", 2, -650, "DISTANCE", turn, tip)
    total = math("Bent length", 3, -620, "ADD", a, b)
    t = math("Arc fraction", 4, -420, "DIVIDE", a, total)
    chord = vector("End to end", 3, -70, "SUBTRACT", tip, base)
    offset = vector("Along chord", 5, -60, "SCALE", chord, t)
    first = vector("To base", 4, -880, "SUBTRACT", base, turn)
    pull = vector("Unbend", 6, -70, "ADD", first, offset)
    size = vector("Travel", 6, -640, "LENGTH", pull)
    limit = math("Travel limit", 7, -600, "MAXIMUM", size, .024 / .86)
    strength = math("Traction", 8, -620, "DIVIDE", .024, limit)
    attr = node("GeometryNodeInputNamedAttribute", _FIELD, x + 1025, -1160, data_type="FLOAT")
    attr.inputs["Name"].default_value = _FIELD
    release = src.outputs[_UNWRAP]
    raised = math("Sustain tension", 4, -1440, "MULTIPLY", release, .82)
    gain = math("Stretch", 5, -1440, "MAXIMUM", src.outputs[_LOAD], raised)
    weight = math("Mobile band", 7, -1060, "MULTIPLY", gain, attr.outputs[0])
    factor = math("Local pull", 9, -730, "MULTIPLY", strength, weight)
    delta = vector("Straighten", 9, -60, "SCALE", pull, factor)
    apply = node("GeometryNodeSetPosition", "Pectoral tendon", x + 1640, 400)
    link(geometry, apply.inputs["Geometry"])
    link(delta, apply.inputs["Offset"])
    # Relax the residual short bend on the *posed* surface, after the
    # longer free span has straightened. Skip the stencil on other poses.
    band = node("GeometryNodeInputNamedAttribute", _TURN, x + 2050, -850, data_type="FLOAT")
    band.inputs["Name"].default_value = _TURN
    local = math("Release turn", 11, -850, "MULTIPLY", release, band.outputs[0])
    blur = node("GeometryNodeBlurAttribute", "Ease short wrap", x + 2050, -380, data_type="FLOAT_VECTOR")
    blur.inputs["Iterations"].default_value = 86
    link(position, blur.inputs["Value"])
    change = vector("Local bend", 11, -380, "SUBTRACT", blur.outputs[0], position)
    ease = vector("Free lip", 12, -380, "SCALE", change, local)
    relax = node("GeometryNodeSetPosition", "Straighten wrap", x + 2460, 400)
    link(apply.outputs[0], relax.inputs["Geometry"])
    link(ease, relax.inputs["Offset"])
    result = op("GeometryNodeSwitch", "Unwrap", 13, 400, release, apply.outputs[0], relax.outputs[0],
                input_type="GEOMETRY")
    return op("GeometryNodeSwitch", "Sternal tension", 14, 400, gain, geometry, result,
              input_type="GEOMETRY")
