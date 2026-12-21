"""Share post-skinning displacements across the deltopectoral groove."""

import bpy
import numpy as np

import skin_cap
import skin_clavicle
import skin_contact
import skin_fibres
import skin_groove
import skin_insertion
import skin_pectoral_tendon
import skin_shoulder_relief
from attachments import _ramp
from bind import positions, skin
from skin_deltoid import _coordinates
from skin_keys import drive, length


_FOLD = "Fold relief"
_GROUP = "Deltopectoral seam"
_GUIDES = "Muscle Guides"
_CHANNELS = tuple(f"Seam weight {i}" for i in range(1, 5))


def _copy_shapes(guide, obj, samples):
    """Read source key values without referencing the modified source mesh."""
    keys = obj.data.shape_keys
    if keys is None:
        return
    basis = guide.data.shape_keys.reference_key
    for source in keys.key_blocks:
        if source == keys.reference_key:
            continue
        name = obj["anatomy"] + " " + source.name
        dest = guide.shape_key_add(name=name, from_mix=False)
        dest.slider_min, dest.slider_max = source.slider_min, source.slider_max
        for j, i in samples:
            delta = source.data[i].co - source.relative_key.data[i].co
            dest.data[j].co = basis.data[j].co + delta
        driver = dest.driver_add("value").driver
        var = driver.variables.new()
        var.name, var.type = "amount", "SINGLE_PROP"
        target = var.targets[0]
        target.id_type, target.id = "KEY", keys
        target.data_path = source.path_from_id("value")
        driver.expression = "amount"


def _guide(rig, pec, cap, ip, ic):
    collection = bpy.data.collections.get(_GUIDES)
    if collection is None:
        collection = bpy.data.collections.new(_GUIDES)
        bpy.data.collections["Ecorche"].children.link(collection)
        collection.hide_viewport = collection.hide_render = True

    # Coincident rest pairs cancel the common rigid transform. The two
    # halves sample the native weights and shape keys independently.
    centers = [pec.data.vertices[i].co.lerp(cap.data.vertices[j].co, .5)
               for i, j in zip(ip, ic, strict=True)]
    mesh = bpy.data.meshes.new("Seam guide." + pec["side"])
    ids, extension = skin_groove.samples(pec, positions(pec))
    side = "." + pec["side"].lower()
    frames = skin_insertion.frames(rig, side) + skin_clavicle.axis(side)
    frames += skin_cap.markers(rig, side, extension[-2])
    mesh.from_pydata(centers + centers + extension + frames, [], [])
    mesh.update()
    guide = bpy.data.objects.new(mesh.name, mesh)
    collection.objects.link(guide)
    guide.hide_render = True
    guide.shape_key_add(name="Basis", from_mix=False)
    weights = {"Sternum": np.zeros(len(mesh.vertices))}
    weights["Sternum"][11:13] = 1.
    skin_insertion.bind_frames(weights, side)
    weights["Humerus" + side][skin_cap.FIRST] = 1.
    weights["Sternum"][skin_cap.FIRST + 1] = 1.
    clavicle = np.zeros(len(mesh.vertices))
    clavicle[skin_clavicle.FIRST:skin_cap.FIRST] = 1.
    weights["Clavicle-X" + side] = clavicle
    chest = [*enumerate(ip), *enumerate(ids, 8)]
    for obj, samples in ((pec, chest), (cap, list(enumerate(ic, 4)))):
        for j, i in samples:
            for group in obj.data.vertices[i].groups:
                name = obj.vertex_groups[group.group].name
                weights.setdefault(name, np.zeros(len(mesh.vertices)))[j] = group.weight
        _copy_shapes(guide, obj, samples)
    skin(guide, rig, weights)
    return guide


def _group():
    group = bpy.data.node_groups.get(_GROUP)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(_GROUP, "GeometryNodeTree")
    group.is_modifier = True
    for io in ("INPUT", "OUTPUT"):
        group.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Guide", in_out="INPUT", socket_type="NodeSocketObject")

    for name in ("Tension", "Relaxation", "Abduction"):
        amount = group.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
        amount.min_value, amount.max_value, amount.default_value = 0., 1., 1.

    skin_insertion.interface(group)
    skin_shoulder_relief.interface(group)
    skin_fibres.interface(group)
    skin_clavicle.interface(group)
    skin_cap.interface(group)
    skin_pectoral_tendon.interface(group)

    def node(kind, label, x, y, **settings):
        n = group.nodes.new(kind)
        n.label, n.location, n.width = label, (x, y), 180
        for prop, value in settings.items():
            setattr(n, prop, value)
        return n

    def math(label, x, y, op, a, b):
        n = node("ShaderNodeVectorMath", label, x, y, operation=op)
        link(a, n.inputs[0])
        link(b, n.inputs["Scale" if op == "SCALE" else 1])
        return n.outputs["Vector"]

    link = group.links.new
    src = node("NodeGroupInput", "Skinned mesh", -940, 400)
    info = node("GeometryNodeObjectInfo", "Paired samples", -700, 40, transform_space="RELATIVE")
    link(src.outputs["Guide"], info.inputs["Object"])
    pos = node("GeometryNodeInputPosition", "Sample position", -700, -320)
    terms = []
    for i, name in enumerate(_CHANNELS):
        y = -600 * i
        pair = []
        for part, idx, row in (("Pectoral", i, y), ("Deltoid", i + 4, y - 290)):
            n = node("GeometryNodeSampleIndex", f"{part} {i + 1}", -430, row,
                     domain="POINT", data_type="FLOAT_VECTOR")
            link(info.outputs["Geometry"], n.inputs["Geometry"])
            link(pos.outputs["Position"], n.inputs["Value"])
            n.inputs["Index"].default_value = idx
            pair.append(n.outputs["Value"])
        delta = math("Deltoid minus pectoral", -180, y, "SUBTRACT", pair[1], pair[0])
        # Allow the fibres to slide once the two layers would have to
        # stretch farther than the width of the contact patch.
        norm = node("ShaderNodeVectorMath", "Separation", 60, y, operation="LENGTH")
        link(delta, norm.inputs[0])
        if i == 1:
            separation = norm.outputs["Value"]
        limit = node("ShaderNodeMath", "Travel limit", 300, y, operation="MAXIMUM")
        link(norm.outputs["Value"], limit.inputs[0])
        limit.inputs[1].default_value = .029
        ratio = node("ShaderNodeMath", "Glide", 540, y, operation="DIVIDE")
        ratio.inputs[0].default_value = .029
        link(limit.outputs[0], ratio.inputs[1])
        slip = math("Limited pull", 780, y, "SCALE", delta, ratio.outputs[0])
        attr = node("GeometryNodeInputNamedAttribute", name, 780, y - 260, data_type="FLOAT")
        attr.inputs["Name"].default_value = name
        terms.append(math(f"Share {i + 1}", 1020, y - 80, "SCALE", slip, attr.outputs["Attribute"]))

    upper = math("Upper edge", 1270, -320, "ADD", *terms[:2])
    lower = math("Lower edge", 1270, -1520, "ADD", *terms[2:])
    offset = math("Seam displacement", 1510, -830, "ADD", upper, lower)
    apply = node("GeometryNodeSetPosition", "Adjust seam", 1750, 400)
    link(src.outputs["Geometry"], apply.inputs["Geometry"])
    pull = math("Release on compression", 1510, -120, "SCALE", offset, src.outputs["Tension"])
    link(pull, apply.inputs["Offset"])
    # Relax the compressed part of either sheet only when the
    # middle pair separates. At rest both guides coincide, including
    # under an arbitrary rigid transform of the root.
    tension = node("ShaderNodeMapRange", "Engage over 2–14 mm", 1510, -1300)
    link(separation, tension.inputs["Value"])
    tension.inputs["From Min"].default_value = .002
    tension.inputs["From Max"].default_value = .014
    region = node("GeometryNodeInputNamedAttribute", "Fold region", 1510, -1660, data_type="FLOAT")
    region.inputs["Name"].default_value = _FOLD
    strength = node("ShaderNodeMath", "Fold tension", 1770, -1300, operation="MULTIPLY")
    link(tension.outputs[0], strength.inputs[0])
    gain = node("ShaderNodeMath", "Limit relief", 1770, -1560, operation="MULTIPLY")
    link(src.outputs["Relaxation"], gain.inputs[0])
    link(region.outputs["Attribute"], gain.inputs[1])
    link(gain.outputs[0], strength.inputs[1])
    blur = node("GeometryNodeBlurAttribute", "Relax fold", 1760, -470, data_type="FLOAT_VECTOR")
    blur.inputs["Iterations"].default_value = 10
    current = node("GeometryNodeInputPosition", "After glide", 1510, -390).outputs[0]
    link(current, blur.inputs["Value"])
    delta = math("Relaxation", 2010, -450, "SUBTRACT", blur.outputs[0], current)
    relax = node("GeometryNodeSetPosition", "Smooth fold", 2290, 400)
    link(apply.outputs[0], relax.inputs["Geometry"])
    link(math("Local correction", 2020, -880, "SCALE", delta, strength.outputs[0]), relax.inputs["Offset"])
    mix = skin_shoulder_relief.transition(group, node, src)
    result = skin_groove.align(group, node, src, info.outputs["Geometry"], relax.outputs[0], mix,
                               src.outputs[skin_cap.TRAIL])
    result = skin_insertion.align(group, node, src, info.outputs["Geometry"], result, mix)
    result, raised = skin_shoulder_relief.finish(group, node, src, result, mix)
    shortening = skin_cap.shortening(group, node, src)
    result = skin_fibres.finish(group, node, src, result, mix, raised, shortening)
    result = skin_clavicle.finish(group, node, src, info.outputs["Geometry"], result)
    result = skin_cap.finish(group, node, src, info.outputs["Geometry"], result, shortening)
    result = skin_pectoral_tendon.finish(group, node, src, result, 29570)
    dest = node("NodeGroupOutput", "Result", 32820, 400)
    link(result, dest.inputs["Geometry"])
    return group


def _install(rig, pec, cap, biceps, ip, ic, p_matrix, c_matrix):
    """Use four signed fields per mesh to share the motion of paired anchors."""
    ip, ic = list(map(int, ip)), list(map(int, ic))
    if len(ip) != 4 or len(ic) != 4:
        raise ValueError("Expected four deltopectoral pairs")
    guide = _guide(rig, pec, cap, ip, ic)
    group = _group()
    socket = group.interface.items_tree["Guide"].identifier
    for obj, matrix in ((pec, p_matrix), (cap, c_matrix)):
        values = np.asarray(matrix, dtype=np.float32)
        if values.shape != (len(obj.data.vertices), 4) or not np.isfinite(values).all():
            raise ValueError("Invalid seam field on " + obj.name)
        for column, name in zip(values.T, _CHANNELS, strict=True):
            attr = obj.data.attributes.new(name, "FLOAT", "POINT")
            attr.data.foreach_set("value", np.ascontiguousarray(column))
        mod = obj.modifiers.new(_GROUP, "NODES")
        mod.node_group = group
        getattr(mod.properties.inputs, socket).value = guide
        # Release the pull before the clavicular bundle doubles back.
        # It can shorten to less than a third of its length in deep flexion.
        tension = getattr(mod.properties.inputs, group.interface.items_tree["Tension"].identifier)
        driver = tension.driver_add("value").driver
        length(driver, rig, "Span Pectoral clavicular." + pec["side"].lower())
        driver.expression = "min(1.,max(0.,(length_ratio-.32)*5.))"
        if obj == cap:
            # A nearly complete roll in elevation compresses the rear
            # sheet against the stationary scapular origin.
            amount = getattr(mod.properties.inputs, group.interface.items_tree["Relaxation"].identifier)
            sign = 1. if pec["side"] == "L" else -1.
            drive(amount, rig, "LeftArm" if sign > 0. else "RightArm", "XZ",
                  f"min(1.,max(0.,({-sign}*x*z-.32)*7.))", "QUATERNION")
        skin_groove.tension(mod, rig, pec["side"])
        skin_insertion.drivers(mod, rig, pec["side"], obj == cap)
        skin_contact.bind(mod, rig, obj, biceps, cap)
        skin_shoulder_relief.bind(mod, rig, obj, obj == cap)
        skin_fibres.bind(mod, rig, obj, obj == cap)
        skin_clavicle.bind(mod, rig, obj)
        skin_cap.bind(mod, rig, obj, obj == cap)
        if obj == pec:
            skin_pectoral_tendon.bind(mod, rig, obj)
        obj.update_tag()
    return guide


# Contact along the visible groove on the proportioned sculpt, in mm.
# Measure distance across the groove separately from travel along it.
_RIM = np.array([
    (124.4, 3.1, 1427.6), (129.3, -1.8, 1420.3), (135.5, -7.2, 1413.1),
    (142.1, -12.4, 1406.2), (148.6, -16.3, 1398.8), (154.6, -18.9, 1390.1),
    (160.9, -20., 1381.5), (167.3, -19.2, 1373.4), (172.8, -16.7, 1364.8),
    (177.7, -13.8, 1357.5), (183.2, -10.6, 1350.2),
])
_SAMPLES = np.array([(130., -2., 1419.), (147.5, -15.5, 1399.5), (167., -18.5, 1374.), (177., -14., 1358.)])


def _field(p, radius):
    u = (p[:, 0] - p[:, 2] + 1320.) * np.sqrt(.5)
    rim = np.column_stack([np.interp(u, np.arange(10., 111., 10.), c) for c in _RIM.T])
    fade = _ramp(radius, 5., np.linalg.norm(p - rim, axis=1))
    # Use the same longitudinal interpolation on both sides. Overlap
    # the four regions to avoid a hard boundary between neighbouring pairs.
    weights = np.exp(-.5 * ((np.clip(u[:, None], 10., 110.) - (20., 50., 80., 100.)) / 27.)**2)
    weights *= (fade / weights.sum(axis=1))[:, None]
    nearest = [np.argmin(np.linalg.norm(p - point, axis=1)) for point in _SAMPLES]
    return nearest, weights, u


def bind_borders(rig, parts):
    """Couple the two free borders after each muscle has its native keys."""
    muscles = {(obj["anatomy"], obj["side"]): obj for obj in parts}
    for side, sign in (("L", 1.), ("R", -1.)):
        pec, cap = muscles["Pectoralis major", side], muscles["Deltoid", side]
        skin_shoulder_relief.arch(rig, pec, False)
        skin_shoulder_relief.arch(rig, cap, True)
        mirror = (sign, 1., 1.)
        p, d = positions(pec) * mirror, positions(cap)
        ip, chest, u = _field(p, 81.)
        ic, shoulder, _ = _field(d * mirror, 101.)

        # Let the chest take more of the displacement. Keep the strip
        # clear of the clavicle, humeral groove and deltoid tuberosity.
        x, y, z = p.T
        free = _ramp(10., 54., np.linalg.norm(p - (204., 40., 1315.), axis=1)) * _ramp(68., 110., x)
        chest *= (free * (.50 - .03 * _ramp(30., 100., u)))[:, None]
        medial, distal, anterior = _coordinates(cap, d, rig)[2].T
        free = _ramp(-60., -32., distal) * _ramp(138., 99., distal) * _ramp(-24., 16., anterior)
        shoulder *= (-.30 * free)[:, None]

        fold = _ramp(44., 115., x) * _ramp(208., 176., x)
        fold *= _ramp(1235., 1300., z) * _ramp(1450., 1402., z) * _ramp(45., -1., y)
        rear = _ramp(-20., -47., anterior) * _ramp(-10., 37., distal) * _ramp(137., 108., distal)
        for obj, region in ((pec, fold), (cap, rear)):
            attr = obj.data.attributes.new(_FOLD, "FLOAT", "POINT")
            attr.data.foreach_set("value", region.astype(np.float32))
        skin_groove.support(pec, p)
        free = _ramp(-62., -13., distal) * _ramp(146., 95., distal) * _ramp(-40., 13., anterior)
        # Keep the clavicular origin stationary without pinning the
        # adjacent anterior fibres at the same height on the shaft.
        free *= _ramp(108., 141., sign * d[:, 0])
        skin_groove.support(cap, d * mirror, free)
        mobile = _ramp(-58., 108., distal - .32 * medial)
        skin_insertion.mobility(cap, mobile)
        skin_insertion.mobility(pec, _ramp(76., 144., x))
        _install(rig, pec, cap, muscles["Biceps brachii", side], ip, ic, chest, shoulder)
