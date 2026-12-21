"""Carry pressure from the live rib cage and scapular bed through a thin muscle."""

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from bind import positions
from skin_keys import rotation


def _outer(obj, points, axis):
    """Pair both faces with the superficial face, in material coordinates."""
    tree = BVHTree.FromPolygons(points, [f.vertices[:] for f in obj.data.polygons])
    result = np.arange(len(points))
    for i, (p, outward) in enumerate(zip(points, axis, strict=True)):
        hit, _, face, distance = tree.ray_cast(p + 60. * outward, -outward, 61.)
        if face is not None and distance < 59.:
            corners = obj.data.polygons[face].vertices[:]
            result[i] = corners[np.argmin(np.linalg.norm(points[list(corners)] - hit, axis=1))]
    return result


def _frame(arch, side):
    """The local axes follow the chest even under a rotated root or spine."""
    points = positions(arch)
    sites = np.array([(30., 89., 1335.), (126., 83., 1250.), (116., -64., 1170.)])
    ids = [np.argmin(np.linalg.norm(points - p, axis=1)) for p in sites * (side, 1., 1.)]
    a, b, c = points[ids]
    u = b - a
    w = np.cross(u, c - a)
    u /= np.linalg.norm(u)
    w /= np.linalg.norm(w)
    return list(map(int, ids)), np.stack((u, np.cross(w, u), w))


def _group(name, count, rms):
    # Both sides use the same graph. Landmarks, object references and
    # contact properties are inputs on each individual modifier.
    existing = bpy.data.node_groups.get(name)
    if existing and existing.get("surfaces") == count and existing.get("rms") == rms:
        return existing
    group = bpy.data.node_groups.new(name, "GeometryNodeTree")
    group["surfaces"], group["rms"] = count, rms
    link = group.links.new

    def socket(label, kind, direction="INPUT"):
        return group.interface.new_socket(name=label, in_out=direction, socket_type="NodeSocket" + kind)

    socket("Geometry", "Geometry", "OUTPUT")
    socket("Geometry", "Geometry")
    socket("Movement", "Float").default_value = 1.
    socket("Limit", "Float")
    socket("Spread", "Int")
    socket("Thorax", "Vector")
    for i in range(count):
        socket(f"Surface {i + 1}", "Object")

    def node(kind, label, col, y, **kwargs):
        n = group.nodes.new(kind)
        n.label, n.location, n.width = label, (col * 225, y), 175
        for k, v in kwargs.items():
            setattr(n, k, v)
        return n

    def feed(value, target):
        if isinstance(value, float):
            target.default_value = value
        else:
            link(value, target)

    def op(label, col, y, mode, a, b, vector=False):
        n = node("ShaderNodeVectorMath" if vector else "ShaderNodeMath", label, col, y, operation=mode)
        feed(a, n.inputs[0])
        feed(b, n.inputs["Scale" if mode == "SCALE" else 1])
        return n.outputs[0]

    def attribute(suffix, col, y, kind="FLOAT_VECTOR"):
        n = node("GeometryNodeInputNamedAttribute", suffix, col, y, data_type=kind)
        n.inputs["Name"].default_value = name + " " + suffix
        return n.outputs[0]

    def sample(label, col, y, mesh, value, idx, kind="FLOAT_VECTOR"):
        n = node("GeometryNodeSampleIndex", label, col, y, data_type=kind, domain="POINT")
        link(mesh, n.inputs["Geometry"])
        link(value, n.inputs["Value"])
        link(idx, n.inputs["Index"])
        return n.outputs[0]

    src = node("NodeGroupInput", "Skinned sheet", 0, 400).outputs
    joined = node("GeometryNodeJoinGeometry", "Underlying surfaces", 6, -1140)
    for i in range(count):
        n = node("GeometryNodeObjectInfo", f"Surface {i + 1}", 1, -720 - i * 420, transform_space="RELATIVE")
        link(src[f"Surface {i + 1}"], n.inputs["Object"])
        link(n.outputs["Geometry"], joined.inputs[0])
        if not i:
            arch = n.outputs["Geometry"]

    # Recreate the bind frame from three live rib landmarks. The outward
    # vector belongs to the torso, not to either face of the folded sheet.
    pos = node("GeometryNodeInputPosition", "Current position", 1, -510).outputs[0]
    axes = node("ShaderNodeSeparateXYZ", "Rib landmarks", 1, -200)
    link(src["Thorax"], axes.inputs[0])
    a, b, c = [sample(label, 2, -350 * i, arch, pos, idx)
               for i, (label, idx) in enumerate(zip(("Medial", "Lateral", "Ventral"), axes.outputs, strict=True))]
    rot = node("FunctionNodeAxesToRotation", "Thoracic frame", 4, -150, primary_axis="X", secondary_axis="Y")
    link(op("Rib span", 3, -150, "SUBTRACT", b, a, True), rot.inputs[0])
    link(op("Rib arc", 3, -470, "SUBTRACT", c, a, True), rot.inputs[1])
    radial = node("FunctionNodeRotateVector", "Outward", 5, -90)
    link(attribute("direction", 4, -580), radial.inputs[0])
    link(rot.outputs[0], radial.inputs[1])
    axis = radial.outputs[0]
    packed = node("ShaderNodeSeparateXYZ", "Thickness, mobility, preload", 8, -1130)
    link(attribute("response", 7, -1130), packed.inputs[0])
    thickness, weight, preload = packed.outputs

    # Start beyond the muscles. Casting from the vertex itself would
    # miss a blade or a rib that has already passed through the sheet.
    reach = .090
    ray = node("GeometryNodeRaycast", "First support from outside", 8, -310, data_type="FLOAT")
    link(joined.outputs[0], ray.inputs["Target Geometry"])
    step = op("Probe length", 6, -260, "SCALE", axis, reach, True)
    link(op("Outside", 7, -260, "ADD", pos, step, True), ray.inputs["Source Position"])
    link(op("Inward", 7, -570, "SCALE", axis, -1., True), ray.inputs["Ray Direction"])
    ray.inputs["Ray Length"].default_value = reach + .045
    travel = op("Depth", 9, -280, "SUBTRACT", reach, ray.outputs["Hit Distance"])
    depth = op("Cover", 10, -280, "ADD", travel, thickness)
    positive = op("Compression only", 11, -280, "MAXIMUM", depth, 0.)
    load = op("Contact", 12, -280, "MULTIPLY", positive, ray.outputs["Is Hit"])
    pressure = op("Bound excursion", 13, -280, "MINIMUM", load, src["Limit"])

    # Transfer the pressure, never the positions. This preserves surface
    # detail and avoids collapsing the inner face against the outer face.
    outer = attribute("surface", 13, -680, "INT")
    both = sample("Across thickness", 14, -240, src["Geometry"], pressure, outer, "FLOAT")
    # RMS gives a narrow rib tip leverage over adjacent vertices
    # without passing its hard edge directly through the surface.
    if rms:
        both = op("Squared pressure", 15, -600, "MULTIPLY", both, both)
    spread = node("GeometryNodeBlurAttribute", "Spread load", 15, -240, data_type="FLOAT")
    link(both, spread.inputs["Value"])
    link(src["Spread"], spread.inputs["Iterations"])
    pressure = spread.outputs[0]
    if rms:
        root = node("ShaderNodeMath", "Effective pressure", 16, -600, operation="SQRT")
        link(pressure, root.inputs[0])
        pressure = root.outputs[0]
    free = op("Free border", 16, -240, "MULTIPLY", pressure, weight)
    change = op("Remove rest load", 17, -240, "SUBTRACT", free, preload)
    active = op("Unilateral", 18, -240, "MAXIMUM", change, 0.)
    amount = op("Engage", 19, -240, "MULTIPLY", active, src["Movement"])
    apply = node("GeometryNodeSetPosition", "Conform to support", 21, 400)
    link(src["Geometry"], apply.inputs["Geometry"])
    link(op("Lift sheet", 20, -240, "SCALE", axis, amount, True), apply.inputs["Offset"])
    skip = node("GeometryNodeSwitch", "Skip at rest", 22, 400, input_type="GEOMETRY")
    link(src["Movement"], skip.inputs["Switch"])
    link(src["Geometry"], skip.inputs["False"])
    link(apply.outputs[0], skip.inputs["True"])
    link(skip.outputs[0], node("NodeGroupOutput", "Result", 23, 400).inputs[0])
    return group


def install(obj, targets, axis, coverage, clearance, steps=12, limit=24., name="Thoracic drape",
            controls=("LowerBack", "Spine", "Spine1"), preload=1., rms=False):
    """Install at rest after skinning and return the movement driver. Distances in mm."""
    rig = obj.parent
    side = obj["side"]
    if targets[0].name != "Costal arch 06-10." + side or obj in targets:
        raise ValueError("Expected the ipsilateral rib arch and independent support surfaces")
    ids, basis = _frame(targets[0], 1. if side == "L" else -1.)
    points = positions(obj)
    axis = np.broadcast_to(axis, points.shape)
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    if not np.isfinite(axis).all():
        raise ValueError("Invalid support directions on " + obj.name)

    def attribute(suffix, field, data):
        kind = "INT" if field == "value" else "FLOAT_VECTOR"
        attr = obj.data.attributes.new(name + " " + suffix, kind, "POINT")
        if attr.name != name + " " + suffix:
            raise ValueError("Duplicate field: " + name)
        dtype = np.int32 if field == "value" else np.float32
        attr.data.foreach_set(field, np.ascontiguousarray(data, dtype=dtype).ravel())

    attribute("direction", "vector", axis @ basis.T)
    attribute("surface", "value", _outer(obj, points, axis))
    response = np.zeros_like(points, dtype=np.float32)
    response[:, 0] = .001 * np.asarray(clearance)
    response[:, 1] = coverage
    attribute("response", "vector", response)
    graph = bpy.context.evaluated_depsgraph_get()
    graph.update()
    before = positions(obj.evaluated_get(graph))
    mod = obj.modifiers.new(name, "NODES")
    mod.node_group = _group(name, len(targets), rms)

    def socket(label):
        return getattr(mod.properties.inputs, mod.node_group.interface.items_tree[label].identifier)

    for i, target in enumerate(targets):
        socket(f"Surface {i + 1}").value = target
    socket("Spread").value = steps
    socket("Limit").value = limit * .001
    socket("Thorax").value = ids
    socket("Movement").value = 1.
    obj.update_tag()
    graph.update()
    response[:, 2] = preload * np.linalg.norm(positions(obj.evaluated_get(graph)) - before, axis=1) * .001
    obj.data.attributes[name + " response"].data.foreach_set("vector", response.ravel())
    obj.data.update()
    driver = socket("Movement").driver_add("value").driver
    for i, bone in enumerate(controls):
        rotation(driver, rig, f"w{i}", bone, "W", "QUATERNION")
    distance = "".join(f"-w{i}*w{i}" for i in range(len(controls)))
    driver.expression = f"min(1.,max(0.,({len(controls)}.{distance}-.000001)*150.))"
    obj.update_tag()
    graph.update()
    return driver
