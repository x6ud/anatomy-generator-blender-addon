"""Reopen the delivered rig and exercise native pose operators without saving."""

import sys
from collections import Counter
from math import radians
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree


TARGET = Path(__file__).resolve().parents[1] / "output" / "ecorche_skeleton.blend"


def _update():
    bpy.context.view_layer.update()


def _clear():
    bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.pose.transforms_clear()
    bpy.ops.pose.select_all(action="DESELECT")
    _update()


def _points(obj):
    array = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", array)
    return array.reshape(-1, 3)


def check_topology(objects):
    from retopo import _part
    from surfaces import _array, _components

    sources = {str(_part(o)): o for o in objects}
    methods = Counter()
    for obj in objects:
        assert obj.get("retopo_status") == "remeshed", obj.name
        mesh = obj.data
        methods[obj["retopo_method"]] += 1
        assert len(mesh.polygons) <= max(80, 2.5 * obj["retopo_source_faces"]), obj.name
        assert len(mesh.loops) >= 3.95 * len(mesh.polygons), obj.name
        assert not _components(len(mesh.vertices), _array(mesh.edges, "vertices", 2)).any(), obj.name
        assert np.isfinite(_points(obj)).all(), obj.name
        if "retopo_mirror_source" in obj:
            source = obj["retopo_mirror_source"]
            donor = sources[source]
            assert len(mesh.polygons) == len(donor.data.polygons), obj.name
    print("Remeshed surfaces:", dict(methods))


def check_binding(rig):
    control = rig.data.collections["Control"]
    deform = rig.data.collections["Deform"]
    assert rig.mode == "POSE" and bpy.context.active_object == rig and rig.pose.use_auto_ik
    assert rig.data.display_type == "WIRE"
    assert not bpy.data.libraries and not bpy.data.texts
    assert control.is_visible and not deform.is_visible and len(control.bones) == 81
    assert all(len(b.collections) == 1 for b in rig.data.bones)
    assert all(not layer.is_visible for layer in rig.data.collections if layer != control)
    for bone in control.bones:
        p = rig.pose.bones[bone.name]
        assert not bone.use_deform
        if bone.parent:
            touching = (bone.head_local - bone.parent.tail_local).length < 1.e-5
            assert bone.use_connect == touching, p.name
            assert tuple(p.lock_location) == (not touching,) * 3, p.name
        for limit in p.constraints:
            if limit.type != "LIMIT_ROTATION":
                continue
            for i, axis in enumerate("xyz"):
                if getattr(limit, "use_limit_" + axis):
                    fixed = getattr(limit, "min_" + axis) == getattr(limit, "max_" + axis)
                    assert p.lock_rotation[i] == fixed, p.name
                    assert getattr(p, "lock_ik_" + axis) == fixed, p.name

    meshes = [o for o in bpy.context.scene.objects if "source_island" in o]
    joined = "Costal arch 06-10.L" in bpy.data.objects
    separate = "Sacrum and coccyx" in bpy.data.objects
    assert len(meshes) == (199 if joined else 207) + int(separate)
    graph = bpy.context.evaluated_depsgraph_get()
    for obj in meshes:
        assert obj.parent == rig and obj.modifiers["Skeleton"].object == rig, obj.name
        for group in obj.vertex_groups:
            assert deform.bones[group.name].use_deform
        assert all(abs(sum(w.weight for w in v.groups) - 1) < 1.e-5 for v in obj.data.vertices), obj.name
        delta = _points(obj.evaluated_get(graph)) - _points(obj)
        assert np.max(np.linalg.norm(delta, axis=1)) < 1.e-5, obj.name
    print(f"Rest pose: {len(meshes)} surfaces and {len(control.bones)} controls")


def check_drag(rig):
    drags = {
        "LeftForeArm": (0, -.24, .15), "RightForeArm": (0, -.24, .15),
        "LeftHand": (0, -.24, .15), "RightHand": (0, -.24, .15),
        "LeftFoot": (0, .20, .17), "RightFoot": (0, -.15, .12),
        "ShinControl.l": (0, .20, .17), "ShinControl.r": (0, .20, .17),
        "Spine": (.05, .03, -.01), "Spine1": (.10, -.08, -.03),
        "Neck1": (0, .05, -.04), "Head": (0, -.06, -.05),
    }
    for name, delta in drags.items():
        _clear()
        pose = rig.pose.bones[name]
        rig.data.bones.active = pose.bone
        pose.select = True
        target = pose.tail + Vector(delta)
        result = bpy.ops.transform.translate(value=delta, orient_type="GLOBAL")
        assert "FINISHED" in result
        _update()
        assert (pose.tail - target).length < .002, name
        assert pose.parent.matrix_basis.to_quaternion().angle > .001, name
        if name.endswith("Foot"):
            assert pose.parent.rotation_euler.x < -.1, name
        root = rig.pose.bones["Hips"]
        assert (root.tail - root.bone.tail_local).length < 1.e-5, name
    print(f"Auto IK: {len(drags)} drags")
    _clear()


def check_root(poses):
    # The vertebrae use Armature constraints in place of direct parenting.
    # They must translate with the pelvis exactly once.
    root = poses["Hips"]
    root.location = (.5, .7, -.4)
    root.rotation_euler = (.24, -1.7, .4)
    _update()
    move = root.matrix @ root.bone.matrix_local.inverted()
    for pose in poses:
        assert (pose.head - move @ pose.bone.head_local).length < 1.e-5, pose.name
    _clear()


def check_fingers(poses):
    for side, sign in (("l", -1), ("r", 1)):
        for digit in range(1, 6):
            tip = poses[f"Distal hand {digit}.{side}"].parent
            base = poses[f"Proximal hand {digit}.{side}"].parent
            base.rotation_euler.z = radians(sign * 32)
            tip.rotation_euler.z = radians(sign * 7)
            _update()
            # Check evaluated local rotations, including the middle joint.
            for pose in (tip, tip.parent) if digit != 1 else (tip,):
                rest = pose.parent.bone.matrix_local.inverted() @ pose.bone.matrix_local
                local = rest.inverted() @ pose.parent.matrix.inverted() @ pose.matrix
                assert abs(local.to_euler().z - radians(sign * (39 if pose == tip else 32))) < .001
            _clear()
    print("Independent finger curl and local tip adjustment on both hands")


def check_self_intersection(mesh):
    triangles = np.empty(3 * len(mesh.loop_triangles), np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles)
    triangles = triangles.reshape(-1, 3)
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], triangles.tolist(), all_triangles=True)
    for a, b in tree.overlap(tree):
        if a < b:
            assert not set(triangles[a]).isdisjoint(triangles[b]), (mesh.name, a, b)


def check_trunk(poses):
    for name in ("LowerBack", "Spine", "Spine1", "Neck1"):
        assert poses[name].bone.bbone_segments > 1
        poses[name].rotation_euler = tuple(map(radians, (9, 6, -7)))
    _update()
    graph = bpy.context.evaluated_depsgraph_get()
    for side in "lr":
        border = {}
        matched = 0
        arch = bpy.data.objects.get("Costal arch 06-10." + side.upper())
        for i in range(1, 13):
            rib = poses[f"Rib{i}-Start.{side}"]
            spine = poses[f"T{i}"]
            assert rib.parent == spine
            expected = spine.matrix @ spine.bone.matrix_local.inverted() @ rib.bone.head_local
            assert (rib.head - expected).length < 1.e-5
            assert (rib.head - rib.bone.head_local).length > .001
            if 6 <= i <= 10:
                if arch:
                    assert rib.name in arch.vertex_groups
                    assert f"Rib{i}.{side}" in arch.vertex_groups
                    continue
                # The first bound muscle study still has the old cut meshes.
                obj = bpy.data.objects[f"Rib {i:02d}.{side.upper()}"]
                original = _points(obj)
                moved = _points(obj.evaluated_get(graph))
                for source, result in zip(original, moved, strict=True):
                    key = source.tobytes()
                    if key in border:
                        assert np.linalg.norm(result - border[key]) < 1.e-5
                        matched += 1
                    border[key] = result
        if arch:
            import bmesh

            labels = {v.value for v in arch.data.attributes["rib_number"].data}
            assert labels == set(range(6, 11))
            mesh = bmesh.new()
            mesh.from_mesh(arch.data)
            if "--original" not in sys.argv:
                assert all(e.is_contiguous for e in mesh.edges), arch.name
            edges = np.array([[v.index for v in e.verts] for e in mesh.edges])
            mesh.free()
            initial = _points(arch)[edges]
            evaluated = arch.evaluated_get(graph)
            if "--original" not in sys.argv:
                check_self_intersection(arch.data)
                check_self_intersection(evaluated.data)
            posed = _points(evaluated)[edges]
            length = np.linalg.norm(initial[:, 1] - initial[:, 0], axis=1)
            ratio = np.linalg.norm(posed[:, 1] - posed[:, 0], axis=1) / length
            assert ratio.min() > .55 and ratio.max() < 1.45, (arch.name, ratio.min(), ratio.max())
        else:
            assert matched > 0
    print("Spine: moving rib heads and cartilage continuity")
    _clear()


def check_forearm(poses, prefix, side, sign):
    arm = poses[prefix + "ForeArm"]
    radius, ulna = poses["Radius." + side], poses["Ulna." + side]
    palm = poses["Palm." + side]
    for bend in (0, 85, 90, 95, 140):
        arm.rotation_euler = (0, 0, radians(-sign * bend))
        _update()
        # Compare the wrist itself. The custom limit space can introduce a
        # small roll roundoff near full flexion without displacing the pivot.
        rest = arm.bone.matrix_local @ arm.matrix_basis
        assert (arm.tail - rest @ Vector((0, arm.length, 0))).length < 1.e-5
        start, fixed = radius.matrix.copy(), ulna.matrix.copy()
        wrist = start.inverted() @ palm.head
        assert (arm.tail - ulna.tail).length < 1.e-5
        for twist in (-90, -45, 45, 90):
            arm.rotation_euler.y = radians(twist)
            _update()
            expected = start @ Matrix.Rotation(radians(twist), 4, "Y")
            # Check both heads and an off-axis point for the axial rotation.
            for point in ((0, 0, 0), (0, radius.length, 0), (.05, .1, 0)):
                v = Vector(point)
                assert (radius.matrix @ v - expected @ v).length < 1.e-5
            assert np.allclose(ulna.matrix, fixed, atol=1.e-5)
            assert (palm.head - expected @ wrist).length < 1.e-5
    _clear()


def check_knee(poses, side):
    thigh, shin = poses["ThighControl." + side], poses["ShinControl." + side]
    cap = poses["Patella." + side]
    femur = bpy.data.objects["Femur." + side.upper()]
    kneecap = bpy.data.objects["Patella." + side.upper()]
    thigh.rotation_euler.x = radians(90)
    _update()
    graph = bpy.context.evaluated_depsgraph_get()
    surface = BVHTree.FromObject(femur, graph)
    previous = 0
    for bend in range(5, 171):
        shin.rotation_euler.x = radians(-bend)
        _update()
        assert (shin.head - thigh.tail).length < 1.e-5
        assert cap.parent.rotation_euler.x < previous
        previous = cap.parent.rotation_euler.x
        points = _points(kneecap.evaluated_get(graph))
        nearest = min(surface.find_nearest(v)[3] for v in points)
        assert nearest < .002, (side, bend, nearest)
        assert not surface.overlap(BVHTree.FromObject(kneecap, graph)), (side, bend)
    _clear()


def check_biceps(obj):
    """Check both shoulder origins independently and the radial insertion."""
    graph = bpy.context.evaluated_depsgraph_get()
    side = obj["side"]

    def tree(name):
        return BVHTree.FromObject(bpy.data.objects[name + "." + side], graph)

    scapula = tree("Scapula")
    radius = tree("Radius")
    humerus = tree("Humerus")
    p = _points(obj)
    _, y, z = p.T
    arm = bpy.data.objects["Ecorche Rig"].data.bones["Humerus." + side.lower()]
    shoulder = arm.head_local
    for target, mask in (
            (scapula, (z > shoulder.z + .007) & (y < shoulder.y - .008)),
            (scapula, (z > shoulder.z + .007) & (y > shoulder.y - .003)),
            (radius, z < arm.tail_local.z - .03)):
        assert mask.any() and min(target.find_nearest(v)[3] for v in p[mask]) < .001, obj.name
    for v in p[z > shoulder.z - .073]:
        hit, normal, _, _ = humerus.find_nearest(v)
        assert (Vector(v) - hit).dot(normal) > -.003, obj.name


def check_rest_fit():
    graph = bpy.context.evaluated_depsgraph_get()
    muscles = {(o["anatomy"], o["side"]): o for o in bpy.data.collections["Sculpt Muscles"].all_objects}

    def tree(obj):
        return BVHTree.FromObject(obj, graph)

    pelvis = bpy.data.objects["Pelvis"]
    sacrum = bpy.data.objects["Sacrum and coccyx"]
    for obj in (pelvis, sacrum):
        assert obj["source_island"] == 138 and "Pelvis" in obj.vertex_groups
        if "--original" not in sys.argv:
            from retopo import _geometry, _topology
            assert _topology(_geometry(obj.data)) is not None, obj.name
    assert not tree(sacrum).overlap(tree(pelvis)), "Sacroiliac contact surfaces overlap"

    sternum = tree(bpy.data.objects["Sternum"])
    bones = bpy.data.objects["Ecorche Rig"].data.bones
    for side in "LR":
        # Test the joint locally so a contact anywhere on the long rib or
        # on another part of the joined arch cannot hide a detached head.
        for number in (10, 11, 12):
            name = "Costal arch 06-10." if number == 10 else f"Rib {number}."
            points = _points(bpy.data.objects[name + side])
            pivot = bones[f"Rib{number}-Start.{side.lower()}"].head_local
            head = points[np.linalg.norm(points - np.array(pivot), axis=1) < .012]
            spine = tree(bpy.data.objects[f"Vertebra T{number}"])
            assert len(head) and min(spine.find_nearest(p)[3] for p in head) < .002, (side, number)
        for number in range(1, 6):
            points = _points(bpy.data.objects[f"Rib {number:02d}.{side}"])
            end = points[np.abs(points[:, 0]) < .040]
            assert len(end) and min(sternum.find_nearest(p)[3] for p in end) < .002, (side, number)

        lat = tree(muscles["Latissimus dorsi", side])
        for number in range(9, 13):
            name = "Costal arch 06-10." if number <= 10 else f"Rib {number}."
            rib = bpy.data.objects[name + side]
            points = _points(rib)
            if number <= 10:
                labels = rib.data.attributes["rib_number"].data
                points = points[np.array([v.value for v in labels]) == number]
            x = abs(points[:, 0])
            posterior = points[(x > .052) & (x < .111) & (points[:, 1] > .025)]
            assert any(lat.find_nearest(p)[3] < .002 for p in posterior), (side, number, "latissimus")

        # The tip can be seated on its intended rib while the next rib
        # breaks through the slip. Test the sheet along the chest radius.
        center_y = .005 if "proportion_reference" in bpy.data.collections["Ecorche"] else .025
        max_penetration = .0035
        cage = {o.name: tree(o) for o in bpy.data.objects
                if o.name.startswith(("Rib ", "Costal arch ")) and o.name.endswith("." + side)}
        for number in range(1, 10):
            slip = muscles[f"Serratus anterior slip {number}", side]
            points = _points(slip)
            tip = points[slip["serratus_tip"]]
            key = f"Rib {number:02d}.{side}" if number <= 5 else f"Costal arch 06-10.{side}"
            rib = bpy.data.objects[key]
            _, _, face, distance = cage[key].find_nearest(tip)
            assert distance < .001, slip.name
            for p in points:
                outward = Vector((p[0], p[1] - center_y, 0.)).normalized()
                start = Vector(p) + .025 * outward
                assert all(t.ray_cast(start, -outward, .025 - max_penetration)[0] is None
                           for t in cage.values()), (slip.name, p)
            if number > 5:
                labels = rib.data.attributes["rib_number"].data
                assert number in {labels[i].value for i in rib.data.polygons[face].vertices}, slip.name

        phalanx = bpy.data.objects["Distal finger phalanx 2." + side]
        distal = tree(phalanx)
        end = _points(phalanx)
        for name in ("Extensor digitorum", "Extensor indicis"):
            points = _points(muscles[name, side])
            tip = points[(points[:, 2] < end[:, 2].max() + .002) &
                         (points[:, 1] < end[:, 1].max() + .003)]
            assert len(tip) and min(distal.find_nearest(p)[3] for p in tip) < .001, (name, side)

        for region, muscle, count in (("L", "Latissimus dorsi", 5), ("C", "Trapezius", 7)):
            sheet = tree(muscles[muscle, side])
            for n in range(1, count + 1):
                bone = bpy.data.objects[f"Vertebra {region}{n}"]
                p = _points(bone)
                half = p[:, 0] > 0 if side == "L" else p[:, 0] < 0
                tips = p[half & (p[:, 1] > p[:, 1].max() - .007)]
                if region == "L":
                    assert min(sheet.find_nearest(v)[3] for v in tips) < .003, (bone.name, side)
                else:
                    assert any(sheet.ray_cast(v + (0., .06, 0.), (0., -1., 0.), .06)[0] is not None
                               for v in tips), (bone.name, side)
    print("Rest fit: rib attachments, serratus and latissimus, index tendons, lumbar and cervical coverage")


def check_sculpt():
    parts = bpy.data.collections["Sculpt"].all_objects
    assert Counter(o["role"] for o in parts) == {"muscle": 176, "detail": 21, "support": 88}
    assert len({(o["subtool"], o["island"]) for o in parts}) == len(parts)
    guides = bpy.data.collections["Sculpt Support"]
    assert guides.hide_viewport and guides.hide_render
    images = set()
    for obj in parts:
        if obj["role"] != "muscle":
            continue
        if obj["anatomy"] == "Biceps brachii":
            check_biceps(obj)
        layer = obj.data.uv_layers.active
        assert layer and len(layer.data) == len(obj.data.loops), obj.name
        for node in obj.active_material.node_tree.nodes:
            if node.type == "TEX_IMAGE":
                assert node.image.packed_file and node.image.filepath.startswith("//")
                images.add(node.image.name)
    assert len(images) == 28
    print(f"Sculpt: {len(parts)} parts, {len(images)} packed images")


def check_skin(rig, parts):
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    count = 0
    for obj in parts:
        assert obj.parent == rig and obj.modifiers["Muscle"].object == rig, obj.name
        for group in obj.vertex_groups:
            assert rig.data.bones[group.name].use_deform, group.name
        assert all(abs(sum(g.weight for g in v.groups) - 1) < 1.e-5 for v in obj.data.vertices), obj.name
        keys = obj.data.shape_keys
        if keys:
            for curve in keys.animation_data.drivers:
                assert curve.is_valid and curve.driver.is_valid and curve.driver.is_simple_expression, obj.name
                count += 1

    def check_transform():
        root = poses["Hips"]
        mat = np.array(root.matrix @ root.bone.matrix_local.inverted())
        for obj in parts:
            expected = _points(obj) @ mat[:3, :3].T + mat[:3, 3]
            actual = _points(obj.evaluated_get(graph))
            assert np.max(np.linalg.norm(expected - actual, axis=1)) < 1.e-5, obj.name

    check_transform()
    poses["Hips"].location = (.2, .35, .6)
    poses["Hips"].rotation_euler = (.24, -1.7, .4)
    _update()
    check_transform()
    _clear()
    return count, check_transform


def check_tendons(rig, parts):
    graph = bpy.context.evaluated_depsgraph_get()
    fingers = {"Extensor digitorum": (2, 3, 4, 5), "Extensor indicis": (2,),
               "Extensor pollicis longus": (1,), "Extensor pollicis brevis": (1,)}
    tendons = {(o["anatomy"], o["side"]): o for o in parts if o["anatomy"] in fingers}
    assert len(tendons) == 8
    for side, sign in (("l", -1), ("r", 1)):
        # The four tips share a single mesh. Only one should move at a time.
        common = tendons["Extensor digitorum", side.upper()]
        tips = {}
        for digit in range(2, 6):
            index = common.vertex_groups[f"Distal hand {digit}.{side}"].index
            tips[digit] = [v.index for v in common.data.vertices
                           if any(g.group == index and g.weight > .9 for g in v.groups)]
            assert tips[digit], digit
        for digit in range(1, 6):
            control = rig.pose.bones[f"Proximal hand {digit}.{side}"].parent
            control.rotation_euler.z = radians(sign * 65)
            _update()
            for (name, hand), obj in tendons.items():
                if hand != side.upper():
                    continue
                moves = digit in fingers[name]
                keys = obj.data.shape_keys.key_blocks
                active = [k.name for k in keys if k.name.startswith("Wrap ") and k.value > .01]
                joints = 2 if digit == 1 else 3
                assert len(active) == (joints if moves else 0), obj.name
                assert all(k.endswith(f" {digit}.{side}") for k in active)
                delta = _points(obj.evaluated_get(graph)) - _points(obj)
                assert np.isfinite(delta).all()
                excursion = np.linalg.norm(delta, axis=1).max()
                assert (excursion > .01 if moves else excursion < 1.e-5), obj.name
                if obj == common:
                    for finger, indices in tips.items():
                        shift = np.linalg.norm(delta[indices], axis=1).max()
                        assert (shift > .01 if digit == finger else shift < 1.e-5), finger
            _clear()
    print("Both hands: separate finger branches and inherited joint corrections checked")


def check_tension(rig, arm, prefix, side, sign):
    """Measure the transverse bow along five long tendons, proximal to the carpus."""
    graph = bpy.context.evaluated_depsgraph_get()
    radius = rig.pose.bones["Radius." + side]
    palm = rig.data.bones["Palm." + side]
    control = rig.pose.bones[prefix + "ForeArm"]
    long = [obj for obj in arm.values() if obj["subtool"] in (8, 9) and obj["anatomy"] not in
            ("Anconeus", "Thenar group", "Deep thenar group", "Hypothenar group")]
    assert len(long) == 14
    for obj in long:
        for prefix_name in ("Span ", "Span Reverse "):
            assert prefix_name + obj["anatomy"] + "." + side in obj.vertex_groups, obj.name
    hand = rig.pose.bones[prefix + "Hand"]
    hand.rotation_euler.z = radians(60 * sign)
    _update()
    for obj in long:
        assert obj.data.shape_keys.key_blocks["Fibre tension"].value > .99, obj.name
    _clear()
    grid = np.arange(-132., -14., 8.)
    for twist in (-90, 0, 90):
        control.rotation_euler = (0., radians(sign * twist), radians(-105 * sign))
        _update()
        for obj in long:
            assert obj.data.shape_keys.key_blocks["Fibre tension"].value > .99, obj.name
        frame = radius.matrix @ radius.bone.matrix_local.inverted() @ palm.matrix_local
        bows = []
        for name in ("Extensor digiti minimi", "Extensor carpi ulnaris", "Palmaris longus",
                     "Flexor carpi ulnaris", "Flexor carpi radialis"):
            obj = arm[name]
            s = 1000. * (_points(obj) - np.asarray(palm.head_local)) @ np.asarray(palm.matrix_local.col[1].xyz)
            weights = np.exp(-.5 * ((grid[:, None] - s) / 7.)**2)
            p = _points(obj.evaluated_get(graph)) - np.asarray(frame.translation)
            local = 1000. * p @ np.asarray(frame)[:3, (0, 2)]
            center = (weights @ local) / weights.sum(axis=1, keepdims=True)
            line = np.linspace(center[0], center[-1], len(center))
            bows.append(np.linalg.norm(center - line, axis=1).max())
        assert np.mean(bows) < 3. and max(bows) < 5., (prefix, twist, bows)
    _clear()


def check_wrist(rig, parts):
    """Check the shaft pull, wrist ridge and attachment tracking on both sides."""
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    for prefix, side, sign in (("Left", "l", 1), ("Right", "r", -1)):
        arm = {o["anatomy"]: o for o in parts if o["side"] == side.upper()}
        assert len(arm) == 19 and "Wrist retinaculum" in arm
        check_tension(rig, arm, prefix, side, sign)
        palm = rig.data.bones["Palm." + side]
        common = arm["Extensor digitorum"]
        rest = _points(common)
        v = (rest - np.asarray(palm.head_local)) @ np.asarray(palm.matrix_local.col[1].xyz)
        shaft = (v > -.18) & (v < -.08)
        ridge = (v > -.013) & (v < -.007)

        def gap():
            bones = ("Radius", "Ulna", "Scaphoid", "Lunate", "Triquetrum", "Capitate")
            surfaces = [BVHTree.FromObject(bpy.data.objects[name + "." + side.upper()], graph)
                        for name in bones]
            points = _points(common.evaluated_get(graph))[ridge]
            return np.median([min(tree.find_nearest(p)[3] for tree in surfaces) for p in points])

        def travel():
            delta = _points(common.evaluated_get(graph)) - rest
            return np.median(delta[shaft] @ np.asarray(palm.matrix_local.col[1].xyz))

        neutral = gap()
        hand = poses[prefix + "Hand"]
        hand.rotation_euler.z = radians(-85 * sign)
        _update()
        assert gap() < neutral + .003, prefix
        assert travel() > .003, prefix
        hand.rotation_euler.z = radians(75 * sign)
        _update()
        assert travel() < -.003, prefix
        _clear()
        for digit in range(2, 6):
            poses[f"Proximal hand {digit}.{side}"].parent.rotation_euler.z = radians(-70 * sign)
        _update()
        assert travel() > .002, prefix
        assert np.max(np.abs((_points(common.evaluated_get(graph)) - rest)[ridge])) < 1.e-5
        hand.rotation_euler = (radians(25), 0., radians(-75 * sign))
        poses[prefix + "ForeArm"].rotation_euler = (0., radians(80), radians(-120 * sign))
        _update()
        for obj in arm.values():
            assert np.isfinite(_points(obj.evaluated_get(graph))).all(), obj.name
        for label in ("Pronator teres.", "Reverse Pronator teres."):
            span = poses["Span " + label + side]
            end = poses["Insertion " + label + side]
            assert (span.tail - end.head).length < 1.e-5, span.name
        _clear()
    print("Both forearms: wrist contact, finger and wrist excursion, combined flexion and twist")


def _volume(obj):
    """Enclosed volume in local coordinates on a closed muscle mesh."""
    triangles = obj.data.loop_triangles
    faces = np.empty((len(triangles), 3), dtype=np.int32)
    triangles.foreach_get("vertices", faces.ravel())
    p = _points(obj).astype(float)
    a, b, c = (p - p.mean(axis=0))[faces].transpose(1, 0, 2)
    return abs(np.einsum("ij,ij->", a, np.cross(b, c))) / 6.


def check_radial_pull(rig, arm, prefix, side, sign):
    """Compare excursion at the same material band during elbow and wrist motion."""
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    ulna = poses["Ulna." + side]
    radial = [arm[name] for name in ("Brachioradialis", "Extensor carpi radialis longus",
                                     "Extensor carpi radialis brevis")]
    lengths = [(_points(obj) - np.asarray(ulna.bone.head_local)) @ np.asarray(ulna.bone.matrix_local.col[1].xyz)
               for obj in radial]
    bands = [abs(s - .125) < .010 for s in lengths]

    def positions():
        _update()
        axis = np.asarray(ulna.matrix.col[1].xyz)
        return np.array([(_points(obj.evaluated_get(graph))[mask] - np.asarray(ulna.head)).mean(0) @ axis
                         for obj, mask in zip(radial, bands, strict=True)])

    neutral = positions()
    poses[prefix + "ForeArm"].rotation_euler.z = radians(-90 * sign)
    flexed = positions()
    br, long, short = neutral - flexed
    assert br > long > short and br > .003, (side, br, long, short)
    for direction in (-1, 1):
        poses[prefix + "Hand"].rotation_euler.z = radians(direction * 65 * sign)
        br, long, short = direction * (flexed - positions())
        assert abs(br) < 1.e-5 and short > long > .001, (side, br, long, short)
    _clear()


_RAISED_ARM = ((38, 26, 104), (71, 40, 97))
_OVERHEAD = (85, 50, 90)


def check_elbows(rig, parts):
    """Exercise both arms and measure the insertions on the posed bone meshes."""
    poses = rig.pose.bones
    graph = bpy.context.evaluated_depsgraph_get()
    for prefix, side, sign in (("Left", "l", 1), ("Right", "r", -1)):
        arm = {o["anatomy"]: o for o in parts if o["side"] == side.upper() and o["subtool"] in (7, 8)}
        suffix = "." + side
        upper = rig.data.bones["Humerus" + suffix]
        ulna = rig.data.bones["Ulna" + suffix]

        def local(name, bone):
            return (_points(arm[name]) - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]

        x, s, _ = local("Triceps brachii", ulna).T
        tips = {
            "Triceps brachii": ("Ulna", (s > 0.) & (sign * x < -.026)),
            "Biceps brachii": ("Radius", local("Biceps brachii", upper)[:, 1] > .328),
            "Brachialis": ("Ulna", local("Brachialis", upper)[:, 1] > .312),
        }
        check_radial_pull(rig, arm, prefix, side, sign)
        # Follow transverse sections from the scapular attachment into
        # the long head, excluding the separate lateral head.
        u, v, _ = local("Triceps brachii", upper).T
        sections = [(sign * u > .010) & (abs(v - level) < .004) for level in np.arange(12, 118, 8) * .001]
        for x, y, z in _RAISED_ARM:
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
            _update()
            triceps = arm["Triceps brachii"].evaluated_get(graph)
            check_self_intersection(triceps.data)
            moved = _points(triceps)
            bow = _axilla_bow(np.array([moved[mask].mean(axis=0) for mask in sections]))
            assert bow < .016, (side, "long head", x, y, z, bow)
        _clear()
        volumes = {name: _volume(arm[name]) for name in
                   ("Brachioradialis", "Biceps brachii", "Brachialis", "Pronator teres")}
        assert "Anconeus" + suffix in arm["Anconeus"].vertex_groups
        u, v, _ = local("Anconeus", ulna).T
        sector = np.rad2deg(np.arctan2(v, -sign * u))
        corner = (sector > -24.) & (sector < -8.)
        assert "Cubital crease" not in arm["Brachioradialis"].data.shape_keys.key_blocks
        for angle, twist, lift in (
                (0, 75, 0), (45, -60, 0), (77, -90, 0), (110, -107, 0),
                (60, 0, 120), (90, 0, 100), (120, 75, 60), (140, -75, 0)):
            poses[prefix + "Arm"].rotation_euler.z = radians(lift * sign)
            poses[prefix + "ForeArm"].rotation_euler = (0., radians(sign * twist), radians(-sign * angle))
            _update()
            for name, label in (("Brachioradialis", "Elbow"), ("Anconeus", "Olecranon"),
                                ("Triceps brachii", "Tendon")):
                keys = arm[name].data.shape_keys.key_blocks
                amount = sum(d * keys[f"{label} {d}"].value for d in (35, 70, 105, 140))
                assert abs(amount - angle) < .01, (name, side, amount, angle)
            anconeus = arm["Anconeus"].evaluated_get(graph)
            check_self_intersection(anconeus.data)
            if angle <= 110:
                assert arm["Anconeus"].data.shape_keys.key_blocks["Condyle contact"].value < 1.e-5
            if angle == 140:
                surface = BVHTree.FromObject(bpy.data.objects["Humerus" + suffix.upper()], graph)
                gaps = [surface.find_nearest(p)[3] for p in _points(anconeus)[corner]]
                median, outer = np.percentile(gaps, (50, 90))
                assert median < .004 and outer < .007, (side, median, outer)
            for name, rest_volume in volumes.items():
                ratio = _volume(arm[name].evaluated_get(graph)) / rest_volume
                lower = .85 if name == "Brachioradialis" else .89
                assert lower < ratio < 1.09, (name, side, angle, ratio)
            # Check the lateral position of the belly relative to the posed humerus.
            shaft = poses[upper.name]
            for name, center in (("Biceps brachii", .17), ("Brachialis", .21)):
                rest = local(name, upper)
                section = abs(rest[:, 1] - center) < .01
                points = _points(arm[name].evaluated_get(graph))[section] - np.asarray(shaft.head)
                dx = points @ np.asarray(shaft.matrix.col[0].xyz) - rest[section, 0]
                assert abs(dx.mean()) < .003, (name, side, angle, dx.mean())
            for name in ("Biceps", "Brachialis", "Triceps", "Long tendon", "Short tendon"):
                end = poses["Insertion " + name + suffix]
                span = poses["Span " + name + suffix]
                assert (span.tail - end.head).length < 1.e-5, span.name
            for name, (bone, mask) in tips.items():
                target = BVHTree.FromObject(bpy.data.objects[bone + suffix.upper()], graph)
                pts = _points(arm[name].evaluated_get(graph))
                assert np.isfinite(pts).all() and mask.any(), name
                gap = np.median([target.find_nearest(v)[3] for v in pts[mask]])
                assert gap < .005, (name, prefix, angle, gap)
        _clear()
    print("Both elbows: insertions, belly alignment, volume, radial tendon excursion and hinge motion")


def check_thenar(rig, parts):
    """Bend the thumb independently, then combine opposition with wrist motion."""
    poses = rig.pose.bones
    graph = bpy.context.evaluated_depsgraph_get()
    for prefix, side, sign in (("Left", ".l", 1), ("Right", ".r", -1)):
        muscles = [o for o in parts if o["anatomy"] in ("Thenar group", "Deep thenar group")
                   and o["side"] == side[-1].upper()]
        assert len(muscles) == 2
        for x, y, z, curl, wrist in (
                (30, 0, 0, 0, 0), (30, 18, 30, 70, 0), (-30, -18, 30, 70, 0),
                (30, 18, -30, 70, 85), (-30, -18, -30, 70, -85)):
            poses[prefix + "Thumb"].rotation_euler = (radians(x), radians(sign * y), radians(sign * z))
            poses["Proximal hand 1" + side].parent.rotation_euler.z = radians(-sign * curl)
            poses[prefix + "Hand"].rotation_euler.z = radians(sign * wrist)
            _update()
            tip = poses["Thenar tip" + side].head
            assert (tip - poses["Metacarpal 1" + side].tail).length < 1.e-5
            span = poses["Span Thenar group" + side]
            assert (span.tail - poses["Insertion Thenar group" + side].head).length < 1.e-5
            for obj in muscles:
                posed = obj.evaluated_get(graph)
                check_self_intersection(posed.data)
                ratio = _volume(posed) / _volume(obj)
                assert .75 < ratio < 1.15, (obj.name, x, y, z, ratio)
        _clear()
    print("Both thumbs: thenar attachments, self-intersection and volume")


def _groove_sections(cap, rest):
    """Fix five material points across each cut at each sampled shaft level."""
    from deltoid_fit import GROOVES
    from surfaces import _array

    tri = _array(cap.data.loop_triangles, "vertices", 3)
    tree = BVHTree.FromPolygons(rest.tolist(), tri.tolist(), all_triangles=True)

    def ray(y, angle):
        direction = np.array([-np.cos(angle), 0., np.sin(angle)])
        point, _, face, _ = tree.ray_cast(direction * 185. + (0., y, 0.), -direction)
        assert face is not None, (cap.name, y, angle)
        ids = tri[face]
        a, b, c = rest[ids]
        u, v = np.linalg.lstsq(np.column_stack((b - a, c - a)), np.asarray(point) - a, rcond=None)[0]
        return ids, (1. - u - v, u, v), np.hypot(point[0], point[2])

    rows = []
    for path in GROOVES:
        for y in range(-16, 101, 4):
            angle = np.deg2rad(np.interp(y, *np.transpose(path)))
            step = 8. / ray(y, angle)[2]
            rows.append([ray(y, angle + t * step) for t in range(-2, 3)])
    ids = np.array([[item[0] for item in row] for row in rows])
    weights = np.array([[item[1] for item in row] for row in rows])

    def depths(points):
        strip = np.sum(points[ids] * weights[..., None], axis=2)
        a, b, c, d, e = strip.reshape(len(GROOVES), -1, 5, 3).transpose(2, 0, 1, 3)
        n = np.cross(d - b, np.gradient(c, axis=1))
        n /= np.linalg.norm(n, axis=-1, keepdims=True).clip(.001)
        # Remove constant slope and broad curvature with a fourth difference.
        delta = (4. * (b + d) - (a + e) - 6. * c) / 6.
        return np.median(np.sum(n * delta, axis=-1), axis=1)

    return depths


def _clavicle_gap(graph, side, patch):
    """Measure contact without prescribing the tangent plane at the origin."""
    surface = BVHTree.FromObject(bpy.data.objects["Clavicle" + side.upper()], graph)
    return np.median([surface.find_nearest(pt)[3] for pt in patch])


def check_deltoids(rig, parts):
    """Check shoulder attachments independently of the helper bone weights."""
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    for prefix, side, sign in (("Left", ".l", 1), ("Right", ".r", -1)):
        cap = next(o for o in parts if o["anatomy"] == "Deltoid" and o["side"] == side[-1].upper())
        assert "Deltoid" + side in cap.vertex_groups
        bone = rig.data.bones["Humerus" + side]
        rest = _points(cap)
        u, v, w = ((rest - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]).T
        u *= sign
        collar = (v < -.058) & (w > .022)
        rest_gap = _clavicle_gap(graph, side, rest[collar])
        anchors = {
            "ScapulaBlade": (u > .048) & (v < .54 * u - .042),
            "Humerus": v > .139,
        }
        # Track the outer surface relative to the line between attachments.
        # A folded-in arch can retain most of the total mesh volume.
        local = np.column_stack((u, v, w))
        reference = local * (290. / bone.length)
        grooves = _groove_sections(cap, reference)
        rest_depth = grooves(reference)
        assert (rest_depth > (1., .1, .6)).all(), (side, rest_depth)
        rear = [(80, -7, -37), (76, 23, -52), (64, 54, -59), (43, 74, -63), (24, 90, -65),
                (0, 104, -66), (-10, 121, -43), (-17, 137, -22), (-18, 143, -12)]
        strip = np.array([np.argsort(np.linalg.norm(reference - p, axis=1))[:14] for p in rear])
        for label in ("Anterior", "Middle front", "Middle rear", "Posterior"):
            name = "Deltoid " + label + side
            assert name in cap.vertex_groups and name in rig.data.collections["Muscle Deform"].bones

        def patch(center):
            return np.argsort(np.linalg.norm(local - center, axis=1))[:50]

        top = patch((-.001, -.047, -.010))
        tip = patch((-.018, .141, -.009))
        lateral = patch((-.060, 0., -.006))
        anterior = patch((-.035, .045, .052))
        path = poses["Deltoid" + side].path_from_id("rotation_quaternion")
        drivers = [f for f in rig.animation_data.drivers if f.data_path == path]
        assert len(drivers) == 4
        for curve in drivers:
            assert curve.driver.is_simple_expression and curve.driver.is_valid and curve.is_valid
        volume = _volume(cap)
        for x, y, z, shrug in (
                (0, 0, 105, 0), (105, 0, 0, 0), (90, -85, 0, 0), (0, 0, 145, 0),
                (145, 0, 0, 0), (60, -26, 65, 23), (0, -65, 120, 15), (105, -45, 0, 20),
                (0, 0, 90, 0), (90, 0, 0, 0), (135, 0, 0, 0), (42, 60, 84, 0)):
            poses[prefix + "Shoulder"].rotation_euler.x = radians(shrug)
            poses["Scapula" + side].rotation_euler.x = radians(-shrug * .5)
            poses[prefix + "Arm"].rotation_euler = (radians(x), radians(y * sign), radians(z * sign))
            _update()
            posed = cap.evaluated_get(graph)
            check_self_intersection(posed.data)
            points = _points(posed)
            ratio = _volume(posed) / volume
            assert .75 < ratio < 1.15, (side, x, y, z, ratio)
            if (x, y, z) == (42, 60, 84):
                shoulder = (points - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]
                depth = grooves(shoulder * (sign, 1., 1.) * (290. / bone.length))
                bow = _axilla_bow(points[strip].mean(axis=1))
                assert bow < .103 and depth[0] > .6, (side, "oblique raise", bow, depth)
            elif not y and not shrug:
                shoulder = (points - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]
                depth = grooves(shoulder * (sign, 1., 1.) * (290. / bone.length))
                assert np.all(depth > .35 * rest_depth), (side, x, z, depth, rest_depth)
                if x >= 135:
                    bow = _axilla_bow(points[strip].mean(axis=1))
                    assert bow < .085, (side, "posterior deltoid", x, bow)
                plane = shoulder[:, [2, 1]] if x else shoulder[:, [0, 1]] * (-sign, 1.)
                start = plane[top].mean(axis=0)
                crest = plane[anterior if x else lateral].mean(axis=0)
                dx, dy = plane[tip].mean(axis=0) - start
                height = (crest - start) @ (dy, -dx) / np.hypot(dx, dy)
                assert height > .030, (side, x, z, height)
            gap = _clavicle_gap(graph, side, points[collar])
            assert gap < rest_gap + .001, (side, "clavicular contact", x, y, z, gap)
            for name, mask in anchors.items():
                target = poses[name + side]
                mat = np.asarray(target.matrix @ target.bone.matrix_local.inverted())
                expected = rest[mask] @ mat[:3, :3].T + mat[:3, 3]
                error = np.linalg.norm(points[mask] - expected, axis=1)
                assert mask.any() and np.median(error) < .002, (side, name, x, y, z, np.median(error))
        # The clavicular lip can slide in these raises. Measure the
        # gap to bone instead of pinning the original surface normal.
        _clear()
        for x, y, z in (*_RAISED_ARM, _OVERHEAD):
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
            _update()
            posed = cap.evaluated_get(graph)
            check_self_intersection(posed.data)
            points = _points(posed)
            gap = _clavicle_gap(graph, side, points[collar])
            bow = _axilla_bow(points[strip].mean(axis=1))
            assert gap < .004 and bow < .079, (side, "raised shoulder", x, y, z, gap, bow)
            assert .8 < _volume(posed) / volume < 1.15, (side, x, y, z)
        _clear()
        # At exactly 180 degrees Blender may choose the opposite quaternion.
        poses[prefix + "Arm"].rotation_euler.x = radians(179.99)
        _update()
        before = _points(cap.evaluated_get(graph))
        poses[prefix + "Arm"].rotation_euler.x = radians(180.)
        _update()
        check_self_intersection(cap.evaluated_get(graph).data)
        after = _points(cap.evaluated_get(graph))
        assert np.max(np.linalg.norm(after - before, axis=1)) < .0001, side
        _clear()
    print("Both deltoids: attachments, arch, volume, groove depths and posterior fibres during raises")


def _axilla_bow(points):
    """Maximal offset of a strip from the line joining its endpoints."""
    axis = points[-1] - points[0]
    direction = axis / np.linalg.norm(axis)
    delta = points - points[0]
    return np.linalg.norm(delta - (delta @ direction)[:, None] * direction, axis=1).max()


def _axilla_paths(rest, sign):
    """Track small patches on the sculpt, independent of skinning weights."""
    def path(name, samples, count=6):
        centers = np.array(samples) * (sign, 1., 1.) * .001
        return np.array([np.argsort(np.linalg.norm(rest[name] - c, axis=1))[:count] for c in centers])

    rim = path("Pectoralis major", [(74, -103, 1205), (100, -97, 1206), (122, -87, 1216), (140, -73, 1226),
                                    (158, -54, 1240), (171, -38, 1257), (186, -20, 1278), (200, 0, 1292),
                                    (214, 22, 1296), (204, 40, 1315)])
    middle = path("Pectoralis major", [(10, -107, 1276), (40, -125, 1265), (74, -124, 1257), (110, -112, 1263),
                                       (137, -90, 1279), (160, -66, 1295), (182, -29, 1307), (202, -1, 1311),
                                       (204, 40, 1315)])
    tendon = path("Latissimus dorsi", [(188, 50, 1280), (188, 43, 1310), (186, 37, 1335), (183, 30, 1359)], 12)
    border = path("Pectoralis major", [(135, -10, 1412), (153, -20, 1390), (171, -18, 1364)])
    return rim, middle, tendon, border


def _check_overhead(side, graph, arm, cap, rest, moved, middle):
    """Measure material drift, even when skin slides across the same surface."""
    pec = arm["Pectoralis major"]
    sign = 1 if side == ".l" else -1
    # Follow corresponding rest patches along the full visible border.
    landmarks = np.array([(124, 3, 1428), (135, -7, 1413), (149, -16, 1399), (154, -19, 1390),
                          (161, -20, 1382), (173, -17, 1365), (183, -11, 1350)]) * (sign, 1, 1) * .001

    def samples(obj):
        points = _points(obj)
        ids = [np.argmin(np.linalg.norm(points - c, axis=1)) for c in landmarks]
        return _points(obj.evaluated_get(graph))[ids]

    check_self_intersection(cap.evaluated_get(graph).data)
    drift = np.linalg.norm(samples(pec) - samples(cap), axis=1)
    assert np.median(drift) < .016 and max(drift) < .025, (side, "seam", drift)
    # The last sample turns around the shaft. Test the free approach
    # independently from that short wrap.
    path = moved["Pectoralis major"][middle].mean(axis=1)[:, [0, 2]]
    assert _axilla_bow(path) < .040 and _axilla_bow(path[4:-1]) < .005, (side, "tendon", path)

    # Permit contact at the humeral end but not across the scapular blade.
    lat = arm["Latissimus dorsi"]
    blade = BVHTree.FromObject(bpy.data.objects["Scapula" + side.upper()], graph)
    for _, face in blade.overlap(BVHTree.FromObject(lat, graph)):
        ids = lat.data.polygons[face].vertices[:]
        assert min(rest["Latissimus dorsi"][list(ids), 2]) > 1.35, (side, "scapula", face)


def _check_groove(side, graph, pec, cap):
    """Trace the visible lip in an oblique front view, including its distal turn."""
    sign = 1. if side == ".l" else -1.
    rest = _points(pec)
    ends = np.array([(124.4, 3.1, 1427.6), (217., 19., 1328.)]) * (sign, 1., 1.) * .001
    indices = [np.argmin(np.linalg.norm(rest - point, axis=1)) for point in ends]
    start, end = _points(pec.evaluated_get(graph))[indices]
    az, el = radians(15), radians(8)
    view = np.array([sign * np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    across = sign * np.cross(view, end - start)
    across /= np.linalg.norm(across)
    surfaces = [BVHTree.FromObject(o, graph) for o in (pec, cap)]

    def depth(tree, origin):
        distance = tree.ray_cast(origin, -view)[3]
        return distance if distance is not None else np.inf

    # Following corresponding vertices alone misses a fold if a different
    # part of the deltoid rolls over the visible edge.
    for t in np.linspace(.12, .77, 8):
        origin = start + t * (end - start) + .18 * view
        lo, hi = -.050, .050
        for _ in range(10):
            mid = .5 * (lo + hi)
            ray = origin + mid * across
            if depth(surfaces[0], ray) < depth(surfaces[1], ray):
                lo = mid
            else:
                hi = mid
        assert abs(mid) < .012, (side, "visible groove", t, mid)


def _check_roll(side, graph, poses, pec, cap):
    """A fixed point cannot detect an insertion rotating away from the shaft."""
    _clear()
    sign = 1 if side == ".l" else -1
    humerus = poses["Humerus" + side]
    arm = poses["LeftArm" if sign > 0 else "RightArm"]
    surface = BVHTree.FromObject(bpy.data.objects["Humerus" + side.upper()], graph)
    rest = _points(pec)
    contact = np.array([surface.find_nearest(p)[3] < .004 for p in rest])
    assert contact.sum() > 100

    def normals(obj):
        values = np.empty(3 * len(rest), np.float32)
        obj.data.vertices.foreach_get("normal", values)
        return values.reshape(-1, 3)[contact]

    reference = normals(pec)
    # In ZYX mode at Z=90, rolling the elevated shaft changes X.
    for x, y, z in ((0, -90, 0), (0, 60, 0), (0, 0, 90), (45, 0, 90),
                    (90, 0, 90), (90, -45, 0), (90, 60, 0)):
        arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        _update()
        moved = pec.evaluated_get(graph)
        check_self_intersection(moved.data)
        check_self_intersection(cap.evaluated_get(graph).data)
        inverse = np.asarray(humerus.bone.matrix_local @ humerus.matrix.inverted())
        patch = _points(moved)[contact] @ inverse[:3, :3].T + inverse[:3, 3]
        distance = np.linalg.norm(patch - rest[contact], axis=1)
        cosine = np.sum((normals(moved) @ inverse[:3, :3].T) * reference, axis=1)
        assert np.median(distance) < .009, (side, x, y, z, "insertion", np.median(distance))
        assert np.median(cosine) > .86, (side, x, y, z, "normal", np.median(cosine))
    _clear()


def _check_forward_fibres(side, graph, poses, pec, cap):
    """Hold the shaft direction fixed while changing roll on the ZYX control."""
    from surfaces import _array

    _clear()
    sign = 1 if side == ".l" else -1
    arm = poses["LeftArm" if sign > 0 else "RightArm"]
    shaft = poses["Humerus" + side]
    samples = []
    for obj in (pec, cap):
        a, b = _array(obj.data.edges, "vertices", 2).T
        normal = _array(obj.data.vertices, "normal", 3, np.float32)
        p = _points(obj)
        mid = .5 * (p[a] + p[b])
        # Only measure folds on formerly smooth faces, excluding the
        # natural turn around the thin edges and the sculpted grooves.
        smooth = np.linalg.norm(normal[a] - normal[b], axis=1) < .205
        if obj == pec:
            x, _, z = mid.T
            face = (z > 1.300) & (z < 1.425) & (abs(x) > .060) & (abs(x) < .181)
            face &= normal[a, 1] + normal[b, 1] < -1.05
        else:
            bone = shaft.bone
            local = (mid - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]
            u, v, w = (local * (290. / bone.length)).T
            face = (v > -40.) & (v < 120.) & (w > 8.) & (sign * u < 38.)
        keep = smooth & face
        assert keep.sum() > 500, obj.name
        samples.append((obj, a[keep], b[keep], _volume(obj)))

    for x, y, z in ((134.602, -60, 38.460), (119.179, -45, 26.091), (110.969, -30, 21.044),
                    (100.079, 0, 18.118), (89.190, 30, 21.044), (80.980, 45, 26.091), (65.556, 60, 38.460)):
        arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        _update()
        assert (shaft.tail - shaft.head).normalized().y < -.9999, (side, x, y, z)
        for obj, a, b, volume in samples:
            moved = obj.evaluated_get(graph)
            check_self_intersection(moved.data)
            assert .75 < _volume(moved) / volume < 1.16, (obj.name, x, y, z)
            n = _array(moved.data.vertices, "normal", 3, np.float32)
            turn = np.linalg.norm(n[a] - n[b], axis=1)
            percentile, limit = (90, .135) if obj == pec else (99, .38)
            value = np.percentile(turn, percentile)
            assert value < limit, (obj.name, "forward folds", x, y, z, value)
    _clear()


def _check_raised_folds(side, graph, poses, pec, cap):
    """Measure the free pectoral tendon and the two clavicular lips."""
    from surfaces import _array

    sign = 1 if side == ".l" else -1
    bone = poses["Humerus" + side].bone
    samples = []
    for obj in (pec, cap):
        a, b = _array(obj.data.edges, "vertices", 2).T
        rest = _points(obj)
        mid = .5 * (rest[a] + rest[b])
        n = _array(obj.data.vertices, "normal", 3, np.float32)
        smooth = np.linalg.norm(n[a] - n[b], axis=1) < .20
        if obj == pec:
            x, y, z = mid.T
            root = (abs(x) > .070) & (abs(x) < .146) & (z > 1.394) & (y < .012)
            tendon = (abs(x) > .149) & (z > 1.299) & (z < 1.388) & (y > -.041) & (y < .005)
            samples.append((obj, a[smooth & tendon], b[smooth & tendon], 99, .28))
        else:
            local = (mid - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]
            u, v, w = (local * (290. / bone.length)).T
            root = (v < 14.) & (v > -61.) & (w > 14.) & (u * sign > -37.)
        samples.append((obj, a[smooth & root], b[smooth & root], 90, .245 if obj == cap else .22))

    # Follow material points on both lips. A straight but stationary
    # edge would pass the local curvature checks below.
    lips = []
    for obj, point in ((pec, (125, 0, 1426)), (cap, (129, 1, 1421))):
        center = np.array(point) * (sign, 1., 1.) * .001
        lips.append((obj, np.argsort(np.linalg.norm(_points(obj) - center, axis=1))[:12]))
    for x, y, z in (*_RAISED_ARM, _OVERHEAD):
        poses["LeftArm" if sign > 0 else "RightArm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
        _update()
        check_self_intersection(pec.evaluated_get(graph).data)
        for obj, ids in lips:
            crest = _points(obj.evaluated_get(graph))[ids, 2].mean()
            assert crest > 1.444, (obj.name, x, y, z, "clavicular lift", crest)
        for obj, a, b, percentile, limit in samples:
            n = _array(obj.evaluated_get(graph).data.vertices, "normal", 3, np.float32)
            turn = np.percentile(np.linalg.norm(n[a] - n[b], axis=1), percentile)
            assert turn < limit, (obj.name, x, y, z, "raised folds", turn)
    _clear()


def _check_swept_arm(side, graph, poses, pec, cap, rim, middle):
    """Track material area, migration down the shaft and the two free tendon paths."""
    from surfaces import _array

    _clear()
    sign = 1 if side == ".l" else -1
    arm = poses["LeftArm" if sign > 0 else "RightArm"]
    shaft = poses["Humerus" + side]
    bone = shaft.bone
    rest = _points(cap)
    u, v, w = ((rest - np.asarray(bone.head_local)) @ np.asarray(bone.matrix_local)[:3, :3]).T
    wall = (u * sign < -.034) & (v >= .065) & (v < .110)
    front = (v > -.048) & (v < .096) & (w > .028)
    triangles = _array(cap.data.loop_triangles, "vertices", 3)
    i, j, k = triangles[front[triangles].all(axis=1)].T

    def area(p):
        return np.linalg.norm(np.cross(p[j] - p[i], p[k] - p[i]), axis=1).sum() * .5

    for x, y, z in ((35, 0, 110), (25, -30, 110), (25, -30, 90)):
        arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        _update()
        shoulder = cap.evaluated_get(graph)
        fan = pec.evaluated_get(graph)
        check_self_intersection(shoulder.data)
        check_self_intersection(fan.data)
        moved = _points(shoulder)
        volume = _volume(shoulder) / _volume(cap)
        surface = area(moved) / area(rest)
        assert .79 < volume < 1.13, (side, x, z, "deltoid volume", volume)
        if y:
            assert surface > .82, (side, x, z, "anterior deltoid area", surface)
        reach = (moved[wall] - np.asarray(shaft.head)) @ np.asarray((shaft.tail - shaft.head).normalized())
        assert np.mean(reach) < .119, (side, x, z, "outer wall", np.mean(reach))
        # Stop at the bicipital groove. The cuff beyond it wraps onto bone.
        for path in (rim[4:], middle[3:]):
            bow = _axilla_bow(_points(fan)[path].mean(axis=1))
            assert bow < .028, (side, x, z, "free tendon", bow)

    # A folded anterior belly can keep its area while turning edge-on.
    x, y, z = _OVERHEAD
    arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
    _update()
    p = _points(cap.evaluated_get(graph))
    normals = np.cross(p[j] - p[i], p[k] - p[i])
    exposure = .5 * np.maximum(0., -normals[:, 1]).sum()
    assert exposure > .0035, (side, "anterior projection", exposure)

    # The short return around the biceps can kink even with a taut
    # sternal span. Track the same three patches across this bend.
    sites = np.array([(212, 8, 1314), (218, 16, 1319), (222, 24, 1312)]) * (sign, 1., 1.) * .001
    rest = _points(pec)
    turn = np.array([np.argsort(np.linalg.norm(rest - c, axis=1))[:4] for c in sites])
    arm.rotation_euler = tuple(map(radians, (17, sign * 6, sign * 118)))
    _update()
    fan = pec.evaluated_get(graph)
    check_self_intersection(fan.data)
    p = _points(fan)
    a, b = np.diff(p[turn].mean(axis=1), axis=0)
    assert a @ b > .5 * np.linalg.norm(a) * np.linalg.norm(b), (side, "bicipital turn", a, b)
    for path in (rim[4:], middle[3:]):
        bow = _axilla_bow(p[path].mean(axis=1))
        assert bow < .022, (side, "raised tendon", bow)
    _clear()


def _check_shaft_contacts(side, graph, poses, pec, cap, biceps):
    """Test fixed material pairs and nearest surfaces independently."""
    from mathutils.kdtree import KDTree

    _clear()
    sign = 1 if side == ".l" else -1
    arm = poses["LeftArm" if sign > 0 else "RightArm"]
    shaft = poses["Humerus" + side]
    axis = np.asarray(shaft.bone.matrix_local.col[1].xyz)
    rest = {o: _points(o) for o in (pec, cap, biceps)}
    patches = []
    # The proximal tendon roots continue up to the scapula. Start below
    # them and test the lateral strip down to the deltoid insertion separately.
    for target, bands in ((pec, ((biceps, .035, .110),)),
                          (cap, ((biceps, .035, .095), (biceps, .095, .147), (pec, .035, .110)))):
        tree = KDTree(len(rest[target]))
        for i, point in enumerate(rest[target]):
            tree.insert(point, i)
        tree.balance()
        for source, lo, hi in bands:
            along = (rest[source] - np.asarray(shaft.bone.head_local)) @ axis
            i = np.flatnonzero((along >= lo) & (along < hi))
            j = np.array([tree.find(rest[source][k])[1] for k in i])
            delta = rest[source][i] - rest[target][j]
            close = np.linalg.norm(delta, axis=1) < .003
            assert close.sum() > 100, (side, source.name, target.name, lo)
            patches.append((source, target, i[close], j[close], delta[close], lo))

    for x, y, z in ((0, -90, 0), (0, 60, 0), (0, 0, 90), (45, 0, 90), (90, 0, 90),
                    (0, -90, 90), (0, 60, 90), (90, -45, 0), (90, 60, 0), (17, 6, 118)):
        arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        _update()
        moved = {o: _points(o.evaluated_get(graph)) for o in rest}
        surfaces = {o: BVHTree.FromObject(o, graph) for o in (pec, cap)}
        rotation = np.asarray(shaft.matrix @ shaft.bone.matrix_local.inverted())[:3, :3]
        for source, target, i, j, delta, lo in patches:
            error = moved[source][i] - moved[target][j] - delta @ rotation.T
            slip = np.percentile(np.linalg.norm(error, axis=1), 90)
            gap = np.percentile([surfaces[target].find_nearest(p)[3] for p in moved[source][i]], 90)
            assert slip < .015 and gap < .008, (side, x, y, z, source.name, target.name, lo, slip, gap)

    # At the rotation stops the two sheets can slide, but the deltoid
    # should not double back at the clavicle or the tuberosity.
    for x, y, z in ((-50, 0, 110), (-65, 0, 115), (0, 45, 165), (0, 60, 165), (45, 60, 125),
                    (60, 60, 145), (120, 60, 30), (90, 55, 95), (95, 55, 85),
                    (38, 26, 145), (38, 26, 160)):
        arm.rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        _update()
        check_self_intersection(cap.evaluated_get(graph).data)
    _clear()


def _check_posterior_fold(side, graph, poses, lat):
    """Follow the same strip as the clavicle and blade move independently."""
    _clear()
    sign = 1 if side == ".l" else -1
    prefix = "Left" if sign > 0 else "Right"
    samples = np.array([(168, 68, 1150), (179, 68, 1182), (184, 61, 1205), (187, 56, 1230),
                        (190, 47, 1260), (192, 46, 1284), (193, 45, 1305), (192, 43, 1325),
                        (187, 36, 1345), (183, 30, 1358)]) * (sign, 1., 1.) * .001
    rest = _points(lat)
    strip = np.array([np.argsort(np.linalg.norm(rest - p, axis=1))[:8] for p in samples])
    for lift, tilt, raise_arm in ((40, 0, 0), (0, -40, 0), (30, -18, 115)):
        poses[prefix + "Shoulder"].rotation_euler.x = radians(lift)
        poses["Scapula" + side].rotation_euler.x = radians(tilt)
        poses[prefix + "Arm"].rotation_euler.z = radians(raise_arm * sign)
        _update()
        moved = lat.evaluated_get(graph)
        check_self_intersection(moved.data)
        bow = _axilla_bow(_points(moved)[strip].mean(axis=1))
        assert bow < .039, (side, lift, tilt, raise_arm, "posterior fold", bow)
    _clear()


def _check_top_view(side, graph, poses, arm, cap):
    """Track the rolled cap, upper chest and free edge above the scapula."""
    sign = 1 if side == ".l" else -1
    prefix = "Left" if sign > 0 else "Right"
    shaft = poses["Humerus" + side]
    lat = arm["Latissimus dorsi"]
    pec = arm["Pectoralis major"]
    x, y, z = _points(lat).T
    lip = []
    for lateral in range(50, 145, 12):
        strip = np.flatnonzero((abs(x * sign - lateral * .001) < .005) & (y > .084))
        lip.append(strip[np.argmax(z[strip])])
    support = [arm[name] for name in ("Infraspinatus", "Teres major", "Rhomboid")]
    support.append(bpy.data.objects["Scapula" + side.upper()])
    path = np.array([(47, -41, 1443), (80, -10, 1445), (110, 0, 1439), (124, 3, 1427),
                     (143, -12, 1406), (160, -20, 1381), (172, -17, 1365), (183, -11, 1350),
                     (195, 0, 1340), (204, 17, 1330), (204, 40, 1315)]) * (sign, 1., 1.) * .001
    rest = _points(pec)
    patches = [np.argsort(np.linalg.norm(rest - p, axis=1))[:15] for p in path]
    _clear()
    for x, y, z, lift, tilt, elbow in ((71.3, -28, 74.9, 15, -8, -71), (74.7, -7.6, 99.2, 23, -12, -54)):
        poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, sign * y, sign * z)))
        poses[prefix + "ForeArm"].rotation_euler.z = radians(sign * elbow)
        poses[prefix + "Shoulder"].rotation_euler.x = radians(lift)
        poses["Scapula" + side].rotation_euler.x = radians(tilt)
        _update()
        for obj in (cap, pec, lat):
            check_self_intersection(obj.evaluated_get(graph).data)
        # Measure posterior reach without following the shaft's roll.
        axis = np.asarray((shaft.tail - shaft.head).normalized())
        rear = sign * np.cross((0., 0., 1.), axis)
        rear /= np.linalg.norm(rear)
        delta = _points(cap.evaluated_get(graph)) - np.asarray(shaft.head)
        along = delta @ axis
        section = delta[(along > .068) & (along < .110)]
        height = section @ (sign * np.cross(axis, rear))
        assert (section @ rear).max() < .073 and height.max() > .069, (side, z, "shoulder section")
        bow = _axilla_bow(_points(pec.evaluated_get(graph))[patches].mean(axis=1)[:, :2])
        assert bow < .027, (side, z, "top groove", bow)
        trees = [BVHTree.FromObject(obj, graph) for obj in support]
        gaps = [min(tree.find_nearest(p)[3] for tree in trees) for p in _points(lat.evaluated_get(graph))[lip]]
        assert np.median(gaps) < .009 and max(gaps) < .017, (side, z, "back", gaps)
    _clear()


def check_shoulder_girdle(rig, parts):
    """Exercise the two axillary folds and the muscles sliding on the chest."""
    from surfaces import _array

    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    for prefix, side, sign in (("Left", ".l", 1), ("Right", ".r", -1)):
        arm = {o["anatomy"]: o for o in parts if o["side"] == side[-1].upper()
               and (o["subtool"] in (4, 5) or o["anatomy"] == "Pectoralis major")
               and o["anatomy"] not in ("Trapezius", "Deltoid")}
        assert len(arm) == 15
        rest = {name: _points(obj) for name, obj in arm.items()}
        pec_obj = arm["Pectoralis major"]
        assert set(pec_obj.vertex_groups.keys()) == {
            "Sternum", "Clavicle-X" + side, "Span Pectoral sternal" + side, "Span Pectoral clavicular" + side}
        # Track the same front-facing edges across the fan, excluding the
        # thin rim where the surface turns back towards the ribs.
        a, b = _array(pec_obj.data.edges, "vertices", 2).T
        positions = rest["Pectoralis major"]
        x, _, z = ((positions[a] + positions[b]) * .5).T
        normal = _array(pec_obj.data.vertices, "normal", 3, np.float32)
        face = (normal[a, 1] + normal[b, 1] < -1.1) & (np.abs(x) > .015) & (np.abs(x) < .165)
        face &= (z > 1.210) & (z < 1.400)
        edge_a, edge_b = a[face], b[face]
        rim, middle, tendon, border = _axilla_paths(rest, sign)
        cap = next(o for o in parts if o["anatomy"] == "Deltoid" and o["side"] == side[-1].upper())
        volumes = {name: _volume(obj) for name, obj in arm.items()}
        anchors = []

        def patch(name, point, bone, tolerance, count=15):
            dist = np.linalg.norm(rest[name] - np.array(point) * .001, axis=1)
            anchors.append((name, np.argsort(dist)[:count], bone, tolerance))

        patch("Pectoralis major", (sign * 5, -83, 1320), "Sternum", .001)
        collar = np.array((sign * .077, -.008, 1.444))
        clavicular_origin = np.argsort(np.linalg.norm(positions - collar, axis=1))[:15]
        patch("Pectoralis major", (sign * 204, 40, 1315), "Humerus" + side, .006, 10)
        patch("Rhomboid", (sign * 93, 108, 1265), "ScapulaBlade" + side, .001)
        patch("Rhomboid", (sign * 3, 76, 1480), "C7", .002)
        for name in ("Teres major", "Teres minor", "Infraspinatus"):
            span = rig.data.bones["Span " + name + side]
            patch(name, span.head_local * 1000, "ScapulaBlade" + side, .002, 10)
            patch(name, span.tail_local * 1000, "Humerus" + side, .0035, 10)
        z = rest["Latissimus dorsi"][:, 2]
        anchors.extend((("Latissimus dorsi", z < .99, "Pelvis", .001),
                        ("Latissimus dorsi", z > 1.3575, "Humerus" + side, .004)))

        for x, y, z, lift, tilt, bend in (
                (0, 0, 90, 0, 0, (0, 0, 0)), (0, 0, 145, 0, 0, (0, 0, 0)),
                (80, 0, 0, 0, 0, (0, 0, 0)), (95, -45, 0, 0, 0, (0, 0, 0)),
                (135, 0, 0, 0, 0, (0, 0, 0)), (93, 32, 106, 29, -10, (0, 0, 0)),
                (130, 45, 0, 0, 0, (0, 0, 0)), (42, 60, 84, 0, 0, (0, 0, 0)),
                (0, -40, 165, 26, -5, (0, 0, 0)), (60, -26, 65, 23, -11, (0, 0, 0)),
                (0, 0, 0, 18, -12, (10, 12, 0)), (0, 0, 0, 0, 0, (-16, 0, 18))):
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
            poses[prefix + "Shoulder"].rotation_euler.x = radians(lift)
            poses["Scapula" + side].rotation_euler.x = radians(tilt)
            for bone, scale in (("LowerBack", 1.), ("Spine", .55), ("Spine1", .4)):
                poses[bone].rotation_euler = tuple(radians(v * scale) for v in bend)
            _update()
            moved = {}
            for name, obj in arm.items():
                posed = obj.evaluated_get(graph)
                moved[name] = _points(posed)
                ratio = _volume(posed) / volumes[name]
                assert .71 < ratio < 1.34, (obj.name, x, y, z, lift, bend, ratio)
                check_self_intersection(posed.data)
            gap = _clavicle_gap(graph, side, moved["Pectoralis major"][clavicular_origin])
            assert gap < .004, (side, "pectoral contact", x, y, z, gap)
            for name, ids, bone, tolerance in anchors:
                target = poses[bone]
                mat = np.asarray(target.matrix @ target.bone.matrix_local.inverted())
                expected = rest[name][ids] @ mat[:3, :3].T + mat[:3, 3]
                err = np.median(np.linalg.norm(expected - moved[name][ids], axis=1))
                assert err < tolerance, (side, name, bone, x, y, z, lift, err)
            if (x, y, z) in ((135, 0, 0), (130, 45, 0), (42, 60, 84)):
                normal = _array(pec_obj.evaluated_get(graph).data.vertices, "normal", 3, np.float32)
                turn = np.linalg.norm(normal[edge_a] - normal[edge_b], axis=1)
                assert np.percentile(turn, 90) < .165, (side, "pectoral folds", x, y, np.percentile(turn, 90))
            # Project the pectoral fan into the front view: depth still
            # follows the rib cage. Check the free tendon in all three axes.
            if (x, y, z) in ((0, 0, 145), (135, 0, 0)):
                pec = moved["Pectoralis major"]
                for ids, limit in ((rim, .040), (middle, .050)):
                    bow = _axilla_bow(pec[ids].mean(axis=1)[:, [0, 2]])
                    assert bow < limit, (side, "pectoral fan", x, z, bow, limit)
                bow = _axilla_bow(moved["Latissimus dorsi"][tendon].mean(axis=1))
                assert bow < .012, (side, "latissimus tendon", x, z, bow)
            if (x, y, z) == (93, 32, 106):
                _check_overhead(side, graph, arm, cap, rest, moved, middle)
            if (x, y, z) in ((95, -45, 0), (135, 0, 0), (93, 32, 106)):
                surface = BVHTree.FromObject(cap, graph)
                centers = moved["Pectoralis major"][border].mean(axis=1)
                gaps = [surface.find_nearest(c)[3] for c in centers]
                assert max(gaps) < .015, (side, "deltopectoral border", x, y, gaps)
            if lift or any(bend):
                for i in range(1, 10):
                    label = f"Serratus anterior slip {i}"
                    tip = moved[label][arm[label]["serratus_tip"]]
                    name = f"Rib {i:02d}" if i < 6 else "Costal arch 06-10"
                    surface = BVHTree.FromObject(bpy.data.objects[name + side.upper()], graph)
                    assert surface.find_nearest(tip)[3] < .001, (side, label, lift, bend)
        # Approximate the six scan directions, including humeral roll.
        _clear()
        for x, y, z, lift, tilt, elbow in (
                (1, -12, 4, 0, 0, 4), (64, -67, 51, 2, -1, -24), (50, -50, 43, 4, -3, -53),
                (83, -42, 81, 9, -4, -71), (85, -29, 87, 15, -8, -68), (88, -14, 102, 23, -12, -48),
                (0, 0, 105, 0, 0, 0), (0, 0, 135, 0, 0, 0)):
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
            poses[prefix + "ForeArm"].rotation_euler.z = radians(elbow * sign)
            poses[prefix + "Shoulder"].rotation_euler.x = radians(lift)
            poses["Scapula" + side].rotation_euler.x = radians(tilt)
            _update()
            for obj in (arm["Pectoralis major"], cap, arm["Latissimus dorsi"]):
                check_self_intersection(obj.evaluated_get(graph).data)
            if z >= 80:
                _check_groove(side, graph, arm["Pectoralis major"], cap)
        # In extreme compression a shared edge must yield before
        # either side folds back on itself.
        _clear()
        for x, y, z in ((120, 60, 40), (145, 30, 40), (145, 60, 80), (160, 60, 80),
                        (105, -70, 0), (105, 25, 0), (115, 35, 0), (115, 50, 0), (120, 55, 0),
                        (130, 55, 0), (130, 60, 0)):
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
            _update()
            for obj in (pec_obj, cap):
                check_self_intersection(obj.evaluated_get(graph).data)
        for x, y, z in ((145, 32, 0), (0, 32, 165), (0, -45, 165), (0, -85, 165), (165, -85, 0),
                        (0, 0, 145), (180, 45, 0), (180, 60, 0),
                        (90, 45, 90), (90, 60, 90), (165, -110, 0), (60, -110, 80),
                        (120, 60, 40), (145, 30, 40), (160, 30, 80)):
            _clear()
            poses[prefix + "Arm"].rotation_euler = tuple(map(radians, (x, y * sign, z * sign)))
            poses[prefix + "Shoulder"].rotation_euler.x = radians(26)
            poses["Scapula" + side].rotation_euler.x = radians(-10)
            _update()
            for obj in (arm["Pectoralis major"], cap):
                check_self_intersection(obj.evaluated_get(graph).data)
        poses[prefix + "Shoulder"].rotation_euler.x = radians(55)
        poses["Scapula" + side].rotation_euler.x = radians(-55)
        poses[prefix + "Arm"].rotation_euler = (0, 0, radians(145 * sign))
        _update()
        check_self_intersection(arm["Latissimus dorsi"].evaluated_get(graph).data)
        _check_roll(side, graph, poses, arm["Pectoralis major"], cap)
        _check_forward_fibres(side, graph, poses, pec_obj, cap)
        _check_raised_folds(side, graph, poses, pec_obj, cap)
        _check_swept_arm(side, graph, poses, pec_obj, cap, rim, middle)
        biceps = next(o for o in parts if o["anatomy"] == "Biceps brachii" and o["side"] == side[-1].upper())
        _check_shaft_contacts(side, graph, poses, arm["Pectoralis major"], cap, biceps)
        _check_posterior_fold(side, graph, poses, arm["Latissimus dorsi"])
        _check_top_view(side, graph, poses, arm, cap)
    print("Both shoulders: pectoralis, cuff, teres major, latissimus, rhomboids and nine rib slips")


def check_back_layers(rig, parts):
    """Separate moving sheet faces from the hidden side and bony attachments."""
    from surfaces import _array

    graph = bpy.context.evaluated_depsgraph_get()
    _clear()
    for prefix, side, sign in (("Left", "L", 1), ("Right", "R", -1)):
        back = {o["anatomy"]: o for o in parts if o["side"] == side}
        lat, trap = back["Latissimus dorsi"], back["Trapezius"]
        blade = bpy.data.objects["Scapula." + side]
        ribs = [bpy.data.objects[n + "." + side] for n in
                ("Rib 02", "Rib 03", "Rib 04", "Rib 05", "Costal arch 06-10")]
        outside = {}
        for obj, top in ((lat, 1.330), (trap, 1.390)):
            x, y, z = _array(obj.data.polygons, "center", 3, np.float32).T
            normal = _array(obj.data.polygons, "normal", 3, np.float32)
            dot = (.53 * x * normal[:, 0] + y * normal[:, 1]) / np.hypot(.53 * x, y)
            outside[obj] = (dot > .21) & (z > 1.140) & (z < top)
            assert outside[obj].sum() > 100, obj.name
        for tilt, turn, reach, targets, sheets in (
                (0, 24, 0, ribs, (lat, trap)), (0, 0, -30, ribs, (lat,)),
                (0, -24, 0, [blade], (lat, trap)), (-45, 0, 0, [blade], (lat,)),
                (15, 0, 8, [blade], (trap,))):
            rig.pose.bones["Scapula." + side.lower()].rotation_euler = np.deg2rad((tilt, 0, sign * turn))
            rig.pose.bones[prefix + "Shoulder"].rotation_euler.z = radians(sign * reach)
            _update()
            support = [BVHTree.FromObject(surface, graph) for surface in targets]
            for obj in sheets:
                check_self_intersection(obj.evaluated_get(graph).data)
                tree = BVHTree.FromObject(obj, graph)
                hits = {i for bed in support for i, _ in tree.overlap(bed) if outside[obj][i]}
                assert len(hits) <= 4, (obj.name, tilt, turn, reach, len(hits))
        _clear()
    print("Back: superficial faces over the rib cage and scapula")


def check_abdomen(rig, parts):
    """Follow the same material points from the pubis to the costal arch."""
    _clear()
    graph = bpy.context.evaluated_depsgraph_get()
    muscles = {(o["anatomy"], o["side"]): o for o in parts}
    wall = [muscles[name, side] for side in "LR" for name in ("Rectus abdominis", "External oblique")]
    attached = wall + [muscles["Latissimus dorsi", side] for side in "LR"]
    rest = {obj: _points(obj) for obj in attached}
    volumes = {obj: _volume(obj) for obj in wall}
    joins = []
    anchors = []

    def seam(source, target, limit):
        tree = BVHTree.FromObject(target, graph)
        ids = [i for i, v in enumerate(rest[source]) if tree.find_nearest(v)[3] < .002]
        assert len(ids) > 30, (source.name, target.name)
        joins.append((source, target, ids, limit))

    seam(wall[0], wall[2], .0025)
    for side, sign in (("L", 1), ("R", -1)):
        rectus = muscles["Rectus abdominis", side]
        oblique = muscles["External oblique", side]
        seam(rectus, oblique, .003)
        seam(oblique, muscles["Latissimus dorsi", side], .0045)
        for obj, point, bone, limit in (
                (rectus, (13, -36, 852), "Pelvis", .001),
                (rectus, (16, -112, 1244), "Sternum", .002),
                (oblique, (114, 12, 985), "Pelvis", .010),
                (muscles["Latissimus dorsi", side], (100, 56, 1020), "Pelvis", .0075),
                (oblique, (112, -79, 1233), "Rib5-Start." + side.lower(), .003)):
            offset = rest[obj] * 1000. - np.array(point) * (sign, 1, 1)
            ids = np.argsort(np.linalg.norm(offset, axis=1))[:8]
            anchors.append((obj, ids, rig.pose.bones[bone], limit))

    for pose in ((24, 0, 0), (-22, 0, 0), (0, 0, 23), (0, 0, -23), (0, 30, 0),
                 (0, -30, 0), (12, 15, 15), (-14, -10, -17)):
        for name, scale in (("LowerBack", 1.), ("Spine", .55), ("Spine1", .35)):
            rig.pose.bones[name].rotation_euler = np.deg2rad(pose) * scale
        _update()
        current = {}
        for obj in attached:
            ev = obj.evaluated_get(graph)
            current[obj] = _points(ev)
            check_self_intersection(ev.data)
            if obj not in volumes:
                continue
            ratio = _volume(ev) / volumes[obj]
            low, high = (.83, 1.17) if obj["anatomy"] == "Rectus abdominis" else (.72, 1.35)
            assert low < ratio < high, (obj.name, pose, ratio)
        for obj, ids, bone, limit in anchors:
            frame = np.array(bone.matrix @ bone.bone.matrix_local.inverted())
            expected = rest[obj][ids] @ frame[:3, :3].T + frame[:3, 3]
            error = np.linalg.norm((current[obj][ids] - expected).mean(axis=0))
            assert error < limit, (obj.name, bone.name, pose, error)
        for source, target, ids, limit in joins:
            tree = BVHTree.FromObject(target, graph)
            gap = np.percentile([tree.find_nearest(v)[3] for v in current[source][ids]], 90)
            assert gap < limit, (source.name, target.name, pose, gap)
    _clear()
    print("Abdominal wall: attachments, volume, surface continuity and self-intersection")


def check_hips(rig, parts):
    """Track the gluteal fan, iliac origins and the lateral band through a squat."""
    _clear()
    graph = bpy.context.evaluated_depsgraph_get()
    assert len(parts) == 10
    for side, sign in (("l", 1), ("r", -1)):
        hip = {o["anatomy"]: o for o in parts if o["side"] == side.upper()}
        rest = {name: _points(o) for name, o in hip.items()}
        volume = {name: _volume(o) for name, o in hip.items()}
        joins = []
        for a, b, limit in (("Gluteus maximus", "Gluteus medius", .005),
                            ("Gluteus medius", "Tensor fasciae latae", .010),
                            ("Gluteus maximus", "Iliotibial tract", .006),
                            ("Tensor fasciae latae", "Iliotibial tract", .012)):
            tree = BVHTree.FromObject(hip[b], graph)
            ids = [i for i, v in enumerate(rest[a]) if tree.find_nearest(v)[3] < .003]
            assert len(ids) > 50, (a, b)
            joins.append((a, b, ids, limit))
        for x, y, z, knee in ((-30, 0, 0, 0), (45, 0, 0, -45), (90, 0, 0, -90),
                              (90, 0, 0, -170), (125, 0, 0, -140), (150, 0, 0, -160),
                              (0, 0, 45, 0), (90, -20, 25, -110), (125, 20, 22, -125)):
            rig.pose.bones["ThighControl." + side].rotation_euler = np.deg2rad((x, sign * y, sign * z))
            rig.pose.bones["ShinControl." + side].rotation_euler.x = radians(knee)
            _update()
            current = {}
            for name, obj in hip.items():
                ev = obj.evaluated_get(graph)
                current[name] = _points(ev)
                check_self_intersection(ev.data)
                ratio = _volume(ev) / volume[name]
                assert .59 < ratio < 1.36, (obj.name, x, y, z, knee, ratio)
            if x == 90 and y == z == 0:
                # Sag of the lower outline against a chord in the side view.
                _, back, height = current["Gluteus maximus"].T
                front, mid, rear = [height[abs(back - s) < .008].min()
                                    for s in (-.075, 0., .075)]
                sag = .5 * (front + rear) - mid
                assert 0. < sag < .015, (side, "gluteal fold", sag)
            # Check resting origins on the sacrum and upper iliac crest.
            for name, point, limit in (("Gluteus maximus", (17, 101, 928), .003),
                                       ("Gluteus medius", (112, 35, 1002), .004),
                                       ("Tensor fasciae latae", (127, -34, 962), .006)):
                ids = np.argsort(np.linalg.norm(1000. * rest[name] - np.array(point) * (sign, 1, 1), axis=1))[:8]
                drift = np.linalg.norm((current[name][ids] - rest[name][ids]).mean(axis=0))
                assert drift < limit, (name, side, x, y, z, drift)
            tract = "Iliotibial tract"
            end = rest[tract][:, 2] < .416
            tibia = rig.pose.bones["Tibia." + side]
            frame = np.array(tibia.matrix @ tibia.bone.matrix_local.inverted())
            # The footprint stays centered on the tubercle while the broad
            # edge rotates independently to glide over the lateral condyle.
            insertion = rig.pose.bones["Tract insertion." + side]
            center = np.array(insertion.bone.head_local)
            target = frame[:3, :3] @ center + frame[:3, 3]
            assert np.linalg.norm(np.array(insertion.head) - target) < 1.e-5
            gap = np.linalg.norm(current[tract][end].mean(axis=0) - target)
            assert gap < .005, (side, knee, gap)
            if knee < -120:
                strip = (rest[tract][:, 2] > .460) & (rest[tract][:, 2] < .475)
                # This band must slide toward the back of the condyle.
                femur = rig.pose.bones["Femur." + side]
                center = current[tract][strip].mean(axis=0)
                posterior = -np.dot(center - np.array(femur.tail), np.array(femur.matrix.col[2].xyz))
                assert posterior > -.015, (side, knee, posterior)
            if y == 0:
                for a, b, ids, limit in joins:
                    tree = BVHTree.FromObject(hip[b], graph)
                    gap = np.percentile([tree.find_nearest(v)[3] for v in current[a][ids]], 90)
                    assert gap < limit, (a, b, side, x, gap)
        _clear()
    print("Both hips: sacral and iliac attachments, trochanter, fascia and tibial insertion")


def _check_thigh_margins(graph, side, knee, leg, rest):
    """Track the free margins separately from the patellar attachments."""
    femur = BVHTree.FromObject(bpy.data.objects["Femur" + side.upper()], graph)
    mirror = (1. if side == ".l" else -1., 1., 1.)
    for name, center, radius, neighbour in (
            ("Vastus medialis", (.048, .017, .547), .016, "Sartorius"),
            ("Vastus intermedius", (.140, .019, .544), .017, "Iliotibial tract"),
            ("Iliotibial tract", (.141, .052, .522), .018, "Biceps femoris")):
        patch = np.linalg.norm(rest[name] * mirror - center, axis=1) < radius
        posed = _points(leg[name].evaluated_get(graph))[patch]
        other = BVHTree.FromObject(leg[neighbour], graph)
        gap = np.median([min(femur.find_nearest(v)[3], other.find_nearest(v)[3]) for v in posed])
        assert gap < .008, (side, knee, name, "thigh margin", gap)


def _check_knee_contact(graph, side, knee, leg, rest):
    """Detect whole sections lifting away even when their ends stay attached."""
    femur, tibia, fibula = [BVHTree.FromObject(bpy.data.objects[n + side.upper()], graph)
                             for n in ("Femur", "Tibia", "Fibula")]
    medial = [femur, tibia] + [BVHTree.FromObject(leg[n], graph) for n in ("Adductor magnus", "Vastus medialis")]
    lateral = [femur, tibia, fibula, BVHTree.FromObject(leg["Vastus lateralis"], graph)]

    def check_strip(name, lo, hi, surfaces, limit, percentile=50):
        z = rest[name][:, 2]
        strip = _points(leg[name].evaluated_get(graph))[(z > lo) & (z < hi)]
        distances = [min(tree.find_nearest(v)[3] for tree in surfaces) for v in strip]
        distance = np.percentile(distances, percentile)
        assert distance < limit, (side, knee, name, "knee support", lo, hi, distance)

    for name, limit in (("Sartorius", .014), ("Gracilis", .017),
                        ("Semitendinosus", .026), ("Semimembranosus", .021)):
        check_strip(name, .431, .505, medial, limit)
    check_strip("Biceps femoris", .433, .515, lateral, .012 if knee == -170 else .026)
    for name in ("Rectus femoris", "Vastus intermedius", "Vastus medialis", "Vastus lateralis"):
        check_strip(name, .484, .525, [femur], .016)

    # Sample the deep face at both poles and across the ligament. The
    # tuberosity itself can stay attached even when the midspan lifts off.
    patella = BVHTree.FromObject(bpy.data.objects["Patella" + side.upper()], graph)
    check_strip("Rectus femoris", .405, .414, [tibia], .003, 5)
    check_strip("Rectus femoris", .436, .452, [patella], .003, 5)
    for h in (.420, .425, .430, .490):
        check_strip("Rectus femoris", h - .0038, h + .0038, [patella, tibia, femur], .005, 5)

    # Contact on the deep face alone does not catch a bulging tendon.
    _, y, z = rest["Rectus femoris"].T
    apron = (z > .435) & (z < .450) & (y < -.005)
    front = _points(leg["Rectus femoris"].evaluated_get(graph))[apron]
    thickness = np.median([patella.find_nearest(v)[3] for v in front])
    assert .002 < thickness < .0065, (side, knee, "patellar cover", thickness)

    # At the medial crossing, the outer face of the sartorius must
    # remain anterior to the long adductor as the knee bends.
    ribbon, deep = [_points(leg[name].evaluated_get(graph)) for name in ("Sartorius", "Adductor longus")]
    for h in (.700, .725, .750, .775):
        a, b = [np.percentile(p[abs(p[:, 2] - h) < .009, 1], 10) for p in (ribbon, deep)]
        assert b - a > .008, (side, knee, h, "sartorius cover", b - a)

    # Check the shared edges at multiple heights. A single point of contact
    # at the tibial insertion can otherwise mask a gap along the whole band.
    for a, b in (("Sartorius", "Gracilis"), ("Gracilis", "Semimembranosus"),
                 ("Semitendinosus", "Semimembranosus"), ("Biceps femoris", "Iliotibial tract")):
        tree = BVHTree.FromObject(leg[b], graph)
        points = _points(leg[a].evaluated_get(graph))
        for h in range(440, 641, 15):
            strip = points[abs(rest[a][:, 2] - .001 * h) < .008]
            gap = np.percentile([tree.find_nearest(v)[3] for v in strip], 5)
            assert gap < .005, (side, knee, a, b, h, gap)


def check_thighs(rig, parts):
    """Follow the pelvic origins, patellar slide and the five knee tendons."""
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    origins = {
        "Rectus femoris": (123, -36, 956), "Sartorius": (124, -40, 953),
        "Biceps femoris": (80, 77, 852), "Semimembranosus": (55, 47, 816),
        "Semitendinosus": (62, 71, 819), "Gracilis": (16, -5, 834),
        "Pectineus": (28, -38, 860), "Adductor longus": (22, -38, 857),
        "Adductor magnus": (12, -23, 850),
    }
    for side, sign in ((".l", 1), (".r", -1)):
        _clear()
        leg = {o["anatomy"]: o for o in parts if o["side"] == side[-1].upper()}
        assert len(leg) == 13
        rest = {k: _points(o) for k, o in leg.items()}
        volumes = {k: _volume(o) for k, o in leg.items()}
        anchors = {}
        for name, point in origins.items():
            offset = 1000. * rest[name] - np.array(point) * (sign, 1, 1)
            anchors[name] = np.argsort(np.linalg.norm(offset, axis=1))[:6]
        # Compare the actual ends of the sculpt with their moving rest
        # footprints, allowing roll along the sides of the tibial plateau.
        ends = {}
        for name, p in rest.items():
            if name.startswith("Vastus"):
                bone = "Patella"
            elif name == "Biceps femoris":
                bone = "Fibula"
            elif name in {"Gracilis", "Semitendinosus", "Semimembranosus", "Sartorius", "Rectus femoris"}:
                bone = "Tibia"
            else:
                continue
            ends[name] = poses[bone + side], p[:, 2] < p[:, 2].min() + .007
        for x, y, z, knee in ((-30, 0, 0, 0), (0, 0, 45, 0), (0, 0, 0, -45),
                              (0, 0, 0, -90), (0, 0, 0, -115), (0, 0, 0, -135),
                              (0, 0, 0, -155), (0, 0, 0, -170), (45, 0, 0, -65),
                              (90, 0, 0, 0), (90, 0, 0, -90), (90, 0, 0, -170),
                              (125, 0, 0, -140), (150, 0, 0, -170),
                              (90, -20, 25, -110), (125, 20, 22, -125)):
            poses["ThighControl" + side].rotation_euler = np.deg2rad((x, sign * y, sign * z))
            poses["ShinControl" + side].rotation_euler.x = radians(knee)
            _update()
            for name, obj in leg.items():
                ev = obj.evaluated_get(graph)
                points = _points(ev)
                check_self_intersection(ev.data)
                ratio = _volume(ev) / volumes[name]
                tag = (obj.name, x, y, z, knee)
                assert .55 < ratio < 1.45, (tag, "volume", ratio)
                if name in anchors:
                    drift = np.linalg.norm((points - rest[name])[anchors[name]].mean(0))
                    assert drift < .010, (tag, "pelvic origin", drift)
                if name == "Adductor magnus":
                    # The pubic tip can stay attached while the posterior
                    # corner peels away from the ischial tuberosity.
                    origin = np.array([sign * .046, .034, .814])
                    rim = np.linalg.norm(rest[name] - origin, axis=1) < .012
                    slip = np.linalg.norm((points - rest[name])[rim].mean(0))
                    assert slip < .008, (tag, "ischial origin", slip)
                    if x == 90 and y == z == 0:
                        # In profile the lower outline should rise gradually
                        # along the raised thigh, without the former step.
                        heights = [np.percentile(points[abs(points[:, 1] + h) < .012, 2], 5)
                                   for h in np.arange(.055, .236, .020)]
                        step = abs(np.diff(heights)).max()
                        assert step < .012, (tag, "adductor bend", step)
                if name in ends:
                    bone, ids = ends[name]
                    transform = bone.matrix @ bone.bone.matrix_local.inverted()
                    target = transform @ Vector(rest[name][ids].mean(0))
                    drift = np.linalg.norm(points[ids].mean(0) - np.array(target))
                    assert drift < .004, (tag, bone.name, drift)
                if name == "Sartorius" and x == y == z == 0:
                    # A fixed insertion alone does not prevent the ribbon
                    # just below the iliac spine from bowing forwards.
                    strip = (rest[name][:, 2] > .870) & (rest[name][:, 2] < .920)
                    bulge = (rest[name][strip, 1] - points[strip, 1]).max()
                    assert bulge < .004, (tag, "sartorius origin", bulge)
                if name == "Sartorius" and x in (0, 90) and knee == -170:
                    # Follow the centre of the ribbon in a sagittal view of
                    # the moving thigh, independently of the tibial footprint.
                    femur = poses["Femur" + side]
                    inverse = np.array(femur.bone.matrix_local @ femur.matrix.inverted())
                    local = points @ inverse[:3, :3].T + inverse[:3, 3]
                    levels = np.arange(430, 915, 25) * .001
                    w = np.exp(-.5 * ((rest[name][:, 2:3] - levels) / .011)**2)
                    y0, z0 = (w.T @ local[:, 1:] / w.sum(0)[:, None]).T
                    rise = z0[:3].min() - femur.bone.tail_local.z
                    assert 0. < rise < .043, (tag, "medial turn", rise)
                    line = np.interp(z0[6:], z0[[6, -1]], y0[[6, -1]])
                    bow = abs(y0[6:] - line).max()
                    assert bow < .009, (tag, "sartorius bow", bow)
            if x == y == z == 0:
                _check_thigh_margins(graph, side, knee, leg, rest)
                if knee <= -115:
                    _check_knee_contact(graph, side, knee, leg, rest)
        # The pubic edge previously flipped when flexion and adduction
        # put its long span on the opposite side of the pelvis frame.
        for x, y, z in ((120, -30, 0), (150, -20, -10), (150, -45, -30)):
            poses["ThighControl" + side].rotation_euler = np.deg2rad((x, sign * y, sign * z))
            _update()
            check_self_intersection(leg["Adductor magnus"].evaluated_get(graph).data)
        # Check the thin medial edge where the sartorius crosses the
        # adductors under simultaneous abduction, rotation and knee pull.
        poses["ThighControl" + side].rotation_euler = np.deg2rad((139, sign * 30, sign * 28))
        poses["ShinControl" + side].rotation_euler.x = radians(-115)
        _update()
        check_self_intersection(leg["Sartorius"].evaluated_get(graph).data)
    _clear()
    print("Both thighs: pelvic origins, knee contact, lower leg attachments, volume and self-intersection")


def check_lower_legs(rig, parts):
    """Check the two heads, heel, ankle and independent dorsal slips."""
    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    for side, sign in ((".l", 1), (".r", -1)):
        _clear()
        leg = {o["anatomy"]: o for o in parts if o["side"] == side[1].upper()}
        assert len(leg) == 10
        volume = {name: _volume(o) for name, o in leg.items()}
        anchors = []
        for name, obj in leg.items():
            p = _points(obj)
            x, y, z = p.T
            if name == "Gastrocnemius":
                sites = (("Femur", (abs(x) < .096) & (z > .481)), ("Femur", (abs(x) > .104) & (z > .489)),
                         ("Tarsus", z < .030))
            elif name == "Soleus":
                sites = (("Tibia", z > .403), ("Tarsus", z < .030))
            elif name in ("Tibialis anterior", "Fibularis longus", "Fibularis brevis"):
                sites = (("Tibia", z > z.max() - .012), ("Tarsus", y < y.min() + .008))
            else:
                continue
            for bone, ids in sites:
                assert ids.any()
                anchors.append((name, poses[bone + side], ids, Vector(p[ids].mean(0))))

        def curl(i, angle):
            for level in ("Proximal", "Middle", "Distal"):
                if level == "Middle" and i == 1:
                    continue
                joint = poses[f"{level} foot {i}" + side].parent
                joint.rotation_euler.x = radians(angle if level == "Proximal" else max(-10, angle))

        tips = {}
        for i in range(1, 6):
            obj = leg["Extensor hallucis longus" if i == 1 else "Extensor digitorum longus"]
            g = obj.vertex_groups[f"Distal foot {i}" + side].index
            ids = [v.index for v in obj.data.vertices if any(w.group == g and w.weight > .88 for w in v.groups)]
            assert ids, (side, i)
            tips[i] = obj, ids, _points(obj)[ids]
        for digit in tips:
            curl(digit, 35)
            _update()
            for i, (obj, ids, start) in tips.items():
                delta = _points(obj.evaluated_get(graph))[ids] - start
                shift = np.linalg.norm(delta, axis=1).max()
                assert (shift > .005 if digit == i else shift < 1.e-5), (side, digit, i, shift)
            curl(digit, 0)
        foot = poses["Tarsus" + side].parent
        for hip, knee, ankle, bank, toe in ((0, 0, 0, 0, 35), (0, 0, -25, 10, -45),
                                            (0, 0, 45, 0, 35), (45, -65, 15, -10, 10),
                                            (90, -90, 0, 0, 0), (90, -115, -25, -10, 35), (90, -145, 45, 0, 35),
                                            (125, -170, 45, -10, 35), (150, -170, -25, 10, -45)):
            poses["ThighControl" + side].rotation_euler.x = radians(hip)
            poses["ShinControl" + side].rotation_euler.x = radians(knee)
            foot.rotation_euler = np.deg2rad((ankle, 0, sign * bank))
            for i in tips:
                curl(i, toe)
            _update()
            current = {}
            for name, obj in leg.items():
                ev = obj.evaluated_get(graph)
                check_self_intersection(ev.data)
                current[name] = _points(ev)
                ratio = _volume(ev) / volume[name]
                assert .56 < ratio < 1.4, (obj.name, knee, ankle, toe, ratio)
            if hip == knee == ankle == bank == 0 and toe == 35:
                # With no ankle motion, only the toe drivers can pull the
                # two long extensors down the shin and the short one forward.
                for name, station, axis, lo, hi in (
                    ("Extensor digitorum longus", .200, 2, .004, .011),
                    ("Extensor hallucis longus", .200, 2, .004, .010),
                    ("Extensor digitorum brevis", .030, 1, .001, .004),
                ):
                    p = _points(leg[name])
                    strip = abs(p[:, 1] + p[:, 2] - station) < .010
                    pull = (p - current[name])[strip, axis].mean()
                    assert lo < pull < hi, (side, name, "toe pull", pull)
            for name, bone, ids, start in anchors:
                target = bone.matrix @ bone.bone.matrix_local.inverted() @ start
                drift = np.linalg.norm(current[name][ids].mean(0) - np.array(target))
                assert drift < .004, (side, name, bone.name, knee, ankle, drift)
    _clear()
    print("Both lower legs: gastrocnemius origins, heel, ankle and independent toe tendons")


def check_muscles(rig):
    import verify_abdominal_layers
    import verify_forearm_layers
    from verify_neck_layers import check_neck_layers

    assert "Oral lining" not in bpy.data.objects
    for layer, deform in (("Muscle Deform", True), ("Muscle Helpers", False)):
        bones = rig.data.collections[layer].bones
        assert bones and all(b.use_deform == deform for b in bones)
    assert rig.data.bones.active.name == "ShinControl.l"
    parts = []
    for obj in bpy.data.collections["Sculpt"].all_objects:
        if obj.visible_get():
            assert 1 <= obj["subtool"] <= 15, obj.name
            parts.append(obj)
        elif obj["role"] == "muscle":
            assert obj.hide_render and not obj.modifiers, obj.name
    assert Counter(o["role"] for o in parts) == {"muscle": 176, "detail": 18}
    guides = bpy.data.collections["Muscle Guides"]
    assert guides.hide_viewport and guides.hide_render and len(guides.objects) == 2
    for guide in guides.objects:
        assert len(guide.data.vertices) == 26 and not guide.visible_get()
    for obj in parts:
        if obj.get("anatomy") in ("Pectoralis major", "Deltoid"):
            for fc in obj.animation_data.drivers:
                assert fc.is_valid and fc.driver.is_valid and fc.driver.is_simple_expression, obj.name
    _, check_transform = check_skin(rig, parts + list(guides.objects))
    arms = [o for o in parts if o["subtool"] in (8, 9) or o["anatomy"] == "Wrist retinaculum"]
    check_tendons(rig, arms)
    check_wrist(rig, arms)
    verify_forearm_layers.check(rig, arms)
    check_thenar(rig, arms)
    check_elbows(rig, parts)
    check_deltoids(rig, parts)
    check_shoulder_girdle(rig, parts)
    check_back_layers(rig, parts)
    check_abdomen(rig, parts)
    verify_abdominal_layers.check(rig, parts)
    hips = [o for o in parts if o["subtool"] == 10 or o["anatomy"] in ("Deep gluteal tissue", "Iliotibial tract")]
    check_hips(rig, hips)
    check_thighs(rig, [o for o in parts if o["subtool"] in (11, 12, 13) or o["anatomy"] == "Iliotibial tract"])
    check_lower_legs(rig, [o for o in parts if o["subtool"] in (14, 15)])
    check_transform()
    parts = [o for o in parts if o not in arms and o not in hips
             and (o["subtool"] in (1, 2, 3) or o["anatomy"] == "Trapezius")]
    assert len(parts) == 60
    check_neck_layers(rig, parts)

    graph = bpy.context.evaluated_depsgraph_get()
    poses = rig.pose.bones
    lips = next(o for o in parts if o.get("anatomy") == "Orbicularis oris")
    spans = [p for p in poses if p.name.startswith("Span ")]
    assert len(spans) == 258
    for span in spans:
        assert span.name in rig.data.collections["Muscle Deform"].bones
        assert "Insertion " + span.name[5:] in rig.data.collections["Muscle Helpers"].bones
    for neck, head, jaw in (
            ((-30, 0, 0), (-25, 0, 0), 0),
            ((27, 0, 0), (17, 0, 0), 0),
            ((0, 0, 25), (0, 0, 16), 0),
            ((0, 35, 0), (0, 32, 0), 0),
            ((-23, -22, 0), (-15, -25, -8), 18)):
        poses["Neck1"].rotation_euler = tuple(map(radians, neck))
        poses["Head"].rotation_euler = tuple(map(radians, head))
        poses["Mandible"].rotation_euler.x = radians(jaw)
        _update()
        for span in spans:
            end = poses["Insertion " + span.name[5:]]
            assert (span.tail - end.head).length < 1.e-5, span.name
        for obj in parts:
            assert np.isfinite(_points(obj.evaluated_get(graph))).all(), obj.name
    _clear()
    gaps = []
    for angle in range(0, 25, 4):
        poses["Mandible"].rotation_euler.x = radians(angle)
        _update()
        p = _points(lips.evaluated_get(graph))
        center = np.sort(p[np.abs(p[:, 0]) < .003, 2])
        gaps.append(np.diff(center).max())
    assert min(np.diff(gaps)) > 0 and gaps[-1] > .030, gaps
    _clear()
    print(f"Head and neck: {len(parts)} surfaces, {len(spans)} total spans, jaw opening and reset checked")


def check_proportions(rig):
    """Check the standing study against the scaled reference, in millimetres."""
    bones = rig.data.bones
    for prefix, side in (("Left", "l"), ("Right", "r")):
        thigh = bones["ThighControl." + side]
        shin = bones["ShinControl." + side]
        joints = np.array([thigh.head_local.z, shin.head_local.z, shin.tail_local.z])
        assert np.allclose(1000. * joints, [883., 467., 79.], atol=2.), side
        lengths = np.array([bones[prefix + name].length for name in ("Arm", "ForeArm")])
        assert np.allclose(1000. * lengths, [290., 257.], atol=3.), side
    print("Standing study: bilateral hip, knee and ankle heights and arm lengths")


def main(aligned=False, muscles=False, proportioned=False):
    aligned = aligned or proportioned
    path = TARGET.with_name("ecorche_aligned.blend") if aligned else TARGET
    if proportioned:
        path = TARGET.with_name("ecorche_proportioned.blend")
    if muscles:
        path = TARGET.with_name("ecorche_muscles.blend")
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    rig = bpy.data.objects["Ecorche Rig"]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if not muscles and "--original" not in sys.argv:
        check_topology([o for o in bpy.context.scene.objects if o.type == "MESH"])
    if aligned or muscles:
        check_sculpt()
    if muscles:
        check_proportions(rig)
        check_muscles(rig)
    elif aligned:
        check_rest_fit()
        if proportioned:
            check_proportions(rig)
        bpy.context.view_layer.objects.active = rig
        rig.select_set(True)
        bpy.ops.object.mode_set(mode="POSE")
    check_binding(rig)
    check_drag(rig)
    check_root(rig.pose.bones)
    check_fingers(rig.pose.bones)
    check_trunk(rig.pose.bones)
    for prefix, side, sign in (("Left", "l", 1), ("Right", "r", -1)):
        check_forearm(rig.pose.bones, prefix, side, sign)
        check_knee(rig.pose.bones, side)
    assert all(curve.driver.is_valid for curve in rig.animation_data.drivers)
    print("Bilateral forearm rotation and patellar tracking checked")


if __name__ == "__main__":
    main("--aligned" in sys.argv, "--muscles" in sys.argv, "--proportioned" in sys.argv)
