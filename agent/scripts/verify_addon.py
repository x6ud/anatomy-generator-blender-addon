"""Exercise the packaged add-on in a fresh background Blender process."""

from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
TEMP = Path(__file__).resolve().parents[1] / "tmp"
TEMP.mkdir(exist_ok=True)
PACKAGE_ROOT = Path(sys.argv[sys.argv.index("--candidate") + 1]) if "--candidate" in sys.argv else PROJECT
sys.path.insert(0, str(PACKAGE_ROOT))

import anatomy_gen
from anatomy_gen.base import muscles, skeleton
from anatomy_gen.ui import panel

MUSCLE_SLIDERS = ("thickness", "fullness", "upper_arm", "biceps_brachii")
ENLARGED = (1.1, 1.13, 1.15, 1.2)
REDUCED = (.92, .87, .84, .8)
DEFAULT = (1.,) * len(MUSCLE_SLIDERS)


def check_panels(visible):
    for cls in (panel.ANATOMY_PT_proportions, panel.ANATOMY_PT_muscles):
        assert cls.poll(bpy.context) == visible, (cls.bl_idname, bpy.context.active_object)


def viewport():
    area = next(a for a in bpy.context.screen.areas if a.type == "VIEW_3D")
    return bpy.context.temp_override(area=area)


def surfaces(names=None):
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    for role in ("bones", "muscles"):
        for obj in skeleton.branch(role).objects:
            if names is not None and obj.name not in names:
                continue
            mesh = obj.evaluated_get(graph).data
            points = np.empty((len(mesh.vertices), 3), np.float32)
            mesh.vertices.foreach_get("co", points.ravel())
            assert np.isfinite(points).all(), obj.name
            yield obj.name, points


def check_height(height):
    points = np.vstack([p for _, p in surfaces()])
    actual = np.ptp(points[:, 2]) * skeleton.armature().matrix_world.to_scale().z
    np.testing.assert_allclose(actual, height, atol=.0002)


def check_switches(rig):
    ops = bpy.ops.anatomy
    for role in ("bones", "muscles"):
        assert not skeleton.is_selectable(role)
        for state in (True, False):
            assert ops.toggle_selectable(role=role) == {"FINISHED"}
            assert skeleton.is_selectable(role) == state
            assert not skeleton.is_selectable("muscles" if role == "bones" else "bones")
            assert not rig.hide_select
            if state and rig.mode == "OBJECT":
                activate(skeleton.branch(role).objects[0])
                check_panels(True)
                activate(rig)
    joints = list(skeleton._joints(rig))
    assert len(joints) == 76
    ik = [(pose, axis) for pose, _ in joints for axis in "xyz" if getattr(pose, "use_ik_limit_" + axis)]
    with viewport():
        overlay = bpy.context.space_data.overlay
        before = overlay.show_relationship_lines
        for visible in (not before, before):
            assert ops.toggle_limit_indicators() == {"FINISHED"}
            assert overlay.show_relationship_lines == visible
            assert all(not limit.mute for _, limit in joints)
            assert all(getattr(pose, "use_ik_limit_" + axis) for pose, axis in ik)
    for state in (False, True):
        assert ops.toggle_limits() == {"FINISHED"}
        assert overlay.show_relationship_lines == before
        assert skeleton.limits_enabled(rig) == state
        assert all(limit.mute != state for _, limit in joints)
        assert ik and all(getattr(pose, "use_ik_limit_" + axis) == state for pose, axis in ik)


def channels(rig):
    return {p.name: np.array(p.matrix_basis) for p in rig.pose.bones if p.name in rig.data.collections["Control"].bones}


def compare(reference, pose):
    rig = skeleton.armature()
    assert rig.mode == "POSE" and bpy.context.active_object == rig
    for name, value in channels(rig).items():
        np.testing.assert_array_equal(value, pose[name], err_msg=name)
    for name, points in surfaces():
        np.testing.assert_allclose(points, reference[name], rtol=0, atol=.00005, err_msg=name)
    for obj in (*skeleton.model().all_objects, *bpy.data.shape_keys):
        if obj.animation_data:
            assert all(c.driver.is_valid for c in obj.animation_data.drivers), obj.name


def activate(obj):
    for current in bpy.context.selected_objects:
        current.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def check_muscle_values(expected):
    sliders = bpy.context.scene.anatomy_muscles
    np.testing.assert_allclose([getattr(sliders, name) for name in MUSCLE_SLIDERS], expected)


def muscle_sample():
    # Use the evaluated surfaces so the check includes skinning and corrective modifiers.
    keys = {obj.name: (obj["anatomy"], obj["side"]) for obj in skeleton.branch("muscles").objects
            if obj.get("anatomy") in {"Biceps brachii", "Triceps brachii", "Rectus femoris"}}
    assert len(keys) == 6
    return {keys[name]: points for name, points in surfaces(keys)}


def check_baked_shapes(obj):
    keys = obj.data.shape_keys.key_blocks
    coords = np.empty((len(obj.data.vertices), 3), np.float32)
    keys[0].points.foreach_get("co", coords.ravel())
    # The long tendons crossing the wrist or ankle should retain their shape.
    end = {"Extensor digitorum": .885, "Extensor digitorum longus": .08, "Gastrocnemius": .08}
    tendon = coords[:, 2] < end.get(obj["anatomy"], -1.)
    for name in muscles.SHAPES:
        assert keys[name].value == 0., obj.name
        points = np.empty_like(coords)
        keys[name].points.foreach_get("co", points.ravel())
        assert np.isfinite(points).all() and np.any(points != coords), obj.name
        if tendon.any():
            np.testing.assert_array_equal(points[tendon], coords[tendon], err_msg=obj.name)


def check_muscle_sliders():
    sliders = bpy.context.scene.anatomy_muscles
    details = {name for _, parts in muscles.REGIONS.values() for name, _ in parts}
    targets = [obj for obj in skeleton.branch("muscles").objects if muscles.key_for(obj)]
    assert details == {muscles.key_for(obj) for obj in targets}
    for obj in targets:
        check_baked_shapes(obj)
    for name in details | set(muscles.REGIONS) | dict(muscles.GLOBAL).keys():
        assert getattr(sliders, name) == 1., name
    before = muscle_sample()
    assert len(before) == 6
    # A region affects both upper arm muscles, an individual edit only the paired biceps.
    all_parts = {part for part, _ in before}
    scope = (all_parts, all_parts, {"Biceps brachii", "Triceps brachii"}, {"Biceps brachii"})
    for name, value, affected in zip(MUSCLE_SLIDERS, ENLARGED, scope, strict=True):
        setattr(sliders, name, value)
        after = muscle_sample()
        for key, points in before.items():
            if key[0] in affected:
                assert np.max(abs(after[key] - points)) > .0001, (name, key)
            else:
                np.testing.assert_allclose(after[key], points, rtol=0, atol=.00001, err_msg=str(key))
        before = after
    return before


def check_instances(settings, unrelated):
    ops = bpy.ops.anatomy
    first = skeleton.model()
    rig = skeleton.armature()
    first.name = "Model in progress"
    rig.name = "First model"
    settings.height = 1.93
    check_height(1.93)
    inherited = check_muscle_sliders()
    ops.toggle_selectable(role="muscles")
    ops.toggle_limits()
    rig.location.x = .12
    rig.pose.bones["LeftArm"].rotation_euler.z = .74
    bpy.ops.object.mode_set(mode="POSE")
    original = dict(surfaces())
    pose = channels(rig)
    with viewport():
        assert ops.toggle_limit_indicators() == {"FINISHED"}
        assert ops.generate() == {"FINISHED"}
        assert bpy.context.space_data.overlay.show_relationship_lines
    second = skeleton.model()
    new_rig = skeleton.armature()
    assert set(skeleton.models()) == {first, second} and first != second
    assert bpy.context.selected_objects == [new_rig]
    assert new_rig.location.x > rig.location.x and np.isclose(rig.location.x, .12)
    assert all(p.matrix_basis.is_identity for p in new_rig.pose.bones if p.name in new_rig.data.collections["Control"].bones)
    assert skeleton.limits_enabled(new_rig) and not skeleton.limits_enabled(rig)
    assert not skeleton.is_selectable("muscles") and skeleton.is_selectable("muscles", first)
    assert not {o.data for o in first.all_objects} & {o.data for o in second.all_objects}
    assert np.isclose(settings.height, 1.93)
    check_muscle_values(ENLARGED)
    for key, points in muscle_sample().items():
        np.testing.assert_allclose(points, inherited[key], rtol=0, atol=.00001, err_msg=str(key))
    assert ops.reset_muscles() == {"FINISHED"}
    check_muscle_values(DEFAULT)
    check_height(1.93)
    settings.height = .8
    check_height(.8)
    settings.height = 1.12
    check_height(1.12)

    activate(unrelated)
    assert not skeleton.model()
    check_panels(False)
    settings.height = 1.25
    assert ops.reset_proportions() == {"FINISHED"} and settings.height == 1.75
    muscle = skeleton.branch("muscles", first).objects[0]
    activate(muscle)
    assert skeleton.model() == first and np.isclose(settings.height, 1.93)
    check_muscle_values(ENLARGED)
    for name, points in surfaces():
        np.testing.assert_array_equal(points, original[name])
    settings.upper_arm_length = 1.2
    assert bpy.context.active_object == muscle and rig.data.bones["LeftArm"].length > .33
    for name, value in channels(rig).items():
        np.testing.assert_array_equal(value, pose[name])
    activate(new_rig)
    assert settings.upper_arm_length == 1. and np.isclose(settings.height, 1.12)
    assert ops.reset_proportions() == {"FINISHED"}
    check_height(1.75)
    assert rig.data.bones["LeftArm"].length > .33


def verify():
    assert Path(anatomy_gen.__file__).resolve().parent == (PACKAGE_ROOT / "anatomy_gen").resolve()
    assert anatomy_gen.bl_info["name"] == panel.ANATOMY_PT_main.bl_label == "Anatomy Generator"
    assert anatomy_gen.bl_info["version"] == (0, 1, 0)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    check_panels(False)
    scene = bpy.context.scene
    other = bpy.data.collections.new("Anatomy")
    scene.collection.children.link(other)
    unrelated = bpy.data.objects.new("Existing object", None)
    scene.collection.objects.link(unrelated)
    ops = bpy.ops.anatomy
    with viewport():
        assert not ops.toggle_limit_indicators.poll()
        overlay = bpy.context.space_data.overlay
        overlay.show_relationship_lines = True
        assert ops.generate() == {"FINISHED"}
        assert not overlay.show_relationship_lines and skeleton.limits_enabled(skeleton.armature())
    assert not bpy.data.libraries
    assert len([i for i in bpy.data.images if i.packed_file]) == 28
    assert skeleton.branch("guides").hide_viewport
    assert len(skeleton.branch("bones").objects) == 200 and len(skeleton.branch("muscles").objects) == 194
    assert bpy.context.selected_objects == [skeleton.armature()]
    check_panels(True)
    selected = skeleton.armature()
    selected.select_set(False)
    assert bpy.context.active_object == selected and not bpy.context.selected_objects
    check_panels(False)
    activate(selected)
    assert not any(o.library for o in skeleton.model().all_objects)
    check_switches(skeleton.armature())
    check_height(1.75)
    settings = scene.anatomy_proportions
    check_instances(settings, unrelated)
    assert scene.collection.children.get("Anatomy") == other
    assert scene.collection.objects.get(unrelated.name) == unrelated
    rig = skeleton.armature()
    rig.location, rig.rotation_euler = (.5, -.1, .2), (.12, .23, .34)
    rig.pose.bones["Hips"].location = (.06, .11, -.05)
    for bone, angles in {"LeftArm": (71, 40, 97), "LeftForeArm": (0, -107, -110),
                         "Spine": (12, 0, -15), "Neck1": (7, 12, 8), "ThighControl.l": (90, 0, 0),
                         "ShinControl.l": (-154, 0, 0)}.items():
        rig.pose.bones[bone].rotation_euler = np.radians(angles)
    bpy.ops.object.mode_set(mode="POSE")
    check_panels(True)
    original, pose = dict(surfaces()), channels(rig)
    transform = np.array([rig.location, rig.rotation_euler])
    for name, value in zip(MUSCLE_SLIDERS, REDUCED):
        setattr(scene.anatomy_muscles, name, value)
    sculpted = dict(surfaces())
    assert max(np.max(abs(sculpted[k] - original[k])) for k in original) > .001
    for obj in skeleton.branch("bones").objects:
        np.testing.assert_array_equal(sculpted[obj.name], original[obj.name])
    settings.height, settings.skull_size, settings.neck_length = 1.3, 1.65, .82
    settings.pelvis_width, settings.thigh_length, settings.shin_length = 1.12, .72, .75
    settings.upper_arm_length, settings.forearm_girth, settings.hand_size = .78, 1.25, 1.42
    np.testing.assert_array_equal(transform, np.array([rig.location, rig.rotation_euler]))
    fitted = dict(surfaces())
    assert max(np.max(abs(fitted[k] - original[k])) for k in original) > .1
    compare(fitted, pose)
    with tempfile.TemporaryDirectory(dir=TEMP) as directory:
        path = str(Path(directory) / "posed.blend")
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True, relative_remap=False)
        bpy.ops.wm.open_mainfile(filepath=path, use_scripts=False)
        settings = bpy.context.scene.anatomy_proportions
        assert len(skeleton.models()) == 2 and not bpy.data.libraries
        assert np.isclose(settings.skull_size, 1.65)
        check_muscle_values(REDUCED)
        compare(fitted, pose)
        assert ops.reset_proportions() == {"FINISHED"}
        compare(sculpted, pose)
        check_muscle_values(REDUCED)
        assert ops.reset_muscles() == {"FINISHED"}
        check_muscle_values(DEFAULT)
        compare(original, pose)
        check_switches(skeleton.armature())
        bpy.ops.object.mode_set(mode="OBJECT")
        second = skeleton.armature()
        arm_length = second.data.bones["LeftArm"].length
        activate(bpy.data.objects["First model"])
        check_muscle_values(ENLARGED)
        assert np.isclose(settings.height, 1.93) and np.isclose(settings.upper_arm_length, 1.2)
        assert not skeleton.limits_enabled(skeleton.armature()) and skeleton.is_selectable("muscles")
        assert np.isclose(skeleton.armature().pose.bones["LeftArm"].rotation_euler.z, .74)
        settings.upper_arm_length = .85
        assert skeleton.armature().data.bones["LeftArm"].length < .29
        activate(second)
        check_muscle_values(DEFAULT)
        assert settings.upper_arm_length == 1. and second.data.bones["LeftArm"].length == arm_length
    print("Verified panels, independent instances, live proportions and muscles, toggles, pose, reload and reset.")


if __name__ == "__main__":
    if not bpy.app.background:
        raise RuntimeError("Run this check with Blender --background --factory-startup")
    anatomy_gen.register()
    try:
        verify()
    finally:
        anatomy_gen.unregister()
