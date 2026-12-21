"""Bind the fitted rest model without modifying the input file."""

import sys
from collections import Counter
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surfaces import BUILDER, _array


SOURCE = BUILDER / "output" / "ecorche_proportioned.blend"
TARGET = SOURCE.with_name("ecorche_muscles.blend")


def region(obj):
    tool, island = obj["subtool"], obj["island"]
    if tool == 0 or tool == 1 and island in (12, 17, 18):
        return None
    if tool == 3 or obj["anatomy"] in ("Airway", "Hyoid cartilage", "Trapezius"):
        return "neck"
    if tool == 2 or tool == 1 and island < 12:
        return "face"
    if tool == 4:
        return "latissimus" if obj["anatomy"] == "Latissimus dorsi" else "scapula"
    if tool == 5:
        return "deltoid" if obj["anatomy"] == "Deltoid" else "cuff"
    if obj["anatomy"] == "Pectoralis major":
        return "pectoral"
    if tool == 6:
        return "abdomen"
    if tool == 7:
        return "triceps" if obj["anatomy"] == "Triceps brachii" else "flexors"
    if tool in (8, 9) or obj["anatomy"] == "Wrist retinaculum":
        return "forearm"
    if tool == 10 or obj["anatomy"] in ("Deep gluteal tissue", "Iliotibial tract"):
        return "hip"
    if tool == 11 and obj["anatomy"] != "Sartorius":
        return "quads"
    if tool == 12:
        return "hamstrings"
    if tool == 13 or obj["anatomy"] == "Sartorius":
        return "medial"
    if tool == 14:
        return "calf"
    if tool == 15:
        return "shin" if obj["anatomy"] in ("Tibialis anterior", "Fibularis longus", "Fibularis brevis") else "foot"
    return None


def positions(obj):
    return _array(obj.data.vertices, "co", 3, np.float32).astype(float) * 1000.


def skin(obj, rig, weights):
    """Write a sparse, normalized deformation field to ordinary vertex groups."""
    n = len(obj.data.vertices)
    if not weights or obj.vertex_groups or obj.modifiers:
        raise ValueError("Expected an unbound sculpt with assigned weights: " + obj.name)
    matrix = np.column_stack([np.broadcast_to(v, (n,)) for v in weights.values()])
    if not np.isfinite(matrix).all() or matrix.min() < -1.e-6:
        raise ValueError("Invalid weights: " + obj.name)
    matrix[matrix < 1.e-5] = 0
    total = matrix.sum(axis=1)
    if total.min() <= 0:
        raise ValueError("Unweighted vertex on " + obj.name)
    matrix = matrix / total[:, None]
    normalized = {}
    for name, values in zip(weights, matrix.T, strict=True):
        if not values.any():
            continue
        if not rig.data.bones[name].use_deform:
            raise ValueError("Invalid deform bone " + name)
        group = obj.vertex_groups.new(name=name)
        rigid = np.flatnonzero(values == 1.)
        if len(rigid):
            group.add(rigid.tolist(), 1., "REPLACE")
        for i in np.flatnonzero((values > 0) & (values < 1.)):
            group.add([int(i)], float(values[i]), "REPLACE")
        normalized[name] = values
    obj.parent = rig
    mod = obj.modifiers.new("Muscle", "ARMATURE")
    mod.object = rig
    mod.use_deform_preserve_volume = True
    return normalized


def open_rig(path=SOURCE):
    bpy.ops.wm.open_mainfile(filepath=str(path), use_scripts=False)
    rig = bpy.data.objects["Ecorche Rig"]
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    if rig.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    return rig


def bind(rig, modules):
    for module in modules.values():
        if hasattr(module, "helpers"):
            module.helpers(rig)
    bpy.context.view_layer.update()
    parts = []
    for obj in bpy.data.collections["Sculpt"].all_objects:
        area = region(obj)
        if area not in modules:
            continue
        module = modules[area]
        if hasattr(module, "prepare"):
            module.prepare(obj, rig)
        p = positions(obj)
        w = skin(obj, rig, module.weights(obj, p, rig))
        if hasattr(module, "correctives"):
            module.correctives(obj, p, rig, w)
        parts.append(obj)
    bpy.context.view_layer.update()
    print("Bound", dict(Counter(region(o) for o in parts)))
    return parts


def save(rig, path, active="Hips"):
    rig.data.collections.active = rig.data.collections["Control"]
    rig.show_in_front = True
    rig.pose.use_auto_ik = True
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="DESELECT")
    rig.data.bones.active = rig.data.bones[active]
    rig.pose.bones[active].select = True
    bpy.context.view_layer.update()
    prefs = bpy.context.preferences.filepaths
    prefs.save_version = 0
    prefs.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, relative_remap=False)


def main():
    from mathutils import Euler
    import skin_abdomen
    import skin_back
    import skin_calf
    import skin_cuff
    import skin_deltoid
    import skin_face
    import skin_flexors
    import skin_foot
    import skin_forearm
    import skin_hamstrings
    import skin_hip
    import skin_latissimus
    import skin_legs
    import skin_medial
    import skin_neck
    import skin_pectoral
    import skin_quads
    import skin_scapula
    import skin_seam
    import skin_triceps
    import skin_wrist

    rig = open_rig()
    parts = bind(rig, dict(neck=skin_neck, face=skin_face, forearm=skin_forearm,
                           flexors=skin_flexors, triceps=skin_triceps, deltoid=skin_deltoid,
                           pectoral=skin_pectoral, scapula=skin_scapula,
                           cuff=skin_cuff, latissimus=skin_latissimus, abdomen=skin_abdomen,
                           hip=skin_hip, hamstrings=skin_hamstrings, medial=skin_medial,
                           quads=skin_quads, calf=skin_calf, shin=skin_legs, foot=skin_foot))
    if len(parts) != 194:
        raise ValueError("Expected 60 head/neck parts and 67 torso and limb parts per side")
    skin_wrist.fit(rig, parts)
    skin_seam.bind_borders(rig, parts)
    # Layer order matters: evaluate the flank before the moving blade.
    for obj in parts:
        if obj["anatomy"] in ("Rectus abdominis", "External oblique", "Latissimus dorsi"):
            skin_abdomen.drape(obj)
    skin_back.fit(parts)
    # Keep the original support meshes and duplicate guides out of the pose.
    for obj in list(bpy.data.collections["Sculpt"].all_objects):
        if obj not in parts:
            obj.hide_set(True)
            obj.hide_render = True
    bones = rig.data.bones
    center = bones["ShinControl.l"].head_local.lerp(bones["ShinControl.l"].tail_local, .40)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            view = area.spaces.active.region_3d
            view.view_rotation = Euler((1.55, 0., 1.97)).to_quaternion()
            view.view_distance = 2.18
            view.view_location = center
    save(rig, TARGET, "ShinControl.l")


if __name__ == "__main__":
    main()
