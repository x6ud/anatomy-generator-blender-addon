"""Fit a generated body in place, preserving the user's object and pose channels."""

import bpy

from . import body, muscles, rest, skeleton, surfaces


# name, label, hard minimum, hard maximum, default, panel
PARAMS = (
    ("height", "Base Height (m)", .25, 5., body.HEIGHT, "Body"),
    ("skull_size", "Head Size", .40, 3., 1., "Head and Neck"),
    ("neck_length", "Neck Length", .30, 3., 1., "Head and Neck"),
    ("neck_girth", "Neck Girth", .40, 2.5, 1., "Head and Neck"),
    ("shoulder_width", "Shoulder Span", .55, 2., 1., "Torso"),
    ("ribcage_width", "Chest Width", .50, 2., 1., "Torso"),
    ("ribcage_depth", "Chest Depth", .50, 2., 1., "Torso"),
    ("ribcage_height", "Chest Height", .50, 2., 1., "Torso"),
    ("waist_width", "Waist Width", .45, 2., 1., "Torso"),
    ("waist_length", "Waist Length", .30, 3., 1., "Torso"),
    ("pelvis_width", "Pelvis Width", .50, 2., 1., "Torso"),
    ("pelvis_depth", "Pelvis Depth", .50, 2., 1., "Torso"),
    ("pelvis_height", "Pelvis Height", .50, 2., 1., "Torso"),
    ("upper_arm_length", "Upper Arm Length", .35, 3., 1., "Arms and Hands"),
    ("upper_arm_girth", "Upper Arm Girth", .40, 2.5, 1., "Arms and Hands"),
    ("forearm_length", "Forearm Length", .35, 3., 1., "Arms and Hands"),
    ("forearm_girth", "Forearm Girth", .40, 2.5, 1., "Arms and Hands"),
    ("hand_size", "Hand Size", .40, 3., 1., "Arms and Hands"),
    ("finger_length", "Finger Length", .40, 2.5, 1., "Arms and Hands"),
    ("thigh_length", "Thigh Length", .35, 3., 1., "Legs and Feet"),
    ("thigh_girth", "Thigh Girth", .40, 2.5, 1., "Legs and Feet"),
    ("shin_length", "Lower Leg Length", .35, 3., 1., "Legs and Feet"),
    ("shin_girth", "Calf Girth", .40, 2.5, 1., "Legs and Feet"),
    ("foot_length", "Foot Length", .40, 2.5, 1., "Legs and Feet"),
    ("foot_width", "Foot Width", .40, 2.5, 1., "Legs and Feet"),
    ("foot_height", "Foot Height", .40, 2.5, 1., "Legs and Feet"),
)

_APPLIED = "_anatomy_proportions"


def defaults():
    return {name: default for name, _, _, _, default, _ in PARAMS}


def read(settings):
    return {name: getattr(settings, name) for name, *_ in PARAMS}


def groups():
    panels = {}
    for entry in PARAMS:
        panels.setdefault(entry[-1], []).append(entry)
    return panels


def _active_rig(settings):
    # Scene settings also serve as the preset for generating from an unrelated
    # selection. Never let a write to an inactive scene edit the visible rig.
    if settings.id_data == bpy.context.scene:
        return skeleton.armature()


def accessors(name, default):
    """Expose the active model's saved dimensions, including older rigs."""
    def get_value(settings):
        rig = _active_rig(settings)
        if rig is None:
            return settings.get(name, default)
        return rig.get(_APPLIED, {}).get(name, default)

    def set_value(settings, value):
        rig = _active_rig(settings)
        if rig is None:
            settings[name] = value
            return
        params = dict(rig.get(_APPLIED, defaults()))
        if params[name] == value:
            return
        params[name] = value
        try:
            apply(params, rig)
        except (RuntimeError, ValueError) as error:
            # Keep the previous value in the panel if the rig is not editable.
            message = str(error)
            if bpy.app.background:
                print(f"[Anatomy Generator] {message}")
            else:
                bpy.context.window_manager.popup_menu(
                    lambda menu, context: menu.layout.label(text=message), title="Anatomy Generator", icon="ERROR")

    return get_value, set_value


def _reshape(root, rig, params):
    """Fit the entire bind skeleton and all surfaces to one body map."""
    meshes = [o for o in root.all_objects if o.parent == rig and o.type == "MESH"
              and o.get(skeleton.ROLE) in {"muscles", "bones", "guides"}]
    if any(not o.data.is_editable or o.data.users != 1 for o in meshes) or rig.data.users != 1:
        raise RuntimeError("Proportion edits need local, single-user meshes and armature")
    reference = rest.bind(rig.data)
    if set(reference.keys()) != set(rig.data.bones.keys()):
        raise ValueError("The rig's bone layout has changed")
    surfaces.prepare(meshes)
    warp = body.Body(params, reference)
    rest.update(rig, warp)
    surfaces.fit(meshes, warp, params == defaults())
    rest.update_seams(rig, meshes)


def apply(params, rig=None):
    """Change rest dimensions together. Never solve stature from a bent pose."""
    rig = rig if rig is not None else skeleton.armature()
    root = skeleton.root_for(rig)
    if not root:
        raise RuntimeError("Generate an Anatomy model first")
    if (bpy.context.mode not in {"OBJECT", "POSE"} or rig.name not in bpy.context.view_layer.objects
            or not rig.visible_get() or not rig.is_editable or not rig.data.is_editable):
        raise RuntimeError("Show the editable rig in Object or Pose mode")
    previous = dict(rig.get(_APPLIED, defaults()))
    if previous == params:
        return
    # Beyond the survey range the same body proportions apply, so a
    # drag there can bypass edit mode and all corrective key updates.
    if body.effective(previous) != body.effective(params):
        _reshape(root, rig, params)
    # The shared object transform also scales the millimetre-based node
    # offsets. Leave user-authored object scale and animation curves intact.
    if "_anatomy_bind_scale" not in rig:
        rig["_anatomy_bind_scale"] = list(rig.delta_scale)
    if previous["height"] != params["height"]:
        rig.delta_scale = [v * params["height"] / body.HEIGHT for v in rig["_anatomy_bind_scale"]]
    rig[_APPLIED] = params
    if bpy.app.background:
        bpy.context.view_layer.update()


def generate(params):
    sizes = muscles.read()
    root = skeleton.import_asset()
    rig = skeleton.armature(root)
    apply(params, rig)
    muscles.apply(rig, sizes)
    skeleton.place(root)
    return root


def reset(settings):
    rig = _active_rig(settings)
    if rig:
        apply(defaults(), rig)
    else:
        for name in defaults():
            if name in settings:
                del settings[name]
