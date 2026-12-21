"""Sidebar panels and operators."""

import bpy

from .. import bl_info
from ..base import muscles, proportion, skeleton
from .outliner import reveal_rig


_MESH_GROUPS = (
    ("bones", "Skeleton", "Allow selection of skeleton meshes in the viewport"),
    ("muscles", "Muscles", "Allow selection of muscle meshes in the viewport"),
)


def _editable_model(context):
    """Require a selected model and an editable rest rig in this view layer."""
    if context.mode not in {"OBJECT", "POSE"}:
        return False
    active = context.active_object
    if active and active.type == "MESH" and (not active.data.is_editable or active.data.users != 1):
        return False
    rig = skeleton.armature()
    layer = context.view_layer
    return bool(
        rig and rig.name in layer.objects and rig.visible_get(view_layer=layer)
        and rig.is_editable and rig.data.is_editable and rig.data.users == 1
    )


def _slider(name, label, low, high, default):
    get_value, set_value = proportion.accessors(name, default)
    description = (f"{label} relative to the base body at the chosen height"
                   if name != "height" else
                   "Standing height with all proportions set to 1.0. Individual proportions can change the final height")
    return bpy.props.FloatProperty(
        name=label, description=description, min=low, max=high, default=default,
        precision=3, step=.5 if name == "height" else 1., options=set(),
        get=get_value, set=set_value,
    )


class AnatomyProportionSettings(bpy.types.PropertyGroup):
    """Edit the active model directly or set proportions for the next generation."""

    __annotations__ = {
        name: _slider(name, label, low, high, default)
        for name, label, low, high, default, _ in proportion.PARAMS
    }


def _muscle_slider(name, label, description):
    get_value, set_value = muscles.accessors(name)
    return bpy.props.FloatProperty(
        name=label, description=description, min=.4, max=1.8, default=1.,
        precision=3, step=1., options=set(), get=get_value, set=set_value,
    )


def _muscle_sliders():
    descriptions = {
        "thickness": "Adjust muscle thickness across the body while keeping the skeleton fixed",
        "fullness": "Adjust the bulge at the center of each muscle belly",
    }
    properties = {
        name: _muscle_slider(name, label, descriptions[name])
        for name, label in muscles.GLOBAL
    }
    for region, (label, parts) in muscles.REGIONS.items():
        properties[region] = _muscle_slider(region, label, f"Resize the {label.lower()} muscles together")
        for name, muscle in parts:
            properties[name] = _muscle_slider(name, muscle, f"Adjust {muscle} relative to the {label.lower()} group")
    return properties


class AnatomyMuscleSettings(bpy.types.PropertyGroup):
    """Live global, regional and individual muscle controls for the selected model."""

    __annotations__ = _muscle_sliders()


class ANATOMY_OT_generate(bpy.types.Operator):
    """Add a new model near the 3D cursor, copying proportions and muscle settings from the selected model"""

    bl_idname = "anatomy.generate"
    bl_label = "Generate"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"}

    def execute(self, context):
        if context.mode == "POSE":
            bpy.ops.object.mode_set(mode="OBJECT")
        window = context.window if not bpy.app.background else None
        if window:
            window.cursor_modal_set("WAIT")
        try:
            first_model = not skeleton.models()
            params = proportion.read(context.scene.anatomy_proportions)
            root = proportion.generate(params)
        except (OSError, RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        finally:
            if window:
                window.cursor_modal_restore()
        # Appending a collection does not transfer the source viewport settings.
        # Keep the user's choice when adding more models to this scene.
        if first_model and isinstance(context.space_data, bpy.types.SpaceView3D):
            context.space_data.overlay.show_relationship_lines = False
        reveal_rig(context, root, skeleton.armature(root))
        bone_count = len(skeleton.branch("bones", root).all_objects)
        muscle_count = len(skeleton.branch("muscles", root).all_objects)
        self.report({"INFO"}, f"Generated {bone_count} bone meshes and {muscle_count} muscle meshes "
                    f"(base {params['height']:.2f} m)")
        return {"FINISHED"}


class ANATOMY_OT_reset_proportions(bpy.types.Operator):
    """Immediately restore the default height and proportions while keeping the current pose"""

    bl_idname = "anatomy.reset_proportions"
    bl_label = "Reset Proportions"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode in {"OBJECT", "POSE"} and (skeleton.model() is None or _editable_model(context))

    def execute(self, context):
        try:
            proportion.reset(context.scene.anatomy_proportions)
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class ANATOMY_OT_reset_muscles(bpy.types.Operator):
    """Restore all muscle multipliers to 1.0 without changing body proportions or pose"""

    bl_idname = "anatomy.reset_muscles"
    bl_label = "Reset Muscles"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _editable_model(context)

    def execute(self, context):
        try:
            muscles.reset()
        except (RuntimeError, ValueError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        return {"FINISHED"}


class ANATOMY_OT_toggle_limits(bpy.types.Operator):
    """Enable or disable rotation limits on the control bones"""

    bl_idname = "anatomy.toggle_limits"
    bl_label = "Joint Limits"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        armature = skeleton.armature()
        if armature is None:
            self.report({"WARNING"}, "Generate a model to change joint limits")
            return {"CANCELLED"}
        skeleton.set_limits(armature, not skeleton.limits_enabled(armature))
        return {"FINISHED"}


class ANATOMY_OT_toggle_limit_indicators(bpy.types.Operator):
    """Show joint limit arcs on selected pose bones and relationship lines in this viewport"""

    bl_idname = "anatomy.toggle_limit_indicators"
    bl_label = "Show Joint Limit Indicators"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return isinstance(context.space_data, bpy.types.SpaceView3D) and skeleton.armature() is not None

    def execute(self, context):
        # Blender draws the IK arcs as part of the relationship overlay.
        overlay = context.space_data.overlay
        overlay.show_relationship_lines = not overlay.show_relationship_lines
        return {"FINISHED"}


class ANATOMY_OT_toggle_selectable(bpy.types.Operator):
    """Enable or disable mesh selection without affecting the control rig"""

    bl_idname = "anatomy.toggle_selectable"
    bl_label = "Toggle Mesh Selection"
    bl_options = {"REGISTER", "UNDO"}

    role: bpy.props.EnumProperty(name="Meshes", items=_MESH_GROUPS, options={"SKIP_SAVE"})

    def execute(self, context):
        if skeleton.branch(self.role) is None:
            self.report({"WARNING"}, "Generate a model to change mesh selection")
            return {"CANCELLED"}
        skeleton.set_selectable(self.role, not skeleton.is_selectable(self.role))
        return {"FINISHED"}


class _Sidebar:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = bl_info["name"]


class ANATOMY_PT_main(_Sidebar, bpy.types.Panel):
    """Entry panel of the addon."""

    bl_idname = "ANATOMY_PT_main"
    bl_label = bl_info["name"]

    def draw(self, context):
        layout = self.layout
        generate = layout.row()
        generate.scale_y = 1.3
        generate.operator(ANATOMY_OT_generate.bl_idname, icon="OUTLINER_OB_ARMATURE")

        root = skeleton.model()
        rig = skeleton.armature(root)
        if rig is None and skeleton.models():
            layout.label(text="Select a model to edit", icon="INFO")
        elif rig:
            layout.label(text=rig.name, icon="ARMATURE_DATA")
        limits = rig is not None and skeleton.limits_enabled(rig)
        controls = layout.column()
        controls.enabled = rig is not None
        joints = controls.row(align=True)
        joints.operator(
            ANATOMY_OT_toggle_limits.bl_idname,
            icon="LOCKED" if limits else "UNLOCKED",
            depress=limits,
        )
        indicators = rig is not None and context.space_data.overlay.show_relationship_lines
        joints.operator(
            ANATOMY_OT_toggle_limit_indicators.bl_idname,
            text="",
            icon="HIDE_OFF" if indicators else "HIDE_ON",
            depress=indicators,
        )
        controls.label(text="Selectable Meshes")
        selection = controls.row(align=True)
        for role, label, _ in _MESH_GROUPS:
            button = selection.row(align=True)
            button.enabled = skeleton.branch(role, root) is not None
            enabled = button.enabled and skeleton.is_selectable(role)
            button.operator(
                ANATOMY_OT_toggle_selectable.bl_idname,
                text=label,
                icon="RESTRICT_SELECT_OFF" if enabled else "RESTRICT_SELECT_ON",
                depress=enabled,
            ).role = role


class _ModelPanel(_Sidebar):
    @classmethod
    def poll(cls, context):
        return _editable_model(context)


class ANATOMY_PT_proportions(_ModelPanel, bpy.types.Panel):
    """Proportion parameters of the anatomy model."""

    bl_idname = "ANATOMY_PT_proportions"
    bl_label = "Proportions"
    bl_order = 1

    def draw(self, context):
        layout = self.layout
        settings = context.scene.anatomy_proportions
        layout.prop(settings, "height")
        layout.label(text="1.0 = base proportions", icon="INFO")
        for group, entries in proportion.groups().items():
            names = [name for name, *_ in entries if name != "height"]
            if not names:
                continue
            panel_id = f"anatomy_proportions_{group.lower().replace(' ', '_')}"
            header, body = layout.panel(panel_id, default_closed=True)
            header.label(text=group)
            if body is None:
                continue
            column = body.column(align=True)
            for name in names:
                column.prop(settings, name, slider=True)
        layout.operator(ANATOMY_OT_reset_proportions.bl_idname, icon="LOOP_BACK")


class ANATOMY_PT_muscles(_ModelPanel, bpy.types.Panel):
    """Size muscle groups and tune individual muscles on both sides."""

    bl_idname = "ANATOMY_PT_muscles"
    bl_label = "Muscles"
    bl_order = 2

    def draw(self, context):
        layout = self.layout
        settings = context.scene.anatomy_muscles
        layout.label(text="Left and right linked", icon="MOD_MIRROR")
        global_controls = layout.column(align=True)
        for name, _ in muscles.GLOBAL:
            global_controls.prop(settings, name, slider=True)

        selected = muscles.key_for(context.active_object)
        if selected:
            layout.label(text="Selected muscle", icon="RESTRICT_SELECT_OFF")
            layout.prop(settings, selected, slider=True)

        layout.label(text="Regions")
        for region, (_, parts) in muscles.REGIONS.items():
            header, body = layout.panel(f"anatomy_muscles_{region}", default_closed=True)
            header.prop(settings, region, slider=True)
            if body is not None:
                column = body.column(align=True)
                for name, _ in parts:
                    column.prop(settings, name, slider=True)
        layout.operator(ANATOMY_OT_reset_muscles.bl_idname, icon="LOOP_BACK")
