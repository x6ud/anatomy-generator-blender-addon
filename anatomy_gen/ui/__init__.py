"""User interface registration."""

import bpy

from . import panel
from ..base import surfaces

_CLASSES = (
    panel.AnatomyProportionSettings,
    panel.AnatomyMuscleSettings,
    panel.ANATOMY_OT_generate,
    panel.ANATOMY_OT_reset_proportions,
    panel.ANATOMY_OT_reset_muscles,
    panel.ANATOMY_OT_toggle_limits,
    panel.ANATOMY_OT_toggle_limit_indicators,
    panel.ANATOMY_OT_toggle_selectable,
    panel.ANATOMY_PT_main,
    panel.ANATOMY_PT_proportions,
    panel.ANATOMY_PT_muscles,
)


def register_ui():
    """Register the sidebar and its proportion and muscle controls."""
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.anatomy_proportions = bpy.props.PointerProperty(type=panel.AnatomyProportionSettings)
    bpy.types.Scene.anatomy_muscles = bpy.props.PointerProperty(type=panel.AnatomyMuscleSettings)
    bpy.app.handlers.load_pre.append(bpy.app.handlers.persistent(surfaces.clear))


def unregister_ui():
    """Unregister the sidebar and its proportion and muscle controls."""
    if surfaces.clear in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(surfaces.clear)
    surfaces.clear()
    if hasattr(bpy.types.Scene, "anatomy_muscles"):
        del bpy.types.Scene.anatomy_muscles
    if hasattr(bpy.types.Scene, "anatomy_proportions"):
        del bpy.types.Scene.anatomy_proportions
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
