"""Generate a poseable anatomy model in Blender."""

bl_info = {
    "name": "Anatomy Generator",
    "author": "Anatomy Generator contributors",
    "version": (0, 1, 0),
    "location": "View3D > Sidebar > Anatomy Generator",
    "description": "Generate poseable anatomy models with adjustable body proportions and muscle size",
    "category": "Object",
}

_REGISTERED = False


def register():
    """Register addon classes and scene state."""
    global _REGISTERED
    from .ui import register_ui

    register_ui()
    _REGISTERED = True


def unregister():
    """Unregister addon classes and scene state."""
    global _REGISTERED
    from .ui import unregister_ui

    unregister_ui()
    _REGISTERED = False


def is_registered():
    """Report whether the addon is currently registered."""
    return _REGISTERED
