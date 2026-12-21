"""Reveal a generated rig without collapsing unrelated Outliner branches."""

import bpy


def _fold_model(context, root, rig):
    if getattr(context, "id", None) != rig or not bpy.ops.outliner.select_walk.poll():
        return
    layer = context.view_layer
    previous = layer.active_layer_collection
    group = next((child for child in root.children if rig.name in child.objects), None)
    if group is None:
        return

    def walk(direction, recursive=False):
        # Suppress separate undo steps for temporary navigation.
        bpy.ops.outliner.select_walk("INVOKE_REGION_WIN", False, direction=direction, toggle_all=recursive)
        return getattr(context, "id", None)

    try:
        # Left closes an open row or moves to its parent. Walk up at most
        # two rows (rig and rig collection), checking each step.
        for _ in range(4):
            item = walk("LEFT")
            if item == root:
                break
            if item not in (rig, group):
                return
        else:
            return
        walk("LEFT", recursive=True)
        # show_active() would also expand each modifier referring to the rig.
        # Instead open the root, then open just the rig collection.
        walk("RIGHT")
        for _ in root.children:
            item = walk("DOWN")
            if item == group:
                walk("RIGHT")
                break
            if not isinstance(item, bpy.types.Collection) or item.name not in root.children:
                break
    finally:
        layer.active_layer_collection = previous
        rig.select_set(True, view_layer=layer)
        layer.objects.active = rig


def reveal_rig(context, root, rig):
    """After appending and selecting the rig, open only its collection path."""
    if bpy.app.background or context.window is None:
        return
    window, screen, layer = context.window, context.screen, context.view_layer
    areas = [area for area in screen.areas if area.type == "OUTLINER"]
    if not areas:
        return

    def reveal():
        bpy.types.SpaceOutliner.draw_handler_remove(handler, "WINDOW")
        try:
            if window.screen != screen or window.view_layer != layer or layer.objects.active != rig:
                return
            if rig.mode != "OBJECT" or not rig.select_get(view_layer=layer):
                return
            for area in areas:
                if area not in screen.areas[:] or area.type != "OUTLINER":
                    continue
                space = area.spaces.active
                if (space.display_mode != "VIEW_LAYER" or space.filter_text or
                        not space.use_sync_select or not space.use_filter_collection):
                    continue
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                if region is not None:
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        _fold_model(bpy.context, root, rig)
        except ReferenceError:
            # The window or generated model was removed before the redraw.
            return

    # Appending thousands of IDs can defer the Outliner rebuild for several
    # event cycles. Wait for its actual draw and run operators outside it.
    scheduled = False

    def after_redraw():
        nonlocal scheduled
        if not scheduled and bpy.context.area in areas:
            scheduled = True
            bpy.app.timers.register(reveal)

    handler = bpy.types.SpaceOutliner.draw_handler_add(after_redraw, (), "WINDOW", "POST_PIXEL")
    for area in areas:
        area.tag_redraw()
