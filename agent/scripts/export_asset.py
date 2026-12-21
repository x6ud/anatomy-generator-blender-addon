"""Package output/ecorche_muscles.blend for the add-on in background Blender."""

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bind
from surfaces import BUILDER
sys.path.insert(0, str(BUILDER.parent))
from anatomy_gen.base import muscle_form, muscles, skeleton


TARGET = BUILDER / "output" / "anatomy.blend"
CREDITS = BUILDER.parent / "anatomy_gen" / "assets" / "CREDITS.md"


def child(root, name, role, objects):
    collection = bpy.data.collections.new(name)
    collection["anatomy_role"] = role
    collection.hide_select = role != "rig"
    # Keep the seam guides in the dependency graph for the shoulder modifiers.
    collection.hide_viewport = collection.hide_render = role == "guides"
    root.children.link(collection)
    for obj in objects:
        obj["anatomy_role"] = role
        obj.hide_select = False
        collection.objects.link(obj)


def package(rig):
    data = bpy.data
    source = list(data.collections)
    guides = list(data.collections["Muscle Guides"].objects)
    bones = [o for o in data.collections["Ecorche"].all_objects if o != rig and o not in guides]
    muscles = [o for o in data.collections["Sculpt"].all_objects if o.visible_get()]
    if not bones or not muscles or len(guides) != 2:
        raise ValueError("Incomplete ecorche build")
    if any(o.type != "MESH" or o.parent != rig for o in bones + muscles + guides):
        raise ValueError("Unbound geometry in the export")

    root = data.collections.new("Anatomy")
    root["anatomy_model"] = "ecorche_v1"
    root["Model credits"] = CREDITS.read_text(encoding="utf-8")
    bpy.context.scene.collection.children.link(root)
    child(root, "Rig", "rig", [rig])
    child(root, "Skeleton", "bones", bones)
    child(root, "Muscles", "muscles", muscles)
    child(root, "Guides", "guides", guides)
    data.batch_remove(ids=source)
    data.orphans_purge(do_recursive=True)
    return root


def detach_sources():
    """Remove append provenance without unpacking the embedded textures."""
    data = bpy.data
    for ids in (data.materials, data.images):
        for block in list(ids):
            if block.library_weak_reference:
                name = block.name
                local = block.copy()
                block.user_remap(local)
                ids.remove(block)
                local.name = name
    if data.libraries or any(bpy.utils.blend_paths(packed=False)):
        raise ValueError("External file dependency in Anatomy")
    if any(not image.packed_file for image in data.images):
        raise ValueError("Unpacked texture in Anatomy")


def clear_local_paths():
    """Overwrite the tails of Blender's fixed-length path buffers before saving."""
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER" and space.params:
                    space.params.directory = b"//".ljust(1023)
                    space.params.directory = b"//"
    for image in bpy.data.images:
        path = "//textures/" + image.name
        image.filepath_raw = path.ljust(1023)
        image.filepath_raw = path
        for packed in image.packed_files:
            packed.filepath = path.ljust(1023)
            packed.filepath = path


def main():
    rig = bind.open_rig(bind.TARGET)
    root = package(rig)
    targets = [(obj, key) for obj in skeleton.branch("muscles", root).objects if (key := muscles.key_for(obj))]
    if set(muscles.REGION_FOR) != {key for _, key in targets}:
        raise ValueError("Missing muscle surfaces for one or more sliders")
    muscle_form.install(rig, targets)
    print(f"Baked muscle shapes on {len(targets)} meshes", flush=True)
    detach_sources()
    layer = bpy.context.view_layer
    layer.update()
    # The shared wrist controller shape is deliberately outside the scene.
    shapes = {bone.custom_shape for bone in rig.pose.bones if bone.custom_shape}
    if set(root.all_objects) | shapes != set(bpy.data.objects):
        raise ValueError("Unexpected objects outside Anatomy")
    for shape in shapes:
        shape["anatomy_role"] = "shape"
    if any(not obj.matrix_local.is_identity for obj in root.all_objects):
        raise ValueError("Proportion edits require a shared local coordinate space")
    if any(not rig.pose.bones[b.name].matrix_basis.is_identity for b in rig.data.collections["Control"].bones):
        raise ValueError("The source rig must be in its neutral pose")
    layer.objects.active = rig
    for obj in layer.objects:
        obj.select_set(obj == rig)
    print("Anatomy", {c.name: len(c.objects) for c in root.children}, flush=True)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    clear_local_paths()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(TARGET), compress=True, relative_remap=False)


if __name__ == "__main__":
    main()
