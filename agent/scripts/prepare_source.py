"""Assemble Blender input from the artist's two original OBJ downloads.

https://sketchfab.com/3d-models/male-full-body-ecorche-ab11ebff89224f03bd75efede1164cf6
https://sketchfab.com/3d-models/skeleton-4de7b96a351a4a35b1b6e5415277ff07
"""

from pathlib import Path
import sys

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surfaces import DATA, SKELETON, SOURCE


def sources():
    """Require the original subtools. A merged or reindexed export is incompatible."""
    folder = DATA / "ecorche"
    tools = []
    for index in range(16):
        paths = [p for p in folder.glob(f"SubTool-{index}-*") if p.suffix.lower() == ".obj"]
        if len(paths) != 1:
            raise FileNotFoundError(f"Expected one SubTool-{index}-*.OBJ in {folder}. See agent/README.md")
        obj = paths[0]
        if index >= 2:
            for suffix in (".mtl", ".jpg", "-NMap.jpg"):
                path = obj.with_name(obj.stem + suffix)
                if not path.is_file():
                    raise FileNotFoundError(path)
        tools.append(obj)
    bones = [p for p in (DATA / "skeleton").glob(SKELETON + ".*") if p.suffix.lower() == ".obj"]
    if len(bones) != 1:
        raise FileNotFoundError(f"Expected {SKELETON}.OBJ in {DATA / 'skeleton'}. See agent/README.md")
    return tools, bones[0]


def main():
    tools, bones = sources()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for path in [*tools, bones]:
        # Preserve vertex order. In particular, the skeleton has several OBJ groups.
        bpy.ops.wm.obj_import(filepath=str(path), forward_axis="NEGATIVE_Z", up_axis="Y",
                              use_split_objects=False, use_split_groups=False, validate_meshes=True)
        obj = bpy.context.active_object
        if not obj or obj.type != "MESH" or obj.name != path.stem:
            raise ValueError(f"Unexpected OBJ layout in {path.name}")
        if path in tools[2:]:
            mat = obj.active_material
            shader = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mat else None
            links = shader.inputs["Base Color"].links if shader else []
            image = getattr(links[0].from_node, "image", None) if links else None
            if not obj.data.uv_layers or not image or Path(image.filepath).stem != path.stem:
                raise ValueError(f"Check the UVs, MTL and base color for {path.name}")
    if len(bpy.data.objects) != 17:
        raise ValueError("Expected 16 sculpt objects and one complete skeleton")
    SOURCE.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    # The normal maps are connected by sculpt.py after separating the shells.
    bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE), compress=True, relative_remap=True)


if __name__ == "__main__":
    main()
