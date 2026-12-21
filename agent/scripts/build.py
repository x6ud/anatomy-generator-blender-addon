"""Build the isolated control rig and bound skeleton from the Ecorche reference.

blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python agent/scripts/build.py
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rigging import Rig
from surfaces import BUILDER, SKELETON, SOURCE, read_skeleton
import catalog

TARGET = BUILDER / "output" / "ecorche_skeleton.blend"
ALIGNED = BUILDER / "output" / "ecorche_aligned.blend"
PROPORTIONED = BUILDER / "output" / "ecorche_proportioned.blend"


def _check_sources(r):
    # The third toe occurs twice in each foot in the source. Check the
    # correspondence before omitting any parts of a future source revision.
    def ordered(i):
        p = r.points[i]
        return p[np.lexsort(p.T)]
    if set(range(len(r.points))) - r.weights.keys() != catalog.DUPLICATES.keys():
        raise ValueError("Skeleton binding is incomplete")
    for i, original in catalog.DUPLICATES.items():
        if not np.array_equal(ordered(i), ordered(original)):
            raise ValueError(f"Unexpected toe geometry in island {i}")


def _finish_meshes(r, metadata):
    entries = catalog.names()
    folders = {}
    bone = bpy.data.materials.new("Bone")
    bone.diffuse_color = (.83, .765, .645, 1.)
    disc = bpy.data.materials.new("Intervertebral disc")
    disc.diffuse_color = (.41, .55, .59, 1.)
    for (i, _), obj in r.objects.items():
        for key, value in metadata.get(i, {}).items():
            obj[key] = value
        region, name = catalog.label(i, obj.vertex_groups[0].name, entries)
        if region not in folders:
            folders[region] = bpy.data.collections.new(region)
            r.root.children.link(folders[region])
        obj.name = obj.data.name = name
        if obj.name != name:
            raise ValueError(f"Duplicate part {name}")
        folders[region].objects.link(obj)
        r.root.objects.unlink(obj)
        obj.data.materials.append(disc if name.startswith("Disc ") else bone)
        if len(obj.vertex_groups) == 1:
            obj["anatomy_bone"] = obj.vertex_groups[0].name
    print("SKELETON", len(r.objects), "surfaces", len(r.rig.data.bones), "bones")


def _view(r, aligned):
    rig = r.rig
    rig.pose.use_auto_ik = True
    for bone in rig.data.collections["Control"].bones:
        bone.color.palette = "CUSTOM"
        if bone.name.startswith("Left") or bone.name.endswith(".l"):
            bone.color.custom.normal = (.19, .62, 1.)
        elif bone.name.startswith("Right") or bone.name.endswith(".r"):
            bone.color.custom.normal = (1., .37, .19)
        else:
            bone.color.custom.normal = (.85, .65, .13)
        bone.color.custom.select = (.36, 1., .72)
        bone.color.custom.active = (1., .99, .32)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_relationship_lines = False
            space.overlay.show_cursor = False
            space.overlay.show_floor = False
            space.overlay.show_axis_x = False
            space.overlay.show_axis_y = False
            space.shading.color_type = "TEXTURE" if aligned else "MATERIAL"
            space.shading.show_cavity = True
            space.shading.cavity_type = "BOTH"
            space.shading.curvature_ridge_factor = .55
            space.shading.curvature_valley_factor = 1.2
            view = space.region_3d
            view.view_rotation = Euler((1.57079633, 0., .16)).to_quaternion()
            view.view_distance = 2.36
            view.view_perspective = "ORTHO"
            view.view_location = Vector((0, 0, .875))
    if aligned:
        # The separated muscle shells are still static. Open this study in
        # Object Mode for inspecting the rest fit and selecting individual parts.
        rig.show_in_front = False
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = None
        return
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="DESELECT")
    rig.data.bones.active = rig.data.bones["Hips"]
    rig.pose.bones["Hips"].select = True


def main(aligned=False, cached_only=False, original=False, proportioned=False):
    import torso
    import arms
    import legs
    import extremities
    import retopo

    aligned = aligned or proportioned
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if aligned:
        import alignment
        import attachments
        import index_fit
        import sacrum_fit
        import sculpt
        import spine_fit
        import thorax_fit

        parts = sculpt.extract()
        guides = bpy.data.collections["Sculpt Support"]
        guides.hide_viewport = guides.hide_render = True
    r = Rig(read_skeleton())
    for region in (torso, arms, legs, extremities):
        region.build(r)
    _check_sources(r)
    if aligned:
        maps = alignment.prepare(r, parts)
        spine_fit.prepare(r)
        thorax_fit.guides(r)
        if proportioned:
            import proportions

            chain = proportions.prepare(r)
    metadata = {}
    if not original:
        r.after(lambda rig: metadata.update(retopo.skeleton(r, cached_only)))
    r.after(lambda rig: torso.blend_arch_weights(r))
    r.finish()
    _finish_meshes(r, metadata)
    if aligned:
        if not original:
            retopo.apply(parts, "muscle", cached_only)
        alignment.surfaces(r, maps)
        sacrum_fit.apply(r)
        attachments.apply(parts, r.objects.values())
        alignment.clavicle_attachments(parts)
        spine_fit.apply(r, parts)
        thorax_fit.apply(r, parts)
        index_fit.apply(r, parts)
        if proportioned:
            proportions.surfaces([*r.objects.values(), *parts], chain)
            r.root["proportion_reference"] = "Z-Anatomy / 1.75 m"
        bpy.data.collections["Sculpt"]["source"] = "Male Full Body Ecorche by Diego Luján García"
        bpy.data.collections["Sculpt"]["reference_url"] = (
            "https://sketchfab.com/3d-models/male-full-body-ecorche-ab11ebff89224f03bd75efede1164cf6")
    if not original:
        retopo.relax_folds(r.objects.values())
        if aligned:
            retopo.relax_folds(parts)
    legs.install_tracks(r)
    r.root["source"] = f"{SOURCE.name} / Skeleton / {SKELETON}"
    r.root["credit"] = "Skeleton by Diego Luján García, CC Attribution (exact version unverified)"
    r.root["reference_url"] = "https://sketchfab.com/3d-models/skeleton-4de7b96a351a4a35b1b6e5415277ff07"
    bpy.data.orphans_purge(do_recursive=True)
    _view(r, aligned)
    bpy.context.view_layer.update()
    output = ALIGNED if aligned else TARGET
    if proportioned:
        output = PROPORTIONED
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True)


if __name__ == "__main__":
    main("--aligned" in sys.argv, "--cached-only" in sys.argv,
         "--original" in sys.argv, "--proportioned" in sys.argv)
