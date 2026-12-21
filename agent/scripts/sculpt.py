"""Extract and organise the sculpted anatomy, keeping original triangle UV corners."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Euler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from surfaces import BUILDER, DATA, HEIGHT, SKELETON, SOURCE, _array, _components


TARGET = BUILDER / "output" / "sculpt_source.blend"
REGIONS = (
    "Bone", "Detail", "Face", "Neck", "Back", "Shoulder", "Trunk", "Arm",
    "Forearm", "Hand", "Hip", "Thigh", "Hamstrings", "Adductors", "Calf", "Leg",
)


# Island numbers follow the first source vertex in each connected component.
# Names describe the visible sculpt. A single surface may include several
# heads of a muscle or continue into a tendon and its distal branches.
_SUPPORT = {
    **dict.fromkeys(range(2, 31), "Tooth"),
    0: "Pelvis", 1: "Sternum", 3: "Cranium", 31: "Mandible", 32: "Hyoid",
    36: "Pubic symphysis",
}
for pair, label in {
    (33, 34): "Clavicle",
    (35, 68): "Carpals",
    (37, 42): "Heel fragment",
    (38, 70): "Middle finger",
    (39, 40): "Navicular",
    (41, 45): "Ulnar carpal",
    (43, 60): "Talus",
    (44, 53): "Ulna",
    (46, 72): "Distal femur",
    (47, 83): "Fifth toe",
    (48, 64): "Upper rib",
    (49, 50): "Radius",
    (51, 65): "Fibula",
    (52, 80): "Calcaneus",
    (54, 55): "Cuboid",
    (56, 57): "Sternoclavicular joint",
    (58, 71): "Thumb",
    (59, 82): "Tibia",
    (61, 62): "Little finger",
    (63, 81): "Index finger",
    (66, 67): "Hallux",
    (69, 73): "Ring finger",
    (74, 75): "Fourth toe",
    (76, 77): "Cuneiforms",
    (78, 79): "Scapula",
    (84, 85): "Second toe",
    (86, 87): "Third toe",
}.items():
    _SUPPORT.update(dict.fromkeys(pair, label))

_DETAILS = (
    "Ear", "Ear", "Nose tip", "Nose tip", "Nasal bridge", "Nasal ala", "Nasal ala",
    "Hyoid cartilage", "Hyoid cartilage", "Eye", "Eye", "Airway", "Airway copy",
    "Deep gluteal tissue", "Deep gluteal tissue", "Iliotibial tract", "Iliotibial tract",
    "Spinal guide", "Spinal guide copy", "Wrist retinaculum", "Wrist retinaculum",
)


def _pairs(*labels):
    return tuple(name for name in labels for _ in range(2))


_SERRATUS = tuple(f"Serratus anterior slip {i}" for i in (2, 8, 5, 7, 9, 6, 4, 3, 1))
_NAMES = (
    tuple(_SUPPORT[i] for i in range(88)),
    _DETAILS,
    (*_pairs("Temporalis", "Buccinator", "Depressor anguli oris", "Depressor labii inferioris"),
     "Nasal root", "Orbicularis oculi", "Orbicularis oculi", "Scalp",
     *_pairs("Medial nasal elevator", "Levator labii superioris", "Levator anguli oris"),
     "Zygomaticus major", "Zygomaticus minor", "Zygomaticus major", "Zygomaticus minor",
     "Mentalis", "Masseter", "Orbicularis oris", "Masseter"),
    (*_pairs("Sternohyoid", "Scalene group"),
     "Sternocleidomastoid sternal", "Sternocleidomastoid clavicular",
     "Sternocleidomastoid sternal", "Sternocleidomastoid clavicular",
     *_pairs("Digastric", "Lateral neck", "Posterior neck", "Levator scapulae",
             "Omohyoid", "Deep infrahyoid")),
    (*_pairs("Trapezius", "Latissimus dorsi", "Rhomboid"), *_SERRATUS, *_SERRATUS),
    _pairs("Teres major", "Teres minor", "Deltoid", "Infraspinatus"),
    _pairs("External oblique", "Pectoralis major", "Rectus abdominis"),
    _pairs("Triceps brachii", "Biceps brachii", "Brachialis"),
    (*_pairs("Extensor digiti minimi", "Extensor carpi ulnaris", "Extensor digitorum", "Palmaris longus"),
     "Anconeus", "Flexor carpi radialis",
     *_pairs("Brachioradialis", "Extensor carpi radialis longus"),
     "Extensor carpi radialis brevis", "Pronator teres", "Pronator teres",
     "Flexor carpi ulnaris", "Flexor carpi ulnaris", "Anconeus",
     "Flexor carpi radialis", "Extensor carpi radialis brevis"),
    _pairs("Hypothenar group", "Deep thenar group", "Thenar group", "Abductor pollicis longus",
           "Extensor pollicis brevis", "Extensor pollicis longus", "Extensor indicis"),
    _pairs("Gluteus maximus", "Gluteus medius", "Tensor fasciae latae"),
    _pairs("Rectus femoris", "Vastus intermedius", "Vastus lateralis", "Vastus medialis", "Sartorius"),
    _pairs("Biceps femoris", "Semimembranosus", "Semitendinosus"),
    _pairs("Pectineus", "Adductor magnus", "Gracilis", "Adductor longus"),
    _pairs("Gastrocnemius", "Soleus"),
    _pairs("Extensor digitorum longus", "Extensor digitorum brevis", "Fibularis longus",
           "Fibularis brevis", "Tibialis anterior", "Extensor hallucis longus",
           "Medial foot", "Lateral foot"),
)
_CENTER = {(0, i) for i in (0, 1, 3, 31, 32, 36)} | {(1, i) for i in (4, 11, 12, 17, 18)} | {
    (2, 8), (2, 11), (2, 22), (2, 24)}


def _world_points(obj):
    mesh = obj.data
    vertices = _array(mesh.vertices, "co", 3, np.float32)
    mat = np.asarray(obj.matrix_world)
    return vertices @ mat[:3, :3].T + mat[:3, 3]


def _pieces(tool, points, expected):
    mesh = tool.data
    islands = _components(len(points), _array(mesh.edges, "vertices", 2))
    if islands.max() + 1 != expected or len(mesh.loops) != 3 * len(mesh.polygons):
        raise ValueError(f"Sculpt topology changed on {tool.name}. Check the island map.")
    loops = _array(mesh.loops, "vertex_index").reshape(-1, 3)
    uv = mesh.uv_layers.active
    if uv is not None:
        coords = _array(uv.data, "uv", 2, np.float32).reshape(-1, 3, 2)
    by_face = islands[loops[:, 0]]
    for number in range(expected):
        mask = by_face == number
        indices, local = np.unique(loops[mask], return_inverse=True)
        part = bpy.data.meshes.new("Sculpt")
        part.vertices.add(len(indices))
        part.vertices.foreach_set("co", points[indices].astype(np.float32).ravel())
        part.loops.add(local.size)
        part.loops.foreach_set("vertex_index", local.astype(np.int32).ravel())
        part.polygons.add(local.size // 3)
        part.polygons.foreach_set("loop_start", np.arange(0, local.size, 3, dtype=np.int32))
        part.polygons.foreach_set("use_smooth", np.ones(local.size // 3, dtype=bool))
        part.update(calc_edges=True)
        if uv is not None:
            output = part.uv_layers.new(name=uv.name, do_init=False)
            output.data.foreach_set("uv", coords[mask].ravel())
        for mat in mesh.materials:
            part.materials.append(mat)
        yield number, points[indices], part


def _child(parent, name):
    group = bpy.data.collections.new(name)
    parent.children.link(group)
    return group


def _pack(image):
    if not image.packed_file:
        image.pack()
    path = "//textures/" + image.name
    image.filepath_raw = path
    for data in image.packed_files:
        data.filepath = path


def _materials(tools):
    for t, color in enumerate(((.81, .72, .57, 1.), (.79, .66, .53, 1.))):
        mat = bpy.data.materials.new("Sculpt " + REGIONS[t])
        mat.diffuse_color = color
        shader = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        shader.inputs["Base Color"].default_value = color
        tools[t].data.materials.append(mat)
    for t, tool in enumerate(tools[2:], 2):
        mat = tool.data.materials[0]
        mat.name = "Sculpt " + REGIONS[t]
        mat.diffuse_color = (.74, .31, .24, 1.)
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        shader = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
        albedo = shader.inputs["Base Color"].links[0].from_node
        stem = Path(albedo.image.filepath).stem
        _pack(albedo.image)

        # The .mtl specifies a second texture which the original import
        # omitted. Keep these tangent-space normals on the same UV layer.
        normal = nodes.new("ShaderNodeTexImage")
        path = DATA / "ecorche" / (stem + "-NMap.jpg")
        normal.image = bpy.data.images.load(str(path))
        normal.image.colorspace_settings.name = "Non-Color"
        normal.location = shader.location.x - 610, shader.location.y - 350
        _pack(normal.image)
        mapping = nodes.new("ShaderNodeNormalMap")
        mapping.location = shader.location.x - 250, normal.location.y
        mapping.inputs["Strength"].default_value = .7
        links.new(normal.outputs["Color"], mapping.inputs["Color"])
        links.new(mapping.outputs["Normal"], shader.inputs["Normal"])
        nodes.active = albedo


def _folders(root):
    support = _child(root, "Sculpt Support")
    details = _child(root, "Sculpt Details")
    muscles = _child(root, "Sculpt Muscles")
    # The artist duplicated the central airway and used two nearly
    # coincident tubes as a substitute for the articulated spinal column.
    guides = _child(details, "Sculpt Internal guides")
    guides.hide_viewport = True
    guides.hide_render = True
    regions = [support, details] + [_child(muscles, "Sculpt " + name) for name in REGIONS[2:]]
    return regions, guides


def extract():
    """Return one mesh object per connected sculpt island in grounded metres."""
    with bpy.data.libraries.load(str(SOURCE), link=False) as (data, target):
        target.objects = [name for name in data.objects if name.startswith("SubTool-")
                          and name != SKELETON]
    tools = sorted(target.objects, key=lambda o: int(o.name.split("-")[1]))
    if len(tools) != len(REGIONS):
        raise ValueError("Unexpected Ecorche subtools")
    scene = bpy.context.scene.collection
    for obj in tools:
        scene.objects.link(obj)
    bpy.context.view_layer.update()
    points = [_world_points(obj) for obj in tools]
    low = np.min([p.min(axis=0) for p in points], axis=0)
    high = np.max([p.max(axis=0) for p in points], axis=0)
    origin = np.array([.5 * (low[0] + high[0]), 0., low[2]])
    scale = HEIGHT / (high[2] - low[2])
    root = _child(scene, "Sculpt")
    regions, guides = _folders(root)
    _materials(tools)
    result = []
    for t, (obj, vertices) in enumerate(zip(tools, points, strict=True)):
        for i, coords, mesh in _pieces(obj, (vertices - origin) * scale, len(_NAMES[t])):
            side = "L" if coords[:, 0].mean() > 0 else "R"
            if (t, i) in _CENTER:
                side = "C"
            label = _NAMES[t][i]
            mesh.name = f"{REGIONS[t]} {t:02d}-{i:02d} - {label}.{side}"
            part = bpy.data.objects.new(mesh.name, mesh)
            part["subtool"] = t
            part["island"] = i
            part["role"] = ("support", "detail", "muscle")[min(t, 2)]
            part["anatomy"] = label
            part["side"] = side
            part["region"] = REGIONS[t]
            folder = guides if t == 1 and i in (12, 17, 18) else regions[t]
            folder.objects.link(part)
            result.append(part)
    bpy.data.batch_remove(ids=tools + [tool.data for tool in tools])
    bpy.context.view_layer.update()
    return result


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    objects = extract()
    print("Sculpt:", len(objects), "objects", sum(len(o.data.polygons) for o in objects), "faces")
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.shading.color_type = "TEXTURE"
            space.shading.show_cavity = True
            space.shading.cavity_type = "BOTH"
            space.shading.curvature_ridge_factor = .45
            space.region_3d.view_rotation = Euler((1.5707963, 0., .22)).to_quaternion()
            space.region_3d.view_perspective = "ORTHO"
            space.region_3d.view_distance = 2.36
            space.region_3d.view_location = (0, 0, HEIGHT * .5)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(TARGET), compress=True)


if __name__ == "__main__":
    main()
