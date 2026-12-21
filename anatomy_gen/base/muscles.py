"""Live, per-rig control of paired muscle shapes in the packaged ecorche."""

from math import log, tanh

import bpy

from . import skeleton


GLOBAL = (("thickness", "Overall Thickness"), ("fullness", "Belly Fullness"))


def _region(label, *names):
    return label, tuple((name.lower().replace(" ", "_"), name) for name in names)


REGIONS = {
    "face": _region("Face and Jaw", "Temporalis", "Masseter", "Buccinator", "Orbicularis oculi",
                    "Zygomaticus major", "Zygomaticus minor", "Medial nasal elevator",
                    "Levator labii superioris", "Levator anguli oris", "Orbicularis oris",
                    "Depressor anguli oris", "Depressor labii inferioris", "Mentalis"),
    "neck": _region("Neck", "Sternocleidomastoid sternal", "Sternocleidomastoid clavicular",
                    "Posterior neck", "Lateral neck", "Levator scapulae", "Scalene group",
                    "Digastric", "Sternohyoid", "Omohyoid", "Deep infrahyoid"),
    "chest": _region("Chest", "Pectoralis major", "Serratus anterior"),
    "abdomen": _region("Abdomen", "Rectus abdominis", "External oblique"),
    "back": _region("Back", "Trapezius", "Latissimus dorsi", "Rhomboid"),
    "shoulders": _region("Shoulders", "Deltoid", "Infraspinatus", "Teres major", "Teres minor"),
    "upper_arm": _region("Upper Arm", "Biceps brachii", "Triceps brachii", "Brachialis"),
    "forearm": _region("Forearm", "Brachioradialis", "Pronator teres", "Anconeus",
                       "Flexor carpi ulnaris", "Flexor carpi radialis", "Palmaris longus",
                       "Extensor carpi radialis longus", "Extensor carpi radialis brevis",
                       "Extensor carpi ulnaris", "Extensor digitorum", "Extensor digiti minimi",
                       "Extensor indicis", "Abductor pollicis longus", "Extensor pollicis brevis",
                       "Extensor pollicis longus"),
    "hand": _region("Hand", "Thenar group", "Deep thenar group", "Hypothenar group"),
    "hips": _region("Hips", "Gluteus maximus", "Gluteus medius", "Tensor fasciae latae"),
    "front_thigh": _region("Front Thigh", "Rectus femoris", "Vastus lateralis",
                           "Vastus medialis", "Vastus intermedius", "Sartorius"),
    "inner_thigh": _region("Inner Thigh", "Adductor longus", "Adductor magnus", "Gracilis", "Pectineus"),
    "hamstrings": _region("Hamstrings", "Biceps femoris", "Semimembranosus", "Semitendinosus"),
    "calves": _region("Calves", "Gastrocnemius", "Soleus"),
    "shin": _region("Shin", "Tibialis anterior", "Fibularis longus", "Fibularis brevis",
                    "Extensor digitorum longus", "Extensor hallucis longus"),
    "foot": _region("Foot", "Medial foot", "Lateral foot", "Extensor digitorum brevis"),
}

_BY_LABEL = {label: key for _, entries in REGIONS.values() for key, label in entries}
# Supporting tissue follows its covering muscle without a separate slider.
_BY_LABEL.update({"Iliotibial tract": "vastus_lateralis", "Deep gluteal tissue": "gluteus_maximus"})
REGION_FOR = {key: region for region, (_, entries) in REGIONS.items() for key, _ in entries}
SHAFTS = {"upper_arm", "forearm", "front_thigh", "inner_thigh", "hamstrings", "calves", "shin"}
_VALUES = "_anatomy_muscles"
SHAPES = ("Muscle thickness", "Belly fullness")


def key_for(obj):
    if obj is None or obj.get(skeleton.ROLE) != "muscles":
        return None
    label = obj.get("anatomy", "")
    return _BY_LABEL.get(label.partition(" slip ")[0])


def read():
    rig = skeleton.armature()
    return dict(rig.get(_VALUES, {})) if rig else {}


def _response(x, limit):
    # The negative range is shorter, especially for thin layers on the ribs.
    # Match the slope on either side of neutral for smooth dragging.
    return tanh(x) if x >= 0. else x * limit / (limit - x)


def _weights(params, key):
    # Compose factors about 1 and saturate smoothly when stacking extremes.
    region = REGION_FOR[key]
    individual = log(params.get(key, 1.))
    size = log(params.get("thickness", 1.)) + log(params.get(region, 1.))
    belly = log(params.get("fullness", 1.)) + individual
    shaft = region in SHAFTS
    return (_response(1.25 * size + .60 * individual, .56 if shaft else .26),
            _response(1.55 * belly + .28 * size, .31 if shaft else .18))


def apply(rig, params):
    previous = dict(rig.get(_VALUES, {}))
    if previous == params:
        return
    root = skeleton.root_for(rig)
    group = skeleton.branch("muscles", root) if root else None
    if (not group or not rig.is_editable or not rig.visible_get()
            or bpy.context.mode not in {"OBJECT", "POSE"}):
        raise RuntimeError("Select an editable anatomy model in Object or Pose mode")

    changed = {}
    for key in REGION_FOR:
        weights = _weights(params, key)
        if weights != _weights(previous, key):
            changed[key] = weights
    edits = []
    for obj in group.all_objects:
        key = key_for(obj)
        if key not in changed or obj.parent != rig:
            continue
        mesh = obj.data
        if not mesh.is_editable or mesh.users != 1:
            raise RuntimeError("Muscle edits need local, single-user meshes")
        edits.append((obj, key))

    # Models generated before the muscle controls can be upgraded in place.
    missing = [(obj, key) for obj, key in edits if not obj.data.shape_keys
               or any(name not in obj.data.shape_keys.key_blocks for name in SHAPES)]
    if missing:
        from . import muscle_form
        muscle_form.install(rig, missing)
    for obj, key in edits:
        blocks = obj.data.shape_keys.key_blocks
        for name, value in zip(SHAPES, changed[key], strict=True):
            if blocks[name].value != value:
                blocks[name].value = value
    rig[_VALUES] = params
    if bpy.app.background:
        bpy.context.view_layer.update()


def accessors(name):
    def get_value(settings):
        if settings.id_data == bpy.context.scene:
            rig = skeleton.armature()
            if rig:
                return rig.get(_VALUES, {}).get(name, 1.)
        return 1.

    def set_value(settings, value):
        if settings.id_data != bpy.context.scene:
            return
        rig = skeleton.armature()
        if not rig:
            return
        params = dict(rig.get(_VALUES, {}))
        if value == 1.:
            params.pop(name, None)
        else:
            params[name] = value
        try:
            apply(rig, params)
        except (RuntimeError, ValueError) as error:
            message = str(error)
            if bpy.app.background:
                print(f"[Anatomy Generator] {message}")
            else:
                bpy.context.window_manager.popup_menu(
                    lambda menu, context: menu.layout.label(text=message), title="Anatomy Generator", icon="ERROR")

    return get_value, set_value


def reset():
    rig = skeleton.armature()
    if rig:
        apply(rig, {})
