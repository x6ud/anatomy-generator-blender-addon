"""Pose corrections and independent rest-space belly dimensions."""

import numpy as np

from attachments import _ramp
from surfaces import _array


# Parent, property, and longitudinal support as fractions of the bone length.
# All channels fade to zero before the insertion surfaces.
_FIELDS = {
    "Biceps brachii": ("Humerus", "Biceps", (.24, .53, .66, .94)),
    "Triceps brachii": ("Humerus", "Triceps", (.15, .49, .67, .96)),
    "Deltoid": ("Humerus", "Deltoid", (-.12, .09, .21, .48)),
    "Rectus femoris": ("Femur", "Quadriceps", (.09, .34, .54, .92)),
    "Vastus lateralis": ("Femur", "Quadriceps", (.09, .34, .54, .92)),
    "Vastus medialis": ("Femur", "Quadriceps", (.12, .46, .67, .98)),
    "Gastrocnemius": ("Tibia", "Calf", (.0, .24, .44, .83)),
    "Soleus": ("Tibia", "Calf", (.07, .30, .55, .86)),
}


def key(obj, name, points):
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    shape = obj.shape_key_add(name=name, from_mix=False)
    shape.data.foreach_set("co", (.001 * points).astype(np.float32).ravel())
    return shape


def rotation(driver, rig, name, bone, axis, mode=None):
    """Add an evaluated local rotation, including constraints and Auto IK."""
    var = driver.variables.new()
    var.name = name
    var.type = "TRANSFORMS"
    target = var.targets[0]
    target.id = rig
    target.bone_target = bone
    target.transform_type = "ROT_" + axis
    target.transform_space = "LOCAL_SPACE"
    target.rotation_mode = mode or "SWING_TWIST_" + axis


def drive(shape, rig, bone, axes, expression, mode=None):
    driver = shape.driver_add("value").driver
    for axis in axes:
        rotation(driver, rig, axis.lower() if len(axes) > 1 else "angle", bone, axis, mode)
    driver.expression = expression
    return shape


def drive_length(shape, rig, span, expression):
    """Read the evaluated axial scale of a Stretch To bone in its parent frame."""
    shape.slider_min = -.2
    driver = shape.driver_add("value").driver
    length(driver, rig, span)
    driver.expression = expression


def length(driver, rig, span):
    var = driver.variables.new()
    var.name, var.type = "length_ratio", "TRANSFORMS"
    target = var.targets[0]
    target.id, target.bone_target = rig, span
    target.transform_type, target.transform_space = "SCALE_Y", "LOCAL_SPACE"


def _offset(p, bone, support, name):
    frame = np.asarray(bone.matrix_local)
    x, y, z = ((p - frame[:3, 3] * 1000.) @ frame[:3, :3]).T
    length = bone.length * 1000.
    t = y / length
    a, b, c, d = support
    mask = _ramp(a, b, t) * _ramp(d, c, t)
    # Keep the face against the shaft in place. A common radial field for
    # adjacent heads keeps their shared borders moving together.
    if bone.name.startswith("Humerus"):
        sign = 1. if bone.name.endswith(".l") else -1.
        x = x + 14. * sign
        if name == "Biceps":
            mask *= _ramp(9., 48., z)
            z = z - 9.
        elif name == "Triceps":
            mask *= _ramp(-4., -41., z)
        else:
            mask *= _ramp(27., 60., np.hypot(x, z)) * _ramp(50., -20., x * sign)
    else:
        mask *= _ramp(.049, .122, np.hypot(x, z) / length)
        mask *= _ramp(-12., 37., z if name == "Quadriceps" else -z)
    radial = np.column_stack((x, np.zeros_like(x), z))
    return mask[:, None] * radial @ frame[:3, :3].T


def _size(obj, rig, pose, name, p, delta):
    prop = name + " size"
    if prop not in pose:
        pose[prop] = 1.
        pose.id_properties_ui(prop).update(default=1., min=.8, max=1.3, precision=2,
                                         description="Belly fullness, with tendons held fixed")
    shape = key(obj, prop, p + delta * .30)
    shape.slider_min = -1.
    driver = shape.driver_add("value").driver
    var = driver.variables.new()
    var.name = "size"
    var.type = "SINGLE_PROP"
    var.targets[0].id = rig
    var.targets[0].data_path = pose.path_from_id() + '["' + prop + '"]'
    driver.expression = "(size-1)/0.30"


def contract(obj, rig, side, p, delta):
    # Use the evaluated ulna hinge. This also responds to Auto IK.
    shape = key(obj, "Elbow flexion", p + delta)
    sign = "-" if side == ".l" else ""
    drive(shape, rig, "Ulna" + side, "Z", f".5-.5*cos(min(pi,max(0,{sign}angle*1.44)))")


def install(parts, rig):
    for obj in parts:
        field = _FIELDS.get(obj["anatomy"])
        if not field:
            continue
        bone, name, support = field
        side = "." + obj["side"].lower()
        base = rig.data.bones[bone + side]
        p = _array(obj.data.vertices, "co", 3, np.float32).astype(float) * 1000.
        delta = _offset(p, base, support, name)
        _size(obj, rig, rig.pose.bones[base.parent.name], name, p, delta)
        if name == "Biceps":
            contract(obj, rig, side, p, .115 * delta)
    rig.update_tag(refresh={"OBJECT", "DATA"})
