"""Posterosuperior cuff and teres major from the blade to the humerus."""

import numpy as np

import skin_spans
from attachments import _ramp
from skin_elbow import _frame
from skin_keys import key, rotation


# (Medial, distal, anterior) in the 290 mm humerus frame, in mm.
_ATTACHMENTS = {
    "Teres major": ((94., 109., -12.), (-7., 49., 9.)),
    "Teres minor": ((77., 80., -20.), (-19., 12., -21.)),
    "Infraspinatus": ((94., 45., -25.), (-11., 12., -24.7)),
}


def helpers(rig):
    arm = rig.data.bones["Humerus.l"]

    basis = np.asarray(arm.matrix_local)[:3, :3] * (arm.length / .29)

    def point(q):
        return 1000. * np.asarray(arm.head_local) + basis @ q

    lines = [(name, "ScapulaBlade.", point(base), "Humerus.", point(tip))
             for name, (base, tip) in _ATTACHMENTS.items()]
    skin_spans.install(rig, lines)
    # Increase transverse compensation slightly as some of the belly is
    # blended with the unscaled scapula at the broad proximal attachment.
    for name in _ATTACHMENTS:
        for side in (".l", ".r"):
            c = rig.pose.bones["Span " + name + side].constraints["Muscle length"]
            c.volume = "VOLUME_XZX"
            c.bulge = 1.28


def _coordinates(obj, p, rig):
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    bone = rig.data.bones["Humerus" + side]
    scale = np.array((sign, 1., 1.)) * (.29 / bone.length)
    return side, bone, _frame(bone, p) * scale, scale


def weights(obj, p, rig):
    side, _, q, _ = _coordinates(obj, p, rig)
    name = obj["anatomy"]
    base, tip = _ATTACHMENTS[name]
    line = np.subtract(tip, base)
    t = (q - base) @ line / (line @ line)
    span = _ramp(-.05, .62, t)
    if name == "Infraspinatus":
        # Keep the broad superior border under the spine of the scapula.
        span *= _ramp(100., 24., q[:, 0] - .38 * q[:, 1])
    return {"ScapulaBlade" + side: 1. - span, "Span " + name + side: span}


def correctives(obj, p, rig, weights):
    """Bend the free tendon around the humeral head when the chord meets it."""
    side, bone, q, scale = _coordinates(obj, p, rig)
    sign = 1. if side == ".l" else -1.
    control = "LeftArm" if side == ".l" else "RightArm"
    basis = np.asarray(bone.matrix_local)[:3, :3]
    name = obj["anatomy"]
    base, tip = _ATTACHMENTS[name]
    axis = np.subtract(base, tip)
    axis /= np.linalg.norm(axis)
    s = (q - tip) @ axis

    def shift(label, window, direction, expression):
        # Shear across the fibres to avoid doubling back along the line.
        transverse = direction - axis * (axis @ direction)
        delta = ((window[:, None] * transverse) / scale) @ basis.T
        driver = key(obj, label, p + delta).driver_add("value").driver
        var = driver.variables.new()
        var.name, var.type = "r", "TRANSFORMS"
        target = var.targets[0]
        target.id, target.bone_target = rig, "Span " + name + side
        target.transform_type, target.transform_space = "SCALE_Y", "LOCAL_SPACE"
        for channel in "WXYZ":
            rotation(driver, rig, channel.lower(), control, channel, "QUATERNION")
        driver.expression = expression

    # Signed anterior component of the humeral insertion in the blade frame.
    a, b, c = tip
    z = f"({sign * 2 * a}*(x*z-y*w)+{2 * b}*(y*z+x*w)+{c}*(1-2*x*x-2*y*y))"
    if name == "Teres major":
        # The insertion crosses in front of the joint on the way overhead.
        tendon = _ramp(1., 26., s) * _ramp(89., 35., s)
        shift("Anterior wrap", tendon, (3., -5., 37.),
              f"min(1,max(0,(r-1.50)*10))*min(1,max(0,({z}+24)*.05))")
    else:
        # Keep adjacent posterior tendons on the same side of the head.
        # Roll changes which side bears the load even at the same length.
        tendon = _ramp(1., 24., s) * _ramp(76., 28., s)
        swing = f"min(1,max(0,({z}+21)*.035))"
        shift("Lateral wrap", tendon, (-29., 23., 0.), f"min(1,max(0,(r-.98)*4.6))*{swing}")
        shift("Posterior wrap", tendon, (0., 0., -28.), f"min(1,max(0,(r-1.11)*7.6))*(1-.63*{swing})")
        edge = _ramp(4., 27., s) * _ramp(66., 28., s)
        bend = (-4., 13., 0.) if name == "Infraspinatus" else (-1., 6., 0.)
        shift("Inferior rim", edge, bend, f"min(1,max(0,(r-1.10)*12))*min(1,max(0,{z}*.062))")
        belly = _ramp(16., 58., s) * _ramp(103., 54., s)
        shift("Posterior glide", belly, (0., -3., -19.),
              f"min(1,max(0,({z}+10)*.029))*min(1,max(0,(r-.77)*4))")
