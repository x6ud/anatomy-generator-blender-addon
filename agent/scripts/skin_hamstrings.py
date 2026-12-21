"""Ischial fibres and the medial and lateral tendons crossing the knee."""

import numpy as np

import skin_knee
from attachments import _ramp
from skin_keys import drive, drive_length, key
from skin_legs import _blend
from skin_spans import install
from skin_torso import _to


# Aim back up the thigh so axial rotation is shared with the shaft.
_LINES = (
    ("Biceps femoris", "Femur.", (110, 64, 622), "Pelvis", (80, 77, 852)),
    ("Semimembranosus", "Femur.", (65, 55, 622), "Pelvis", (55, 47, 816)),
    ("Semitendinosus", "Femur.", (69, 74, 622), "Pelvis", (62, 71, 819)),
    ("Gracilis insertion", "Femur.", (79, 55, 695), "Tibia.", (84, 35, 404)),
    ("Sartorius insertion", "Femur.", (79, 55, 695), "Tibia.", (87, 31, 407)),
    ("Semitendinosus insertion", "Femur.", (79, 55, 695), "Tibia.", (86, 49, 390)),
    ("Semimembranosus insertion", "Femur.", (79, 55, 695), "Tibia.", (87, 39, 397)),
    ("Lateral knee", "Femur.", (116, 66, 686), "Fibula.", (131, 60, 419)),
)


def helpers(rig):
    install(rig, _LINES)


def distal(obj, p, rig, skin):
    """Share one fan at the medial condyle, with a separate lateral line."""
    side = "." + obj["side"].lower()
    lateral = obj["anatomy"] == "Biceps femoris"
    name = "Lateral knee" if lateral else obj["anatomy"] + " insertion"
    return _to(skin, "Span " + name + side, _blend(722., 491., p[:, 2]))


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    name = obj["anatomy"]
    x, y, z = p.T
    proximal = _ramp(572., 795., z)
    if name == "Biceps femoris":
        # The short head originates along the femur, not on the pelvis.
        proximal *= 1. - .85 * _ramp(78., 144., abs(x)) * _ramp(89., 41., y)
    skin = _to({"Femur" + side: 1.}, "Span " + name + side, proximal)
    return distal(obj, p, rig, skin)


def correctives(obj, p, rig, weights):
    name = obj["anatomy"]
    side = "." + obj["side"].lower()
    x, y, z = p.T
    sign = 1 if side == ".l" else -1
    cx, cy = {"Biceps femoris": (114., 64.), "Semitendinosus": (66., 72.),
              "Semimembranosus": (64., 55.)}[name]
    delta = np.column_stack((x - sign * cx, y - cy, np.zeros(len(p))))
    support = _ramp(802., 710., z) * _ramp(523., 630., z)
    # Fill the gap along the posterior septum as the long heads elongate.
    dx, dy = {"Biceps femoris": (-6., -5.), "Semitendinosus": (4., -2.),
              "Semimembranosus": (2., -3.)}[name]
    pose = p + support[:, None] * ((sign * dx, dy, 0.) - .18 * delta)
    shape = key(obj, "Ischial stretch", pose)
    drive_length(shape, rig, "Span " + name + side, "max(-.2,min(1.,(length_ratio-1)*1.4))")
    support = _ramp(747., 648., z) * _ramp(454., 544., z)
    shape = key(obj, "Hamstring contraction", p + .18 * support[:, None] * delta)
    drive(shape, rig, "ShinControl" + side, "X", ".5-.5*cos(angle)")
    if name == "Biceps femoris":
        skin_knee.lateral(obj, p, rig)
    else:
        skin_knee.medial(obj, p, rig)
