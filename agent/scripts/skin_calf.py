"""Twin gastrocnemius heads, the deep soleus and a shared heel cord."""

import numpy as np

from attachments import _ramp
from skin_keys import drive, drive_length, key
from skin_legs import _blend
from skin_spans import install
from skin_torso import _to


# The sculpt splits into two disconnected caps above 485 mm. Aim from
# the tibial frame at each cap's centre to keep the origins on the femur
# without transferring the full knee rotation to the contracted belly.
_LINES = (
    ("Medial gastrocnemius", "Tibia.", (95, 111, 233), "Femur.", (80, 53, 488)),
    ("Lateral gastrocnemius", "Tibia.", (127, 108, 245), "Femur.", (121, 54, 495)),
    ("Soleus", "Tibia.", (135, 59, 427), "Tarsus.", (112, 116, 42)),
    ("Achilles", "Tibia.", (113, 112, 247), "Tarsus.", (112, 116, 42)),
)


def helpers(rig):
    install(rig, _LINES)


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    x, _, z = p.T
    if obj["anatomy"] == "Gastrocnemius":
        # The two origins share a sculpted surface. Split the weights
        # across the intercondylar notch and reunite them at the belly.
        lateral = _blend(84., 116., abs(x))
        pull = _blend(222., 410., z)
        skin = {"Tibia" + side: 1. - pull,
                "Span Medial gastrocnemius" + side: pull * (1. - lateral),
                "Span Lateral gastrocnemius" + side: pull * lateral}
    else:
        skin = _to({"Tibia" + side: 1.}, "Span Soleus" + side, _blend(402., 159., z))
    # The two sculpted heel layers slide together into the calcaneus.
    skin = _to(skin, "Span Achilles" + side, _blend(290., 171., z))
    return _to(skin, "Tarsus" + side, _blend(76., 32., z))


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    x, y, z = p.T
    sign = 1. if side == ".l" else -1.
    radius = x - sign * 112.
    belly = _ramp(137., 283., z) * _ramp(421., 325., z)
    offset = np.column_stack((radius, np.maximum(y - 64., 0.), np.zeros(len(z))))
    offset[:, 0] *= _ramp(50., 135., abs(x))
    shape = key(obj, "Heel lift", p + .085 * belly[:, None] * offset)
    drive_length(shape, rig, "Span Achilles" + side, "max(-.2,min(1.,(1.-length_ratio)*6.))")
    if obj["anatomy"] == "Gastrocnemius":
        shape = key(obj, "Knee contraction", p + .10 * belly[:, None] * offset)
        drive_length(shape, rig, "Span Medial gastrocnemius" + side, "max(0.,min(1.,(1.-length_ratio)*5.))")

    # The heel rises and rotates faster than the free tendon.
    foot = rig.data.bones["Tarsus" + side].parent.name
    transition = _ramp(31., 62., z) * _ramp(96., 62., z)
    shape = key(obj, "Achilles tangent", p + transition[:, None] * (0., 2.5, 0.))
    shape.slider_min = -1.
    drive(shape, rig, foot, "X", "angle*1.27324", "ZYX")

    # Take up the slack just above the heel, staying tangent to both
    # heads where they converge onto the free Achilles.
    chord = _ramp(74., 119., z) * _ramp(197., 119., z)
    shape = key(obj, "Achilles tension", p + chord[:, None] * (0., 3.8, 0.))
    drive(shape, rig, foot, "X", "min(1.,max(-angle*2.29183,angle*.5361))", "ZYX")

    # In a squat the two layers compress together between thigh and
    # shin. Draw the medial bulge underneath the pes tendons over
    # the final 40 degrees of flexion.
    compression = _ramp(173., 259., z) * _ramp(449., 370., z)
    squeeze = np.column_stack((.055 * radius, -.245 * np.maximum(0., y - 73.), np.zeros(len(z))))
    squeeze[:, 0] += sign * 19. * _ramp(119., 62., abs(x))
    squeeze[:, 0] -= sign * 4. * _ramp(119., 166., abs(x))
    squeeze[:, 1] -= 5. * _ramp(68., 102., y)
    shape = key(obj, "Calf compression", p + compression[:, None] * squeeze)
    drive(shape, rig, "ShinControl" + side, "X", "max(0.,min(1.,-angle*1.4324-3.25))")
