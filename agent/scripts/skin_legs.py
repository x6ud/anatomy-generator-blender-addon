"""Shared leg falloff and the anterior tibial and fibular ankle tendons."""

import numpy as np

from attachments import _ramp
from skin_fit import posed_frame
from skin_keys import drive, drive_length, key
from skin_spans import install
from skin_torso import _to


def _blend(lo, hi, s):
    """A mostly linear ramp with rounded ends to limit compression inside hinges."""
    t = np.clip((s - lo) / (hi - lo), 0., 1.)
    ease = .18
    a = np.minimum(t, 1 - t)
    slope = np.where(a < ease, .5 * a ** 2 / ease, a - .5 * ease) / (1 - ease)
    return np.where(t < .5, slope, 1 - slope)


# Span each belly to a sliding point at its retinaculum. The long fibular
# tendon continues under the arch as a rigid part of the foot.
_LINES = (
    ("Tibialis anterior", "Tibia.", (124, 23, 408), "Tarsus.", (97, 55, 77)),
    ("Fibularis longus", "Fibula.", (135, 53, 435), "Tarsus.", (140, 97, 69)),
    ("Fibularis brevis", "Fibula.", (137, 75, 239), "Tarsus.", (138, 94, 69)),
)


def helpers(rig):
    install(rig, _LINES)


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    name = obj["anatomy"]
    _, y, z = p.T
    if name == "Tibialis anterior":
        shaft = "Tibia"
        belly = _blend(398., 244., z)
        ankle = _blend(131., 30., z + .43 * (y - 51.))
    else:
        shaft = "Fibula"
        belly = _blend(414., 245., z) if name == "Fibularis longus" else _blend(242., 145., z)
        ankle = _blend(117., 22., z + .45 * (y - 91.))
    skin = _to({shaft + side: 1.}, "Span " + name + side, belly)
    return _to(skin, "Tarsus" + side, ankle)


def instep(obj, p, rig, side):
    """Straighten the ankle bridge as the foot points down."""
    joint = rig.data.bones["Tarsus" + side].parent.name
    posed, inverse = posed_frame(obj, p, rig, {joint: (45., 0., 0.)})
    s = p[:, 2] + p[:, 1]
    # Find the loaded centre line through the instep and low shin.
    # Shift whole sections together so the four distal slips stay distinct.
    samples = np.arange(35., 262., 5.)
    w = np.exp(-.5 * ((s[:, None] - samples) / 10.)**2)
    y, z = ((w.T @ posed[:, 1:]) / w.sum(0)[:, None]).T
    line = np.interp(z, [z[0], z[-1]], [y[0], y[-1]])
    shift = np.interp(s, samples, line - y)
    if obj["anatomy"] == "Tibialis anterior":
        shift *= .92 * _ramp(38., 94., s) * _ramp(259., 182., s)
    else:
        shift *= .82 * _ramp(38., 98., s) * _ramp(259., 211., s)
    delta = shift[:, None] * inverse[:, :, 1]
    shape = key(obj, "Instep tension", p + delta)
    drive(shape, rig, joint, "X", "max(0.,angle*1.27323954)", "ZYX")


def correctives(obj, p, rig, weights):
    """Shortening widens the belly without lifting its deep edge off the shaft."""
    name = obj["anatomy"]
    side = "." + obj["side"].lower()
    span = "Span " + name + side
    x, y, z = p.T
    if name == "Tibialis anterior":
        support = _ramp(152., 292., z) * _ramp(420., 350., z)
        center = 105. + .083 * (z - 175.)
        front = 53. - .14 * (z - 240.)
        dy = np.minimum(y - front, 0.)
    else:
        support = (_ramp(117., 243., z) * _ramp(440., 351., z) if name == "Fibularis longus"
                   else _ramp(110., 176., z) * _ramp(251., 218., z))
        center = 144. if name == "Fibularis longus" else 136.
        dy = np.maximum(0., y - (94. - .135 * (z - 145.)))
    radial = np.column_stack((np.sign(x) * np.maximum(0., abs(x) - center), dy, np.zeros_like(z)))
    shape = key(obj, "Ankle tension", p + .12 * support[:, None] * radial)
    drive_length(shape, rig, span, "max(-.2,min(1.,(1.-length_ratio)*12.))")
    if name == "Tibialis anterior":
        instep(obj, p, rig, side)
    else:
        foot = rig.data.bones["Tarsus" + side].parent.name
        # Keep the paired tendons behind the lateral malleolus as the
        # heel rises. Fade out above the arch and below the bellies.
        h = z + .45 * (y - 91.)
        pull = _ramp(20., 73., h) * _ramp(202., 96., h)
        direction = np.array((np.sign(x.mean()) * 2., 7., 0.))
        shape = key(obj, "Malleolar glide", p + pull[:, None] * direction)
        drive(shape, rig, foot, "X", "max(0.,angle*1.27323954)", "ZYX")
