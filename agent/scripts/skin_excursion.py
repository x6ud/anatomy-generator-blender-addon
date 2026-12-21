"""Transmit wrist and finger motion to the extrinsic muscles of the hand."""

import numpy as np

from attachments import _ramp
from skin_keys import drive, key, rotation


# Shared bellies take the mean excursion of their branches. The short
# thumb extensor ends on the proximal phalanx and skips the tip.
_DIGITS = {
    "Extensor digitorum": (2, 3, 4, 5),
    "Extensor digiti minimi": (5,),
    "Extensor indicis": (2,),
    "Extensor pollicis longus": (1,),
    "Extensor pollicis brevis": (1,),
}


# Position of the transition to the free tendon on this sculpture,
# expressed as a fraction of the length of the ulna.
_JUNCTION = {
    "Extensor carpi radialis longus": .42,
    "Extensor carpi radialis brevis": .51,
    "Flexor carpi radialis": .45,
    "Palmaris longus": .47,
}


def _glide(points, ulna, s, name):
    """Return a unit longitudinal pull along the fitted muscle, in mm."""
    length = 1000. * ulna.length
    start = max(.12 * length, s.min() + .025 * length)
    end = .90 * length
    span = end - start
    peak = _JUNCTION[name] * length if name in _JUNCTION else start + .55 * span

    # Sample the centreline in a fixed plane normal to the forearm.
    # Smooth over several sections so isolated edges do not steer it.
    grid = np.linspace(start - .1 * span, end + .1 * span, 25)
    sigma = max(.045 * length, .09 * span)
    w = np.exp(-.5 * ((grid[:, None] - s) / sigma)**2)
    path = (w @ points) / w.sum(axis=1)[:, None]
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]

    def sample(field):
        return np.column_stack([np.interp(s, grid, col) for col in field.T])

    axis = sample(tangent)
    radial = points - sample(path)
    radial -= np.sum(radial * axis, axis=1)[:, None] * axis
    gain = _ramp(start, peak, s) * _ramp(end, peak, s)
    # The derivative of the axial pull is the local longitudinal strain.
    # Compensate through the belly, fading out before the thin tendon.
    t = np.clip((s - start) / (peak - start), 0., 1.)
    strain = 6. * t * (1. - t) / (peak - start)
    if name in _JUNCTION:
        # Translate along one chord to keep a loaded tendon straight. Restore
        # part of its cross-section as it slides back towards the wrist.
        axis = (path[-1] - path[0]) / np.linalg.norm(path[-1] - path[0])
        t = np.clip((s - peak) / (end - peak), 0., 1.)
        strain -= .65 * 6. * t * (1. - t) / (end - peak)
    return min(1., span / (.6 * length)) * (gain[:, None] * axis - .45 * strain[:, None] * radial)


def install(obj, points, rig, ulna, palm, local, s):
    """Use the tendon offset from each joint as its moment arm."""
    name = obj["anatomy"]
    if name in ("Brachioradialis", "Pronator teres"):
        # Both insert on the radius and do not cross the wrist.
        return
    u, v, w = local.T
    length = ulna.length * 1000.
    through = np.abs(v) < 8. * (palm.length / .052)
    if s.min() > .77 * length or v.max() < 0. or not through.any():
        return
    # One unit of joint rotation pulls a tendon by its offset from the
    # hinge. Retain part of that travel as stretch along the forearm.
    x, z = u[through].mean(), w[through].mean()
    glide = _glide(points, ulna, s, name)
    share = .46 if name in _JUNCTION else .38
    travel = .04 * length
    shape = key(obj, "Wrist excursion", points + travel * glide)
    shape.slider_min = -1.
    drive(shape, rig, palm.name, "XZ", f"({x:.5f}*z-({z:.5f})*x)*{share/travel:.7f}")

    if name not in _DIGITS:
        return
    side = obj["side"].lower()
    amount = .023 * length
    pull = key(obj, "Finger excursion", points + amount * glide)
    pull.slider_min = -1.
    driver = pull.driver_add("value").driver
    terms = []
    for digit in _DIGITS[name]:
        for level, lever in (("Proximal", 8), ("Middle", 6), ("Distal", 4)):
            if digit == 1 and (level == "Middle" or level == "Distal" and name.endswith("brevis")):
                continue
            bone = rig.data.bones[f"{level} hand {digit}.{side}"].parent
            variable = level[0].lower() + str(digit)
            rotation(driver, rig, variable, bone.name, "Z")
            terms.append(f"{lever}*{variable}")
    sign = -1. if side == "l" else 1.
    gain = sign * .25 * (palm.length / .052) / (len(_DIGITS[name]) * amount)
    driver.expression = f"({'+'.join(terms)})*{gain:.7f}"
