"""Weights for the paired jaw elevators and the shared oral commissures."""

import numpy as np

import skin_spans
from attachments import _islands, _ramp
from skin_keys import drive, key
from skin_torso import _to


def helpers(rig):
    """Give each masseter and temporal insertion its own tension line."""
    skin_spans.install(rig, (
        ("Masseter", "Cranium", (61., -43., 1615.), "Lower jaw", (48., -20., 1557.)),
        ("Temporalis", "Cranium", (66., -24., 1637.), "Lower jaw", (52., -34., 1608.)),
    ))


def _lip(obj, x, z):
    # Follow the two disconnected rims of the aperture up to the first
    # bridge near each corner. A height cutoff would mix the lips there.
    for width in np.linspace(.75, .45, 19) * x.max():
        rims = _islands(obj.data, x < width)
        if len(rims) == 2 and all(x[ids].min() < width * .2 for ids in rims):
            break
    else:
        raise ValueError("Expected two separate lip rims on " + obj.name)
    lower, upper = sorted(rims, key=lambda ids: z[ids].mean())
    jaw = _ramp(1595., 1556., z)
    # Keep the jaw response broad on the lower lip. Both rims converge
    # to the same partial rotation at the commissure.
    jaw[upper] *= (x[upper] / width) ** 2.5
    follow = .92 + .08 * _ramp(1572., 1555., z[lower])
    jaw[lower] += (1. - (x[lower] / width) ** 2.5) * (follow - jaw[lower])
    return jaw


def weights(obj, p, rig):
    name = obj["anatomy"]
    side = obj["side"].lower()
    x, y, z = p.T
    x = np.abs(x)
    skull = {"Cranium": 1.}
    if name == "Masseter":
        jaw = _ramp(1610., 1567., z)
        belly = _ramp(1555., 1577., z) * _ramp(1617., 1593., z)
        return _to(_to(skull, "Lower jaw", jaw), "Span Masseter." + side, .88 * belly)
    if name == "Temporalis":
        # Only the tendon under the zygomatic arch follows the coronoid.
        tendon = _ramp(1634., 1610., z) * _ramp(1., -21., y)
        belly = _ramp(1608., 1618., z) * _ramp(1638., 1621., z) * _ramp(3., -23., y)
        return _to(_to(skull, "Lower jaw", tendon), "Span Temporalis." + side, .75 * belly)
    if name == "Mentalis":
        return {"Lower jaw": 1.}
    if name == "Orbicularis oris":
        jaw = _lip(obj, x, z)
    elif name == "Buccinator":
        rear = _ramp(-78., -46., y)
        jaw = _ramp(1602. + 10. * rear, 1556. + 17. * rear, z)
    elif name in {"Depressor labii inferioris", "Depressor anguli oris"}:
        jaw = _ramp(1597., 1556., z)
    elif name in {"Zygomaticus major", "Zygomaticus minor", "Levator anguli oris"}:
        jaw = _ramp(1601., 1556., z)
    else:
        return skull
    return _to(skull, "Lower jaw", jaw)


def correctives(obj, p, rig, weights):
    """Spread both mouth corners and expose the upper incisors as the jaw opens."""
    if obj["anatomy"] not in {"Orbicularis oris", "Buccinator", "Zygomaticus major",
                              "Depressor labii inferioris", "Depressor anguli oris"}:
        return
    x, y, z = p.T
    # Share a single field across the corner and the adjoining cheek.
    # This only offsets the lips along directions the jaw hinge cannot.
    w = _ramp(1545., 1570., z) * _ramp(1606., 1582., z)
    w *= _ramp(-40., -73., y) * _ramp(49., 25., abs(x))
    q = p.copy()
    q[:, 0] += .154 * x * w
    if obj["anatomy"] == "Orbicularis oris":
        upper = _ramp(.40, .09, weights["Lower jaw"])
        q[:, 2] += 2.85 * w * upper * _ramp(26., 5., abs(x))
    shape = key(obj, "Open vowel", q)
    drive(shape, rig, "Mandible", "X", "max(0,angle*180/(24*pi))")
