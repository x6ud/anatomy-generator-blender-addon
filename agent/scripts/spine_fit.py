"""Fit the lumbar arc and nuchal surfaces in the aligned rest pose (mm)."""

import numpy as np

from surfaces import _array


# Rest displacement of the two inner Bezier handles (mm). The midspan
# displacement is 18 mm. Skew the correction toward the larger L1/L2 gap.
_IN, _OUT = 18.5, 29.5


def _ramp(a, b, x):
    t = np.clip((x - a) / (b - a), 0., 1.)
    return t * t * (3. - 2. * t)


def _lumbar(p):
    # Measure height along the sloping endplates. The same field acts on
    # both sides of each disc and on its neighbours' joint frames.
    _, y, z = p.T
    level = (z - .34 * (y - 25.) * _ramp(1100, 1010, z)
             + .12 * (y - 16.) * _ramp(1140, 1200, z))
    t = np.clip((level - 1001.) / 196., 0., 1.)
    # Rotate the posterior elements partway with the changing tangent.
    # Fade the pitch correction before the fixed sacrum and T12.
    z -= .11 * (1. - 2. * t) * (y - 11.) * _ramp(0., .9, 4. * t * (1. - t))
    y += 3. * t * (1. - t) * (_IN * (1. - t) + _OUT * t)


def prepare(r):
    """Match the controls and vertebral frames before leaving edit mode."""
    # Both connected ends remain fixed.
    control = r.edit["LowerBack"]
    control.bbone_curveinz -= .001 * _IN
    control.bbone_curveoutz -= .001 * _OUT
    for i in range(1, 6):
        bone = r.edit[f"L{i}"]
        points = np.array((bone.head, bone.tail)) * 1000.
        _lumbar(points)
        bone.head, bone.tail = points * .001


def _back(p):
    x, y, z = p.T
    medial = _ramp(55, 8, abs(x))
    # Let the deep surface follow the spinous tips up to the thoracolumbar
    # junction while retaining the sculpt's flanking erector ridges.
    base = 6. * _ramp(985, 1045, z) * _ramp(1100, 1050, z)
    upper = _ramp(1070, 1175, z) * _ramp(1260, 1175, z)
    y += medial * (base - 17.5 * upper)
    edge = np.minimum(5., .82 * abs(x)) * _ramp(30, 8, abs(x))
    x -= np.sign(x) * edge * _ramp(981, 1090, z) * _ramp(1290, 1210, z)


def _nape(p, name):
    x, y, z = p.T
    neck = _ramp(1410, 1515, z) * _ramp(1645, 1546, z)
    medial = _ramp(46, 7, abs(x))
    # The posterior neck bellies diverge toward the mastoids. Keep them
    # on either side of the laminae and span the midline with trapezius.
    if name == "Trapezius":
        y += 20. * medial * neck
        edge = 4.55 + 2. * _ramp(1500, 1450, z) + _ramp(1560, 1595, z)
        x -= np.sign(x) * np.minimum(edge, .99 * abs(x)) * _ramp(37, 8, abs(x)) * _ramp(1390, 1470, z)

        # Match the single rising arc of the Z-Anatomy nape. Recess the
        # suboccipital bulge and carry the upper fibres up the occiput.
        # Keep the lower cervical coverage and lateral shoulder unchanged.
        surface = _ramp(43., 16., abs(x)) * _ramp(65., 96., y)
        hollow = np.exp(-((z - 1551.) / 23.) ** 2) * _ramp(1505., 1537., z)
        insertion = np.maximum(0., (z - 1552.) / 38.) ** 3.5
        y += surface * (7.8 * insertion - 2.4 * hollow)
        z += surface * 6. * _ramp(1565., 1595., z)
    else:
        y += 11. * medial * neck


def _fit(mesh, func, *args):
    p = _array(mesh.vertices, "co", 3, np.float32).astype(float) * 1000.
    func(p, *args)
    mesh.vertices.foreach_set("co", (p * .001).astype(np.float32).ravel())
    mesh.update()


def apply(r, parts):
    """Reshape only the aligned surfaces, independently of topology."""
    for (index, _), obj in r.objects.items():
        if 49 <= index <= 58:
            _fit(obj.data, _lumbar)
    for obj in parts:
        name = obj["anatomy"]
        if name == "Latissimus dorsi":
            _fit(obj.data, _back)
        elif name in ("Trapezius", "Posterior neck", "Rhomboid"):
            _fit(obj.data, _nape, name)
