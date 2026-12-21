"""Bake muscle size controls in the neutral, 1750 mm ecorche coordinate system."""

import numpy as np

from . import muscles, surfaces
from .body import _ramp


# Taper on the shaft, independent of the length of the tendon beyond the joint.
# The four stations mark onset, full response, end of belly and tendon.
_SPAN = {
    "brachioradialis": (-.04, .12, .25, .57),
    "pronator_teres": (.01, .12, .28, .48),
    "anconeus": (-.09, -.02, .05, .15),
    "abductor_pollicis_longus": (.34, .44, .59, .76),
    "extensor_pollicis_brevis": (.52, .60, .68, .82),
    "extensor_pollicis_longus": (.45, .59, .71, .84),
    "extensor_indicis": (.69, .77, .84, .94),
    "brachialis": (.42, .61, .76, .96),
    "pectineus": (.01, .12, .22, .38),
    "adductor_longus": (.06, .22, .46, .77),
    "gracilis": (.10, .26, .51, .84),
    "tibialis_anterior": (.12, .28, .43, .66),
    "fibularis_longus": (.06, .20, .55, .81),
    "fibularis_brevis": (.56, .65, .76, .93),
    "extensor_digitorum_longus": (.10, .22, .52, .78),
    "extensor_hallucis_longus": (.51, .59, .68, .80),
}


def _window(t, a, b, c, d):
    return _ramp(a, b, t) * _ramp(d, c, t)


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.e-10)


def _shaft(p, start, end, radius, span):
    axis = np.subtract(end, start)
    t = np.sum((p - start) * axis, axis=1) / np.dot(axis, axis)
    ray = p - start - t[:, None] * axis
    depth = np.maximum(0., np.linalg.norm(ray, axis=1) - radius)
    a, b, c, d = span
    center = .5 * (b + c)
    gate = .3 * _window(t, a, b, c, d) + .7 * _window(t, a, center, center, d)
    return _unit(ray) * (.41 * depth[:, None]), gate


def _field(p, region, key):
    """Return outward displacement in mm and an independent attachment mask."""
    x, y, z = p.T
    zero = np.zeros_like(z)

    def outward(dx, dy, dz, amount, gate):
        direction = _unit(np.column_stack((dx, dy, dz)))
        return direction * np.asarray(amount).reshape(-1, 1), gate

    if region == "upper_arm":
        return _shaft(p, (175.4, 40.5, 1392.1), (256.5, 88.7, 1118.), 13.,
                      _SPAN.get(key, (.04, .36, .68, 1.)))
    if region == "forearm":
        return _shaft(p, (256.5, 88.7, 1118.), (305.4, -3.7, 882.8), 11.,
                      _SPAN.get(key, (-.02, .20, .39, .74)))
    if region in {"front_thigh", "inner_thigh", "hamstrings"}:
        ray, gate = _shaft(p, (87.6, 22., 883.2), (104., 57.6, 467.1), 16.,
                           _SPAN.get(key, (.05, .28, .67, .96)))
        # Limit medial expansion as the two thighs approach the sagittal plane.
        ray[:, 0] = np.maximum(ray[:, 0], -.55 * x)
        return ray, gate
    if region in {"calves", "shin"}:
        return _shaft(p, (104., 57.6, 467.1), (120.8, 83., 79.), 14.,
                      _SPAN.get(key, (.03, .23, .43, .82)))
    if key == "deltoid":
        center = (178., 48., 1370.)
        depth = np.maximum(np.linalg.norm(p - center, axis=1) - 39., 0.)
        gate = _ramp(1260., 1330., z) * _ramp(108., 174., x)
        return outward(x - 178., y - 48., .6 * (z - 1370.), .39 * depth, gate)
    if region == "hips":
        gate = _window(z, 739., 837., 910., 1012.) * _ramp(0., 56., x)
        depth = np.maximum(np.hypot(x - 72., y - 35.) - 42., 0.)
        scale = .12 if key == "tensor_fasciae_latae" else .31
        return outward(x - 72., y - 35., .4 * (z - 882.), scale * depth, gate)
    if region == "neck":
        ray, gate = _shaft(p, (0., 38., 1412.), (0., 23., 1590.), 23., (.02, .32, .69, .98))
        if key == "digastric":
            return outward(x, y - 19., zero - 45., 3., _window(z, 1529., 1543., 1560., 1605.))
        scale = .17 if key in {"omohyoid", "levator_scapulae"} else .44
        # Thin infrahyoids already touch the airway at the midline.
        if key in {"sternohyoid", "deep_infrahyoid", "omohyoid"}:
            gate *= .12 + .88 * _ramp(6., 28., x)
        return ray * scale, gate

    # Sheet muscles follow the torso surface. Taper the margins near the
    # sternum, midline, pelvic crest and insertions on the upper arm.
    if key == "pectoralis_major":
        gate = _window(z, 1204., 1260., 1355., 1440.) * _window(x, 2., 48., 127., 189.)
        depth = _ramp(-60., -122., y - .0024 * x ** 2)
        return outward(.38 * x, zero - 110., .17 * (z - 1320.), 23. * depth, gate)
    if key == "rectus_abdominis":
        gate = _window(z, 870., 1005., 1150., 1252.) * _window(x, 0., 17., 42., 77.)
        return outward(.18 * x, zero - 95., zero, 12., gate)
    if key in {"external_oblique", "serratus_anterior"}:
        gate = (_window(z, 890., 1000., 1140., 1270.) if key == "external_oblique"
                else _window(z, 1093., 1200., 1320., 1415.))
        return outward(.75 * x, y - 12., zero, 10. if key == "external_oblique" else 5., gate * _ramp(35., 102., x))
    if key == "latissimus_dorsi":
        gate = _window(z, 945., 1080., 1240., 1350.) * _window(x, 0., 65., 145., 191.)
        return outward(.65 * x, y, zero, 19., gate)
    if key == "trapezius":
        gate = _window(z, 1180., 1350., 1450., 1590.) * _window(x, 0., 35., 94., 180.)
        return outward(.32 * x, y, np.maximum(z - 1370., 0.), 16., gate)
    if region in {"back", "shoulders"}:
        gate = _window(x, 0., 65., 150., 200.) * _window(z, 1254., 1302., 1370., 1515.)
        return outward(.22 * x, y, zero, 8., gate)
    if region == "face":
        amount = {"temporalis": 5., "masseter": 7., "buccinator": 3.}.get(key, 1.8)
        lo, hi = z.min(), z.max()
        gate = _window(z, lo, .68 * lo + .32 * hi, .32 * lo + .68 * hi, hi)
        return outward(x, np.minimum(y, 0.), zero, amount, gate)
    if region == "hand":
        return outward(x - 316., .5 * (y + 13.), zero, 5., _window(z, 800., 834., 856., 883.))
    if region == "foot":
        return outward(x - 123., zero, .6 * z, 4., _window(y, -80., -20., 35., 92.) * _ramp(4., 22., z))
    raise ValueError(f"Missing muscle profile for {key}")


def _facing(mesh, p, direction):
    """Estimate the exposed side on the unposed surface, even on an older rig."""
    mesh.calc_loop_triangles()
    triangles = np.empty((len(mesh.loop_triangles), 3), np.int32)
    mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
    a, b, c = p[triangles.T]
    face = np.cross(b - a, c - a)
    normals = np.column_stack([np.bincount(triangles.ravel(), np.repeat(v, 3), minlength=len(p))
                               for v in face.T])
    facing = np.sum(_unit(normals) * _unit(direction), axis=1)
    weights = _ramp(-.55, .80, facing)
    # Diffuse through mesh edges, never across close but disconnected sheets.
    edges = np.empty((len(mesh.edges), 2), np.int32)
    mesh.edges.foreach_get("vertices", edges.ravel())
    i, j = edges.T
    count = np.maximum(np.bincount(edges.ravel(), minlength=len(p)), 1)
    for _ in range(5):
        neighbors = np.bincount(i, weights[j], minlength=len(p)) + np.bincount(j, weights[i], minlength=len(p))
        weights = .5 * (weights + neighbors / count)
    return weights


def _shapes(obj, key, basis):
    # Evaluate both sides in the same half-space and restore handedness
    # before computing normals. Unpaired face meshes span the midline.
    p = basis.astype(float) * 1000.
    local = p.copy()
    local[:, 0] = abs(p[:, 0])
    region = muscles.REGION_FOR[key]
    direction, gate = _field(local, region, key)
    direction[:, 0] *= np.sign(p[:, 0])
    outside = _facing(obj.data, p, direction)
    # Neighbours on a shaft share the radial field so the whole limb can
    # grow together. Sheets need more attenuation against underlying bone.
    inner = .94 if region in muscles.SHAFTS else .20
    thickness = gate * (inner + (1. - inner) * outside)
    belly = .46 * gate ** 2 * outside
    return [basis + .001 * direction * w[:, None] for w in (thickness, belly)]


def install(rig, targets):
    """Bake during export, or once on first use for a previously generated model."""
    from . import body, proportion, rest
    params = rig.get(proportion._APPLIED)
    warp = body.Body(params, rest.bind(rig.data)) if params and dict(params) != proportion.defaults() else None
    for obj, key in targets:
        basis = surfaces.original(obj.data)
        for name, points in zip(muscles.SHAPES, _shapes(obj, key, basis), strict=True):
            if obj.data.shape_keys and name in obj.data.shape_keys.key_blocks:
                continue
            shape = surfaces.add_key(obj, name, basis, points, warp)
            shape.slider_min = -1.
            shape.slider_max = 1.
            shape.value = 0.
