"""Dorsal tendon branches, ankle excursion and the two sides of the forefoot."""

import bmesh
import numpy as np

from attachments import _islands, _ramp
from skin_keys import drive, key, rotation
from skin_legs import _blend, instep
from skin_spans import install
from surfaces import _array


# Carry the long bellies to the ankle, keeping the split tendons free
# to glide individually across the metatarsals and toes.
_LONG = "Extensor digitorum longus"
_SHORT = "Extensor digitorum brevis"
_HALLUX = "Extensor hallucis longus"
_LINES = (
    (_LONG, "Tibia.", (133., 42., 404.), "Tarsus.", (122., 62., 78.)),
    (_HALLUX, "Tibia.", (126., 64., 264.), "Tarsus.", (111., 59., 78.)),
)
# Hinge half-width and maximum inward travel, in millimetres.
_HINGES = (("Proximal", 17., 2.), ("Middle", 10., 1.3), ("Distal", 7., .6))


def helpers(rig):
    install(rig, _LINES)


def prepare(obj, rig):
    """Give the unusually long, narrow quads rings near the hinges."""
    if obj["anatomy"] != _LONG:
        return
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    # A common section across all four slips keeps both sides of
    # each thin tendon in phase even when neighbouring toes oppose.
    direction = np.array((0., 1., .29))
    direction /= np.linalg.norm(direction)
    levels = _array(mesh.vertices, "co", 3, np.float32) @ direction * 1000.
    for h in np.r_[np.arange(-118., 0., 2.5), np.arange(0., 111., 4.)]:
        if np.min(abs(levels - h)) < .02:
            picks = h + np.linspace(-.2, .2, 21)
            h = picks[np.argmax(np.min(abs(picks[:, None] - levels), axis=1))]
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                               plane_co=.001 * h * direction, plane_no=direction, dist=1.e-7)
    bm.normal_update()
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bmesh.ops.join_triangles(bm, faces=[f for f in bm.faces if len(f.verts) == 3],
                             cmp_uvs=True, angle_face_threshold=.18, angle_shape_threshold=.98)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _station(p):
    return -p[:, 1] + .33 * (abs(p[:, 0]) - 135.)


def _split(name):
    # The long tendon has already separated at the midfoot. Starting
    # there keeps the full rotation falloff on the fifth slip.
    return 35. if name == _SHORT else -7.


def _branches(obj, p):
    """Isolate the free portions of the slips across the dorsum."""
    name = obj["anatomy"]
    if name in (_LONG, _SHORT):
        # An oblique section leaves room for the fifth hinge while
        # separating the broad shared origin of the short extensor.
        islands = _islands(obj.data, _station(p) > _split(name))
        islands.sort(key=lambda ids: abs(p[ids, 0].mean()))
        first = 1 if name == _SHORT else 2
        return zip(range(first, 6), islands, strict=True)
    return [(5 if name == "Lateral foot" else 1, np.arange(len(p)))]


def _chain(rig, side, digit, points):
    for level, width, drop in _HINGES:
        if level == "Middle" and digit == 1:
            continue
        joint = rig.data.bones[f"{level} foot {digit}" + side]
        m = np.asarray(joint.matrix_local)
        s = (points - 1000. * m[:3, 3]) @ m[:3, 1]
        yield joint, level, s, width, drop


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    name = obj["anatomy"]
    tarsus = "Tarsus" + side
    result = {tarsus: np.ones(len(p))}
    if name in (_LONG, _HALLUX):
        _, y, z = p.T
        transfer = _blend(50., -48., z - 80. + .51 * (y - 45.))
        belly = _ramp(410., 270., z) if name == _LONG else _ramp(265., 195., z)
        result[tarsus] = transfer
        result["Tibia" + side] = (1. - transfer) * (1. - belly)
        result["Span " + name + side] = (1. - transfer) * belly

    for digit, ids in _branches(obj, p):
        previous = tarsus
        for joint, level, s, width, _ in _chain(rig, side, digit, p[ids]):
            # Spread the metatarsal turn so the sliding tendon does not
            # kink where the rigid foot weight runs out.
            if level == "Proximal" and name in (_LONG, _SHORT, _HALLUX):
                turn = _ramp(max(-1.55 * width, s.min()), 1.55 * width, s)
            else:
                turn = _blend(-width, width, s)
            move = result[previous][ids] * turn
            result[joint.name] = np.zeros(len(p))
            result[joint.name][ids] = move
            result[previous][ids] -= move
            previous = joint.name
    return result


def _belly_pull(p, name):
    """Unit distal travel around the instep, falling to zero at the origin."""
    # Oblique stations follow the turn from the leg onto the foot.
    h = p[:, 1] + p[:, 2]
    end = {_LONG: 426., _HALLUX: 304., _SHORT: 101.}[name]
    peak = 17. if name == _SHORT else 181.
    levels = np.arange(-40., end + 40., 6.)
    w = np.exp(-.5 * ((levels[:, None] - h) / 18.) ** 2)
    center = (w @ p) / w.sum(1)[:, None]
    tangent = -np.gradient(center, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    axis = np.column_stack([np.interp(h, levels, col) for col in tangent.T])
    radial = p - np.column_stack([np.interp(h, levels, col) for col in center.T])
    radial -= np.sum(radial * axis, axis=1)[:, None] * axis
    # Thin the belly in proportion to the longitudinal strain (the
    # derivative of the travel ramp), preserving both attachments.
    t = np.clip((h - peak) / (end - peak), 0., 1.)
    strain = 6. * t * (1. - t) / (end - peak)
    return axis * _ramp(end, peak, h)[:, None] - .45 * strain[:, None] * radial


def _slip_pull(points, s):
    # Pull along the chord across the knuckle, straightening the dorsal
    # slip slightly while leaving its distal footprint on the phalanx.
    start = max(s.min() + 4., -45.)
    stop = min(s.max() - 4., 16.)
    a = points[abs(s - start) < 5.].mean(0)
    b = points[abs(s - stop) < 5.].mean(0)
    axis = (b - a) / np.linalg.norm(b - a)
    off = points - a
    off -= (off @ axis)[:, None] * axis
    return _ramp(.66 * s.max(), -35., s)[:, None] * (axis - .02 * off)


def _excursion(obj, p, rig, side):
    """Share the pull at the ankle, but let each digit glide independently."""
    name = obj["anatomy"]
    short = name == _SHORT
    split, free = _split(name), 52. if short else 35.
    branches = list(_branches(obj, p))
    fan = _ramp(split, free, _station(p))[:, None]
    shared = (1. - fan) * _belly_pull(p, name) / len(branches)
    for digit, ids in branches:
        points = p[ids]
        chain = list(_chain(rig, side, digit, points))
        pull = shared.copy()
        pull[ids] += fan[ids] * _slip_pull(points, chain[0][2])
        shape = key(obj, "Toe pull " + str(digit), p + (9. if short else 10.) * pull)
        shape.slider_min = -.7
        driver = shape.driver_add("value").driver
        # Approximate the change in path length by radius times angle
        # at each crossed joint. Leave part of this travel to skinning.
        terms = []
        for joint, level, s, _, _ in chain:
            frame = np.asarray(joint.matrix_local)
            arm = -(points[abs(s) < 4.] - frame[:3, 3] * 1000.) @ frame[:3, 2]
            var = level[0].lower()
            rotation(driver, rig, var, joint.parent.name, "X")
            terms.append(f"{arm.mean():.4f}*{var}")
            if short:
                break
        driver.expression = f"({'+'.join(terms)})*.042"


def _toes(obj, p, rig, side):
    # The dorsum is negative local Z. A positive X curl moves the
    # tendon away from the joint as its neighbouring sections rotate.
    # Share the inward glide across both layers, tapering to zero
    # before the distal attachment and the foot's common origin.
    for digit, ids in _branches(obj, p):
        for joint, level, s, width, drop in _chain(rig, side, digit, p[ids]):
            if level == "Proximal":
                depth = drop * (2.25 if digit == 5 else 1.65)
                shift = depth * _ramp(max(-26., s.min()), 0., s) * _ramp(38., 2., s)
            else:
                shift = drop * _ramp(-width, .21 * width, s) * _ramp(1.6 * width, .58 * width, s)
            if shift.max() < .2:
                continue
            points = p.copy()
            points[ids] += shift[:, None] * np.array(joint.matrix_local)[:3, 2]
            limit = 35. if level == "Proximal" else 45.
            drive(key(obj, "Glide " + joint.name, points), rig, joint.parent.name, "X",
                  f"max(0.,angle*{1. / np.deg2rad(limit):.8f})")
            if level == "Proximal":
                # At full extension the tendon lies on the inside of the
                # hinge. Bridge the small hollow above the metatarsal head.
                lift = _ramp(-width, 0., s) * _ramp(1.3 * width, 0., s)
                points = p.copy()
                points[ids] -= 2.9 * lift[:, None] * np.array(joint.matrix_local)[:3, 2]
                drive(key(obj, "Bridge " + joint.name, points), rig, joint.parent.name, "X",
                      "max(0.,-angle*1.27323954)")


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    if obj["anatomy"] in (_LONG, _HALLUX):
        instep(obj, p, rig, side)
    if obj["anatomy"] in (_LONG, _SHORT, _HALLUX):
        _toes(obj, p, rig, side)
        _excursion(obj, p, rig, side)
