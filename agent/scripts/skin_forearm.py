"""Continuous forearm twist, joint folds and separate distal tendon branches."""

import bmesh
import numpy as np

import skin_anconeus
import skin_elbow
import skin_excursion
import skin_thumb
import skin_wrist
from attachments import _islands, _ramp
from skin_elbow import _ULNA, _bend, _frame
from skin_keys import drive, key
from surfaces import _array


# Linear dimensions below use nominal local bone lengths in millimetres.
_PALM = 57.
TENDONS = {"Extensor digitorum", "Extensor indicis", "Extensor pollicis longus",
           "Extensor pollicis brevis"}
# Half-widths in mm on the reference hand, from knuckle to fingertip.
_WINDOWS = {"Proximal": 15., "Middle": 12., "Distal": 10.5}


def _window(palm, bone):
    return _WINDOWS[bone.name.split()[0]] * palm.length / .052


def _wrap(obj, rig, bone, palm, p, weight, sign):
    """Project the outside of a flexed tendon onto the hinge and its tangents."""
    # Preserve Volume turns each sample about the hinge, leaving the point
    # at its original distance from the joint centre. Away from the apex
    # this lifts it off the shaft. Compute the excess radius at 90 degrees
    # and remove it in rest space before skinning.
    width = _window(palm, bone)
    ids = np.flatnonzero(weight > 0.)
    local = _frame(bone, p[ids])
    r, s = -sign * local[:, 0], local[:, 1]
    fade = _ramp(-width, width, s)
    angle = np.pi / 2
    phase = 2 * np.arctan2(fade * np.sin(angle / 2), 1 - fade + fade * np.cos(angle / 2))
    polar = np.arctan2(abs(s), r)
    sweep = np.where(s < 0., phase, angle - phase)
    tangent = np.maximum(0., polar - sweep)
    valid = (r > 1.) & (fade > 0.) & (fade < 1.)
    if not valid.any():
        return
    delta = np.zeros_like(p)
    scale = np.cos(polar[valid]) / np.cos(tangent[valid]) - 1.
    delta[ids[valid]] = (local[valid, :2] * scale[:, None]) @ np.asarray(bone.matrix_local)[:3, :2].T
    _shape(obj, rig, "Wrap " + bone.name, p + .96 * delta,
           bone.parent, "Z", f"min(1,max(0,{-sign}*angle*.63661977))")


def _finger(result, bones, side, p, ids, digit, share, tendon=False):
    """Transfer palm weight down a single metacarpal and phalanx chain."""
    levels = ["Proximal", "Distal"] if digit == 1 else ["Proximal", "Middle", "Distal"]
    chain = [f"{s} hand {digit}." + side for s in levels]
    previous = "Palm." + side
    if digit == 1:
        chain.insert(0, "Metacarpal 1." + side)
    for name in chain:
        bone = bones[name]
        width = .59 * bone.length * 1000.
        if tendon and not name.startswith("Metacarpal"):
            width = _window(bones["Palm." + side], bone)
        fade = _ramp(-width, width, _frame(bone, p[ids])[:, 1])
        gain = share * result[previous][ids] * fade
        result[previous][ids] -= gain
        result[name] = np.zeros(len(p))
        result[name][ids] = gain
        previous = name
        share = 1.


def helpers(rig):
    skin_elbow.helpers(rig)
    skin_wrist.helpers(rig)
    skin_anconeus.helpers(rig)
    skin_thumb.helpers(rig)


def weights(obj, p, rig):
    name = obj["anatomy"]
    if name in skin_thumb.THENAR:
        return skin_thumb.weights(obj, p, rig)
    side = obj["side"].lower()
    sign = 1. if side == "l" else -1.
    bones = rig.data.bones
    ulna, palm = bones["Ulna." + side], bones["Palm." + side]
    scale = ulna.length * 1000. / _ULNA
    x, s, z = (_frame(ulna, p) / scale).T
    x = sign * x
    u, v, w = (_frame(palm, p) / (palm.length * 1000. / _PALM)).T
    u = sign * u

    if name == "Anconeus":
        return skin_anconeus.weights(obj, p, rig)
    if name == "Pronator teres":
        mix = _ramp(6., 137., s)
        return {"Span Pronator teres." + side: 1. - mix, "Span Reverse Pronator teres." + side: mix}

    # A deviated hand also compresses the side of the wrist. Spread
    # rotation over more of the far edge without reaching the knuckles.
    radius = np.clip(abs(u) + .36 * abs(w) + 1., 19., 36.)
    wrist = _bend(v + 3., radius, -1.17, .95, 85., ease=.11)
    if name == "Brachioradialis":
        wrist[:] = 0.
    elbow = _ramp(-28., 36., s)
    radial = _ramp(-23., 30., x + .45 * z)
    twist = np.clip((s - 42. + 21. * radial) / (225. - 16. * radial), 0., 1.)
    result = {
        "Humerus." + side: 1. - elbow,
        ulna.name: elbow * (1. - twist),
        "Radius." + side: elbow * twist * (1. - wrist),
        palm.name: elbow * twist * wrist,
    }
    if skin_wrist.follows(obj):
        skin_wrist.adjust(obj, p, rig, result)

    if name == "Extensor digitorum":
        # Cut a mask across the metacarpals, where all four paths are
        # disconnected. Their order across the palm identifies each finger.
        branches = sorted(_islands(obj.data, v > 36.), key=lambda ids: -w[ids].mean())
        for digit, ids in zip(range(2, 6), branches, strict=True):
            _finger(result, bones, side, p, ids, digit, 1., tendon=True)
    elif name == "Extensor indicis":
        _finger(result, bones, side, p, np.arange(len(p)), 2, 1., tendon=True)
    elif "pollicis" in name:
        _finger(result, bones, side, p, np.arange(len(p)), 1, 1., tendon=name in TENDONS)
    elif name == "Hypothenar group":
        _finger(result, bones, side, p, np.arange(len(p)), 5, .45)
    return result


def prepare(obj, rig):
    """Keep both sides of the thin tendon in phase around finger joints."""
    skin_elbow.prepare(obj, rig)
    if obj["anatomy"] != "Extensor digitorum":
        return

    bone = rig.data.bones["Palm." + obj["side"].lower()]
    forward = bone.matrix_local.col[1].xyz
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    # Plane cuts across the whole tendon preserve even sub-millimetre
    # layers better than bisecting the long edges separately.
    # Include the full distal glide zone. Long faces there would fold
    # under the combined pull of pronation, wrist flexion and a fist.
    sections = np.r_[np.arange(-282., -218., 2.5), np.arange(-135., 24., 3.),
                     np.arange(59., 185., 1.5)]
    heights = _frame(bone, _array(mesh.vertices, "co", 3, np.float32) * 1000.)[:, 1]
    for distance in sections:
        # Avoid cutting just beside an existing vertex and leaving slivers.
        level = bone.length * distance * 1000. / _PALM
        if np.min(abs(heights - level)) < .02:
            options = level + np.linspace(-.15, .15, 31)
            level = options[np.argmax(np.min(abs(options[:, None] - heights), axis=1))]
        plane = bone.head_local + forward * (level * .001)
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
                               plane_co=plane, plane_no=forward, dist=1.e-7)
    # Keep existing quads and pair compatible triangles without crossing UV seams.
    bm.normal_update()
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bmesh.ops.join_triangles(bm, faces=[f for f in bm.faces if len(f.verts) == 3],
                             cmp_uvs=True, angle_face_threshold=.18, angle_shape_threshold=.98)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def _shape(obj, rig, name, points, bone, axis, expression):
    drive(key(obj, name, points), rig, bone.name, axis, expression)


def _wrist(obj, p, rig, palm, local, sign):
    """Keep taut tendons on the outside of the carpus through wrist flexion."""
    # The shaft ends proximal to the hand pivot. As the wrist turns, DQ
    # skinning sweeps the proximal tendon out past the end of the radius.
    # Flatten this ridge on the loaded side, sharing the displacement
    # between all the tendons, the retinaculum and the thenar margins.
    scale = palm.length / .052
    u, v, w = (local / scale).T
    u = sign * u
    band = _ramp(-49., -14., v) * _ramp(3., -10., v)
    palmar = _ramp(-64., -16., v) * _ramp(12., -12., v)
    if max(band.max(), palmar.max()) < .01:
        return
    frame = np.asarray(palm.matrix_local)[:3, :3]
    for label, axis, r, direction, maximum, sweep, support in (
            ("Palm flexion", "Z", -u, -sign, 7.0, 85., band),
            ("Wrist extension", "Z", u, sign, 6.1, 85., palmar),
            ("Radial deviation", "X", -w, 1, 2.6, 30., band),
            ("Ulnar deviation", "X", w, -1, 2.0, 20., band)):
        inward = -direction * frame[:, 0] if axis == "Z" else direction * frame[:, 2]
        factor = .41 if axis == "Z" else .085
        shift = np.clip(r * factor, 0., maximum) * support * scale
        if shift.max() > .1:
            _shape(obj, rig, label, p + shift[:, None] * inward, palm, axis,
                   f"min(1,max(0,{direction/np.deg2rad(sweep):.8f}*angle))")


def correctives(obj, p, rig, weights):
    """Follow finger hinges, shaft rotation and the lateral elbow fold."""
    if obj["anatomy"] in skin_thumb.THENAR:
        skin_thumb.correctives(obj, p, rig, weights)
        return
    if obj["anatomy"] == "Anconeus":
        skin_anconeus.correctives(obj, p, rig, weights)
        return
    side = obj["side"].lower()
    sign = 1. if side == "l" else -1.
    palm = rig.data.bones["Palm." + side]
    local = _frame(palm, p)
    if obj["anatomy"] != "Brachioradialis":
        _wrist(obj, p, rig, palm, local, sign)
    if obj["anatomy"] in TENDONS:
        for name, weight in weights.items():
            if " hand " in name:
                _wrap(obj, rig, rig.data.bones[name], palm, p, weight, sign)
    bone = rig.data.bones["Ulna." + side]
    s = _frame(bone, p)[:, 1]
    if obj["subtool"] in (8, 9):
        skin_excursion.install(obj, p, rig, bone, palm, local, s)
    if skin_wrist.follows(obj) or obj["anatomy"] == "Pronator teres":
        sections = skin_wrist.path(obj, p, bone)
        skin_wrist.correctives(obj, p, rig, sections)
        if obj["subtool"] == 8:
            skin_elbow.correctives(obj, p, rig, weights, sections)
