"""Elbow attachments and flexion folds in the rest frame of the ulna."""

import bmesh
import numpy as np

from attachments import _ramp
from skin_keys import drive, drive_length, key
from surfaces import _array
import skin_spans


# Reference length of the ulna, in millimetres.
_ULNA = 289.
_LATERAL = {"Brachioradialis", "Extensor carpi radialis longus"}


def _frame(bone, points):
    origin = np.asarray(bone.head_local) * 1000.
    return (points - origin) @ np.asarray(bone.matrix_local)[:3, :3]


def _bend(position, radius, low, high, degrees, ease=0.):
    # Use angle around the hinge, not distance down the arm. This gives a
    # wider transition on the compressed side than right against the joint.
    phase = np.clip((np.arctan2(position, radius) - low) / (high - low), 0., 1.)
    if ease:
        # Round the two transitions into rigid attachment, retaining
        # constant angular velocity in the middle of the bend.
        tip = np.minimum(phase, 1. - phase)
        fade = np.where(tip < ease, .5 * tip**2 / ease, tip - .5 * ease) / (1. - ease)
        phase = np.where(phase < .5, fade, 1. - fade)
    # Invert the normalized quaternion interpolation in Preserve Volume
    # skinning, to bound angular speed even at full flexion.
    half = np.deg2rad(degrees * .5)
    a = np.sin(half * phase)
    return a / (a + np.sin(half * (1. - phase)))


def helpers(rig):
    """Allow the oblique pronator belly to shorten as the radius turns."""
    ulna = rig.data.bones["Ulna.l"]

    def point(x, y, z):
        local = np.array([x, y, z]) * (ulna.length * 1000. / _ULNA)
        return np.asarray(ulna.head_local) * 1000. + np.asarray(ulna.matrix_local)[:3, :3] @ local

    skin_spans.install(
        rig, [("Pronator teres", "Humerus.", point(15, 2, -17), "Radius.", point(5, 143, 26))],
        reverse={"Pronator teres"},
    )


def _region(obj, p, rig):
    side = obj["side"].lower()
    sign = 1. if side == "l" else -1.
    bone = rig.data.bones["Ulna." + side]
    scale = bone.length * 1000. / _ULNA
    x, s, z = (_frame(bone, p) / scale).T
    return sign * x, s, z, bone, sign, scale


def prepare(obj, rig):
    """Add complete quad rings only where the lateral fibres have to fold."""
    if obj["anatomy"] not in _LATERAL:
        return
    p = _array(obj.data.vertices, "co", 3, np.float32) * 1000.
    _, s, *_ = _region(obj, p, rig)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    cuts = set()
    visited = set()
    for edge in bm.edges:
        a, b = (s[v.index] for v in edge.verts)
        if edge in visited or abs(a - b) <= 3.4 or abs((a + b) * .5 - 5.) >= 32.:
            continue
        ring = set()
        pending = [edge]
        while pending:
            current = pending.pop()
            if current in ring:
                continue
            ring.add(current)
            for face in current.link_faces:
                if len(face.edges) == 4:
                    pending.append(face.edges[(list(face.edges).index(current) + 2) % 4])
        visited.update(ring)
        # Skip strips which turn at a pole and run up the length of the arm.
        if max(abs(s[v.index]) for e in ring for v in e.verts) < 80.:
            cuts.update(ring)
    bmesh.ops.subdivide_edges(bm, edges=list(cuts), cuts=3, smooth=.42, use_grid_fill=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


# Residual excursion at the belly-tendon junction (mm), transverse gain
# and posterior travel (mm). Most elbow excursion is already in the fold.
# The radial wrist extensors contribute much less to flexion than the BR.
_BELLIES = {
    "Brachioradialis": (7., .30, 10.5),
    "Extensor carpi radialis longus": (3., .16, 4.),
    "Extensor carpi radialis brevis": (.7, .045, 0.),
    "Flexor carpi radialis": (1.3, .18, 0.),
    "Palmaris longus": (1., .13, 0.),
}


def _radial(bone, p, sections):
    s, grid, centers = sections
    center = np.column_stack([np.interp(s, grid, col) for col in centers.T])
    radial = _frame(bone, p) - center
    radial[:, 1] = 0.
    return radial


def _belly(name, p, bone, sections, scale, sign):
    """Build longitudinal glide and cross-section compensation in ulna space."""
    travel, gain, slide = _BELLIES[name]
    s, grid, centers = (values / scale for values in sections)
    radial = _radial(bone, p, sections) / scale
    if name in _LATERAL:
        # Bias expansion towards the visible surface, away from the radius.
        radial[:, 2] += 10.
        radial[:, 0] *= .34
    belly = _ramp(-23., 52., s) * _ramp(157., 89., s)
    swell = gain * belly[:, None] * radial

    # Follow the tensioned chord so the thin distal part stays straight.
    axis = (centers[-1] - centers[0]) / (grid[-1] - grid[0])
    draw = _ramp(30., 115., s) * _ramp(grid[-1], 115., s)
    pull = travel * draw[:, None] * axis
    release = _ramp(4., 55., s)
    clearance = sign * slide * release * _ramp(192., 65., s)
    return release, swell, pull, clearance


def _pronator(obj, rig, p, bone, sections):
    """Preserve belly volume as elbow flexion and radial rotation change the span."""
    s, grid, _ = sections
    radial = _radial(bone, p, sections)
    t = (s - grid[0]) / (grid[-1] - grid[0])
    belly = _ramp(0., .32, t) * _ramp(1., .72, t)
    delta = (.20 * belly[:, None] * radial) @ np.asarray(bone.matrix_local)[:3, :3].T
    span = "Span Pronator teres." + obj["side"].lower()
    drive_length(key(obj, "Pronator shortening", p + delta), rig, span,
                 "6*(1/sqrt(max(.72,length_ratio))-1)")


def correctives(obj, p, rig, weights, sections):
    """Fold the two runs across the moving bisector of the upper and lower arm."""
    name = obj["anatomy"]
    x, s, z, bone, sign, scale = _region(obj, p, rig)
    if name == "Pronator teres":
        _pronator(obj, rig, p, bone, sections)
        return
    if name in _BELLIES:
        release, swell, pull, clearance = _belly(name, p, bone, sections, scale, sign)
    humerus = rig.data.bones["Humerus." + obj["side"].lower()]
    # Account for the bend already present in the standing sculpture.
    q = _frame(bone, np.asarray(humerus.head_local) * 1000.)
    rest = .5 * np.arctan2(sign * q[0], -q[1])
    u = x * np.cos(rest) + s * np.sin(rest)
    v = s * np.cos(rest) - x * np.sin(rest)
    # u runs along the bisector. v changes sign where the two runs meet.
    distance = np.sqrt(v * v + 4.35**2)
    band = _ramp(80., 0., distance)
    distal = 1. - weights[humerus.name]
    for deg in (35, 70, 105, 140):
        half = .5 * np.deg2rad(deg)
        c, d = np.cos(half), np.sin(half)
        # Rotate each straight run by half the bend in opposite directions.
        # Limit shortening on the compressed side to keep the sections ordered.
        width = np.maximum(18., 1.30 * u * d / c)
        along = v * c - u * d * np.tanh(v / width)
        across = u * c + distance * d + (.72 * u + 3.) * d * d * band
        # Undo the Preserve Volume blend to store the correction in rest space.
        phase = 2. * np.arctan2(distal * d, 1. - distal + distal * c)
        angle = rest - half + phase
        dx = across * np.cos(angle) - along * np.sin(angle) - x
        ds = across * np.sin(angle) + along * np.cos(angle) - s
        dz = -d * band * _ramp(25., 65., z) * 13.
        if name in _BELLIES:
            # Stop the angular compression where the shaft takes over.
            dx *= 1. - release
            if name == "Brachioradialis":
                # Translate both faces together instead of crushing the belly.
                dz = -d * band * 5.85
                # Support the inner face until the two runs touch in deep flexion.
                pocket = _ramp(0., 24., s) * _ramp(66., 24., s) * _ramp(1., 24., x)
                dx += 6.5 * pocket * d * _ramp(.94, .78, d)
                dz += 3. * _ramp(0., 45., s) * _ramp(76., 45., s) * _ramp(7., 21., x) * d
            elif name == "Extensor carpi radialis longus":
                # Carry the ridge over the radial head into the shorter layer.
                crest = _ramp(-5., 30., s) * _ramp(91., 30., s)
                dz += d * 5. * crest
                dx -= d * 2.3 * crest
            elif name == "Extensor carpi radialis brevis":
                dz += d * 5. * _ramp(0., 31., s) * _ramp(127., 69., s)
                dx -= d * 2. * _ramp(-4., 30., s) * _ramp(76., 30., s)
        if name == "Extensor digitorum":
            # The two sides of this thin sheet must stay in phase.
            dx *= .78
            ds *= .78
        shift = np.column_stack((sign * dx, ds, dz)) * _ramp(124., 69., s)[:, None]
        if name in _BELLIES:
            shift += (d * d + .12 * d) * swell - np.sin(1.36 * half) * pull
            # Let the whole section move clear of the folded proximal end.
            shift[:, 0] -= d**5 * clearance
        offset = scale * shift @ np.asarray(bone.matrix_local)[:3, :3].T
        shape = key(obj, "Elbow " + str(deg), p + offset)
        drive(shape, rig, bone.name, "Z", f"max(0,1-abs({-sign / np.deg2rad(35):.7f}*angle-{deg // 35}))")
