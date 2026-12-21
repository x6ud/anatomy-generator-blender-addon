"""Precompute shoulder elevation targets in a mirrored 290 mm humerus frame."""

import numpy as np
from mathutils import Matrix

from attachments import _ramp
from skin_fit import diffuse, surface_normals
from surfaces import _array


# Angle in the mirrored humerus frame. Positive angles face anteriorly.
GROOVES = (
    ((-40, 47), (-20, 48), (0, 44), (20, 38), (40, 30), (60, 23), (80, 16), (100, 12), (112, 12)),
    ((-32, -18), (-16, -12), (0, -10), (24, -20), (40, -14), (64, -14), (80, -9), (96, -13), (112, -18)),
    ((-24, -89), (-16, -87), (0, -69), (16, -60), (40, -54), (64, -47), (88, -42), (104, -38), (128, -32)),
)


def relief(mesh, rest):
    """Keep the sculpt's signed groove depths separate from the broad arch."""
    smooth = diffuse(mesh, rest, 36)
    height = np.sum((rest - smooth) * surface_normals(mesh, smooth), axis=1, keepdims=True)
    # Remove slow curvature and thickness changes. Reapplying the entire
    # displacement would also restore the tangential compression folds.
    height -= diffuse(mesh, height, 72)
    u, v, w = rest.T
    outer = _ramp(28., 56., np.hypot(u, w)) * _ramp(57., 9., u)
    return height * outer[:, None]


# The first two points define the clavicular line. The third samples
# the mobile leading edge, followed by the acromion and scapular spine.
_ORIGIN = np.array([
    (9, -61, 19), (30, -60, 27), (18, -59, 32), (0, -46, -10),
    (49, -18, -32), (58, -22, -38), (72, -12, -32), (83, -8, -40), (95, -6, -30),
])
_INSERTION = np.array([(-26., 142., -7.), (-16., 144., -4.), (-18., 142., -17.)])

# Sculpt-specific guide points, in mm (medial, distal, anterior).
# Each row follows one material point. Forward elevation uses rest and
# 100 degrees. Abduction has an extra column at 155 degrees for the short
# side to slide around the acromion rather than invert at high elevation.
_FORWARD = np.array([
    # Acromial fibres
    ((-50, -25, -9), (-51, -39, -2)),
    ((-69, 42, 0), (-76, -33, 62)),
    ((-60, 97, -5), (-63, -36, 108)),
    # Clavicular fibres
    ((4, -16, 60), (0, -76, 46)),
    # Keep the crest above the underlying biceps as the deep wall follows it.
    ((-35, 45, 52), (-35, -78, 91)),
    ((-38, 89, 30), (-38, -61, 114)),
    # Posterior sheet and deep surface
    ((0, -5, -62), (6, 10, -51)),
    ((14, 60, -75), (15, 53, 7)),
    ((-2, 103, -69), (-5, 50, 82)),
    ((75, 60, -53), (70, 33, 3)),
    ((-26, 36, 14), (-25, -39, 48)),
    ((-12, 73, -38), (-10, 14, 69)),
], dtype=float)

_SIDE = np.array([
    # Outer arch
    ((-38, -37, -5), (-27, -76, -2), (20, -78, -4)),
    ((-59, 2, -7), (-67, -86, -8), (31, -105, -6)),
    ((-68, 55, 0), (-99, -73, 3), (11, -128, -3)),
    ((-58, 99, -3), (-120, -65, -4), (-16, -139, -7)),
    # Anterior and posterior borders
    ((2, 2, 62), (-32, -19, 66), (-15, -65, 65)),
    ((-40, 45, 53), (-75, -34, 63), (-34, -103, 65)),
    ((-40, 90, 30), (-106, -43, 40), (-46, -125, 42)),
    ((0, -5, -62), (-20, -21, -63), (24, -43, -64)),
    ((14, 60, -75), (-58, 7, -81), (-22, -52, -80)),
    ((-2, 103, -69), (-97, -6, -67), (-55, -86, -66)),
    ((75, 60, -53), (4, 30, -50), (30, 10, -50)),
    # Clavicular transition and deep surface
    ((-26, -25, 40), (-25, -68, 48), (20, -85, 49)),
    ((-24, 55, 45), (-76, -24, 49), (-57, -91, 56)),
    ((12, 13, 55), (-36, -14, 59), (-32, -58, 56)),
    ((-26, 36, 14), (-53, -35, 14), (-18, -74, 21)),
    ((-12, 73, -38), (-84, -29, -39), (-53, -81, -21)),
], dtype=float)


def _rotate(points, degrees, forward):
    axis = 2 if forward else 0
    angle = np.deg2rad(degrees if forward else -degrees)
    s, c = np.sin(angle), np.cos(angle)
    out = points.copy()
    out[:, axis] = c * points[:, axis] + s * points[:, 1]
    out[:, 1] = c * points[:, 1] - s * points[:, axis]
    return out


def _landmarks(degrees, forward, straighten=False):
    paths = _FORWARD if forward else _SIDE
    rest, raised = paths[:, 0], paths[:, 1]
    # Interpolate in a moving frame to keep the muscle off the chord
    # through the humeral head. The insertion follows the full rotation.
    extra = degrees - 100.
    if extra <= 0.:
        f = degrees / 100.
        points = ((1. - f) * _rotate(rest, .55 * degrees, forward)
                  + f * _rotate(raised, .55 * extra, forward))
    elif forward:
        follow = np.clip((np.linalg.norm(raised, axis=1) - 20.) / 125., .12, .995)
        follow[3] = .28  # Keep the clavicular end on the anterior face.
        points = _rotate(raised, extra * follow, True)
    else:
        f = extra / 55.
        points = ((1. - f) * _rotate(raised, .42 * extra, False)
                  + f * _rotate(paths[:, 2], .42 * (extra - 55.), False))
    if straighten and extra > 0.:
        # As the insertion passes overhead, shorten the path over the back
        # of the socket. Move both sides of the sheet with the distal fibres.
        pull = _ramp(0., 80., extra)
        points[7:10] += pull * np.array([(-3., -22., -22.), (-3., -17., -19.), (-2., -16., -14.)])
        points[11] += pull * np.array([1., -15., -18.])
        # Redirect some of the compression laterally over the shoulder.
        points[:3, 0] -= pull * np.array([4., 14., 8.])
    # Let the anterior edge follow the arch during fitting. The full
    # rotation shared with the pectoral sheet follows after skinning.
    anchors = _ORIGIN.astype(float)
    axis = anchors[1] - anchors[0]
    rotation = Matrix.Rotation(.10 * _ramp(0., 125., degrees), 3, axis)
    anchors[2] = anchors[0] + np.asarray(rotation) @ (anchors[2] - anchors[0])
    return np.vstack((anchors, points, _rotate(_INSERTION, degrees, forward)))


def _basis(p, centers):
    # Multiquadric radial basis with an affine tail. The 30 mm radius
    # spreads motion through both sides of the same thin muscle sheet.
    r2 = sum((p[:, i, None] - centers[:, i]) ** 2 for i in range(3))
    return np.column_stack((np.sqrt(r2 + 30. ** 2), p, np.ones(len(p))))


def _relax_rim(mesh, rest, points):
    # Relax only the compressed border between anterior and middle heads.
    edges = _array(mesh.edges, "vertices", 2)
    i, j = np.vstack((edges, edges[:, ::-1])).T
    count = np.bincount(i)
    radius2 = np.sum((rest - (-21., -18., 28.)) ** 2, axis=1)
    amount = .56 * np.exp(-radius2 / 42. ** 2)[:, None]
    for _ in range(20):
        mean = np.column_stack([np.bincount(i, col[j]) / count for col in points.T])
        points += amount * (mean - points)


def _advect(rest, frames):
    """Fit incremental displacements so a rotating edge does not cut across the socket."""
    p = rest.copy()
    a = next(frames)
    for b in frames:
        basis = _basis(a, a)
        constraints = np.column_stack((basis[:, -4:].T, np.zeros((4, 4))))
        coefficients = np.linalg.solve(np.vstack((basis, constraints)), np.vstack((b - a, np.zeros((4, 3)))))
        p += _basis(p, a) @ coefficients
        a = b
    return p


def _transport(rest, degrees, forward, straighten=False):
    return _advect(rest, (_landmarks(a, forward, straighten) for a in np.linspace(0., degrees, 13)))


def rear_glide(rest, posed, rotation):
    """Unfold the compressed scapular sheet during combined extension and roll."""
    guides = _FORWARD[:, 0]
    samples = [np.argsort(np.linalg.norm(rest - p, axis=1))[:6] for p in guides]
    goal = posed[samples].mean(axis=1)
    axis, angle = Matrix(rotation).to_quaternion().to_axis_angle()

    def frame(t):
        shaft = np.asarray(Matrix.Rotation(angle * t, 3, axis))
        return np.vstack((_ORIGIN, guides + t * (goal - guides), _INSERTION @ shaft.T))

    target = _advect(rest, (frame(t) for t in np.linspace(0., 1., 9)))
    return _ramp(65., -12., rest[:, 2])[:, None] * (target - posed)


def fit(mesh, rest, degrees, forward):
    """Transport the whole shell in small steps. Runs only during binding."""
    p = _transport(rest, degrees, forward)
    if forward and degrees > 100:
        # The axial correction belongs to the posterior sheet only. Its
        # extrapolation across the front compresses the clavicular lip.
        _, v, w = rest.T
        rear = _ramp(23., -46., w) * _ramp(133., 85., v)
        p += rear[:, None] * (_transport(rest, degrees, forward, True) - p)
    if not forward:
        _relax_rim(mesh, rest, p)
    return p


def spread(mesh, rest, weight):
    """Round the shoulder-to-shaft transfer across the acromial fibres."""
    u, v, w = rest.T
    free = _ramp(-46., -4., v - .54 * u) * _ramp(143., 106., v)
    free *= _ramp(43., -26., u - .28 * v) * _ramp(54., 16., w)
    mean = diffuse(mesh, weight[:, None], 36)[:, 0]
    return weight + .6 * free * (mean - weight)


def _recover_volume(mesh, rest, posed, growth):
    """Estimate the thickness loss from the closed shell's volume derivative."""
    triangles = _array(mesh.loop_triangles, "vertices", 3)

    def volume(points):
        a, b, c = points[triangles].transpose(1, 0, 2)
        return abs(np.einsum("ij,ij->", a, np.cross(b, c)))

    current = volume(posed)
    gain = volume(posed + growth) - current
    if gain > 0.:
        posed += np.clip((volume(rest) - current) / gain, 0., 4.8) * growth
    return posed


def relax(mesh, rest, points, degrees, detail, forward):
    """Relax the compressed outer cap in its posed frame and restore thickness."""
    u, v, w = rest.T
    free = _ramp(-46., -4., v - .54 * u) * _ramp(139., 106., v)
    free *= .33 + .67 * _ramp(43., -26., u - .28 * v)
    smooth = diffuse(mesh, points, 90)
    normal = surface_normals(mesh, smooth)
    smooth += (4. + detail) * normal
    # Leave the concave inner wall in contact with the humeral head.
    free *= .2 + .8 * _ramp(15., 47., np.hypot(u, w))
    # Leave the medial edge to the shared chest contact pass.
    free *= 1. - _ramp(-48., -8., u) * _ramp(72., 32., v) * _ramp(15., 43., w)
    if not forward:
        # At the outer end of the clavicle the short side can crease
        # against the acromion. Spread the turn over the anterior wall.
        collar = _ramp(-34., 12., w) * _ramp(37., 3., u) * _ramp(-64., -37., u) * _ramp(20., -34., v)
        smooth += (_ramp(43., 150., degrees) * collar)[:, None] * (4., -7., 2.)
        free = np.maximum(free, .97 * collar * _ramp(34., 105., degrees))
    amount = free * _ramp(0., 74., degrees)
    posed = points + amount[:, None] * (smooth - points)
    if forward and degrees > 100:
        # Thicken the outer cap, leaving the inner wall and the chest seam alone.
        outer = _ramp(29., 59., np.hypot(u, w)) * _ramp(54., 0., w)
        outer *= _ramp(107., 61., v)
        posed = _recover_volume(mesh, rest, posed, (amount * outer)[:, None] * normal)
    return posed
