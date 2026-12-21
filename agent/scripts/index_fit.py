"""Fit the two index extensor slips to the aligned finger, in millimetres."""

import numpy as np

from attachments import _islands, _preserve, _ramp
from extremities import _HAND
from surfaces import _array


def _sections(edges, levels):
    """Intersect edges with planes so quad density cannot bias a section."""
    a, b = edges.transpose(1, 0, 2)
    for z in levels:
        hit = (a[:, 2] < z) != (b[:, 2] < z)
        q = a[hit]
        step = b[hit] - q
        yield q[:, :2] + step[:, :2] * ((z - q[:, 2]) / step[:, 2])[:, None]


def _smooth(samples, sigma):
    # Bridge the small joint spaces and keep the tendon from following
    # individual facets of the condyles or pinching into a joint line.
    t = np.arange(len(samples))
    ok = np.isfinite(samples[:, 0])
    weights = np.exp(-.5 * ((t[:, None] - t[ok]) / sigma) ** 2)
    return (weights @ samples[ok]) / weights.sum(1)[:, None]


def _frame(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array(((c, s), (-s, c)))


def _fit(bones, slips, mirror):
    def points(mesh):
        return _array(mesh.vertices, "co", 3, np.float32) * (1000 * mirror)

    # In the rest pose the finger runs down Z. The phalanges are slightly
    # oblique to the wrist. Use depth toward the dorsum and width across it.
    tilt = np.deg2rad(14.)
    frame = _frame(tilt)
    levels = np.arange(654., 812.)
    edges = np.vstack([points(m)[_array(m.edges, "vertices", 2)] for m in bones])
    surface = []
    for section in _sections(edges, levels):
        if len(section):
            d, u = (section @ frame).T
            surface.append((d.max(), .5 * (u.min() + u.max())))
        else:
            surface.append((np.nan, np.nan))
    dorsal = _smooth(np.array(surface), 4.)

    # The original sculpt rolls the entire pair onto the radial wall.
    # Bring their cross sections around together, without exchanging sides.
    angle = tilt + np.deg2rad(10. + 15. * _ramp(786, 726, levels))
    paths = []
    for n, mesh in enumerate(slips):
        p = points(mesh)
        if n == 0:
            ids = min(_islands(mesh, p[:, 2] < 810.), key=lambda i: p[i, 1].mean())
        else:
            ids = np.flatnonzero(p[:, 2] < 810.)
        edges = _array(mesh.edges, "vertices", 2)
        subset = p[edges[np.isin(edges, ids).all(axis=1)]]
        samples = []
        for section, theta in zip(_sections(subset, levels), angle):
            if not len(section):
                samples.append((np.nan,) * 4)
                continue
            local = _frame(theta)
            xy = section @ local
            lo, hi = xy.min(0), xy.max(0)
            center = .5 * (lo + hi) @ local.T
            samples.append((*center, *(.5 * (hi - lo))))
        paths.append((mesh, p, ids, _smooth(np.array(samples), 3.)))

    for n, (mesh, p, ids, path) in enumerate(paths):
        x, y, z = p[ids].T

        def sample(col):
            return np.interp(z, levels, col)

        cx, cy, depth = (sample(c) for c in path.T[:3])
        theta = sample(angle)
        dx, dy = x - cx, y - cy
        d = dx * np.cos(theta) - dy * np.sin(theta)
        u = dx * np.sin(theta) + dy * np.cos(theta)
        # Taper into the dorsal surface of the distal phalanx. The source
        # digitorum extends past the tip of the aligned bone.
        tip = _ramp(692., 656., z)
        height = z + (9. if n == 0 else 5.) * tip
        scale = .68 - .06 * tip
        flank = .91 - .10 * tip
        # Use the other slip's half-width to center the pair as one ribbon.
        other = sample(paths[1 - n][-1][:, 3])
        d = np.interp(height, levels, dorsal[:, 0]) + (depth + d) * scale - .06
        d -= (.35 if n == 0 else .78) * _ramp(z.min() + 6., z.min(), z)
        u = np.interp(height, levels, dorsal[:, 1]) + (u + (1 - 2 * n) * other) * flank
        target = np.column_stack((np.column_stack((d, u)) @ frame.T, height))
        w = _ramp(810., 772., z)
        q = p[ids] + w[:, None] * (target - p[ids])
        # Bridge the hollow between carpus and knuckle, under the retinaculum.
        q[:, 0] += (1.5 if n == 0 else 1.2) * 4. * w * (1. - w)
        # The adaptive retopology can put a long, narrow quad across a
        # joint. Preserve its orientation and limit the resulting shear.
        result = p.copy()
        result[ids] = q
        result = _preserve(mesh, p, result)
        mesh.vertices.foreach_set("co", (result * (.001 * mirror)).astype(np.float32).ravel())
        mesh.update()


def apply(r, parts):
    """Run after the forearm attachment pass, on the final rest surfaces."""
    by_name = {(o["anatomy"], o["side"]): o.data for o in parts if o["role"] == "muscle"}
    for side, offset, sign in (("L", 0, 1.), ("R", 26, -1.)):
        bones = [r.objects[i - offset, None].data for i in _HAND[1]]
        slips = [by_name[name, side] for name in ("Extensor digitorum", "Extensor indicis")]
        _fit(bones, slips, np.array((sign, 1., 1.)))
