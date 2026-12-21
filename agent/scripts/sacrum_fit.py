"""Separate the paired SI joint surfaces and refit the sacrococcygeal arc."""

import heapq

import bmesh
import bpy
import numpy as np

from surfaces import _components


# Seeds along the existing sculpted sacroiliac groove in aligned millimetres,
# from the superior notch down the posterior wall and back up anteriorly.
_GROOVE = np.array([
    (33, 74, 1008), (36, 88, 995), (45, 88, 980), (43, 86, 968),
    (43, 73, 964), (53, 54, 962), (64, 42, 967), (65, 44, 974),
    (57, 55, 988), (49, 60, 1000), (38, 60, 1009), (33, 66, 1008),
])


def _seam(bm, p, side):
    # Prefer concave edges so the rim follows the sculpture even with
    # different quad layouts. A straight plane would cut through the ala.
    anchors = _GROOVE * (side, 1., 1.)
    distance = np.linalg.norm(p[:, None] - anchors, axis=2)
    ids = distance.argmin(axis=0)
    near = distance.min(axis=1) < 16.
    links = [[] for _ in p]
    for edge in bm.edges:
        a, b = (v.index for v in edge.verts)
        if near[a] and near[b]:
            cost = edge.calc_length() * (.2 + np.exp(1.85 * edge.calc_face_angle_signed(0.)))
            links[a].append((b, cost))
            links[b].append((a, cost))

    seam = set()
    for origin, target in zip(ids, np.roll(ids, -1)):
        todo = [(0., origin, -1)]
        parent = {}
        while todo:
            distance, i, prev = heapq.heappop(todo)
            if i in parent:
                continue
            parent[i] = prev
            if i == target:
                break
            for j, cost in links[i]:
                if j not in parent:
                    heapq.heappush(todo, (distance + cost, j, i))
        while target != origin:
            prev = parent[target]
            seam.add(tuple(sorted((target, prev))))
            target = prev
    return seam


def _partition(mesh):
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        # The optional original triangle mesh has a pinched four-face
        # edge below the joint. The normal remesh has already repaired it.
        pinch = {v for e in bm.edges if len(e.link_faces) > 2 for v in e.verts}
        if pinch:
            bmesh.ops.delete(bm, geom=list(pinch), context="VERTS")
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=24)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.verts.index_update()
        bm.faces.index_update()
        p = np.array([v.co for v in bm.verts]) * 1000.
        seam = _seam(bm, p, 1) | _seam(bm, p, -1)
        links = [(e.link_faces[0].index, e.link_faces[1].index) for e in bm.edges
                 if tuple(sorted(v.index for v in e.verts)) not in seam]
        group = _components(len(bm.faces), np.array(links))
        if group.max() != 1:
            raise ValueError("Expected SI cuts to isolate the sacrum from the two joined hip bones")
        posterior = max(bm.verts, key=lambda v: v.co.y)
        sacrum = group == group[next(iter(posterior.link_faces)).index]
        faces = [[], []]
        boundary = {}
        for f in bm.faces:
            faces[int(sacrum[f.index])].append([v.index for v in f.verts])
            if sacrum[f.index]:
                for loop in f.loops:
                    if not sacrum[loop.link_loop_radial_next.face.index]:
                        boundary[loop.vert.index] = loop.link_loop_next.vert.index
    finally:
        bm.free()

    rings = []
    while boundary:
        ring = [next(iter(boundary))]
        while (i := boundary.pop(ring[-1])) != ring[0]:
            ring.append(i)
        rings.append(np.array(ring))
    if len(rings) != 2:
        raise ValueError("Expected two sacroiliac contact rims")
    return p, faces, rings


def _cap(p, ring):
    # Map the rim to a four-sided patch with corners near bends. An odd
    # perimeter requires a single triangle, placed halfway along a side.
    n = len(ring)
    path = p[ring]
    for _ in range(4):
        path = .47 * path + .265 * (np.roll(path, 1, axis=0) + np.roll(path, -1, axis=0))
    p[ring] = path
    tangent = path - np.roll(path, 5, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    score = 1. - (tangent * np.roll(tangent, -5, axis=0)).sum(axis=1)
    start = np.argmax(sum(np.roll(score, -round(n * t / 4)) for t in range(4)))
    ring = np.roll(ring, -start)
    w = (n + 1) // 4
    h = (n + 1) // 2 - w
    if n % 2:
        ring = np.insert(ring, w // 2, ring[w // 2])
    grid = np.arange((h + 1) * (w + 1)).reshape(h + 1, w + 1)
    rim = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    grid.flat[rim] = ring
    grid[1:-1, 1:-1] = len(p) + np.arange((h - 1) * (w - 1)).reshape(h - 1, w - 1)
    # Harmonic extension of the nonplanar boundary into the articular face.
    q = np.broadcast_to(path.mean(axis=0), (*grid.shape, 3)).copy()
    q.reshape(-1, 3)[rim] = p[ring]
    for _ in range(300):
        q[1:-1, 1:-1] = .25 * (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2])
    quads = np.column_stack((grid[:-1, :-1].ravel(), grid[:-1, 1:].ravel(),
                             grid[1:, 1:].ravel(), grid[1:, :-1].ravel()))
    return q[1:-1, 1:-1].reshape(-1, 3), [list(dict.fromkeys(f)) for f in quads]


def _ramp(a, b, t):
    u = np.clip((t - a) / (b - a), 0., 1.)
    return u * u * (3. - 2. * u)


def _contour(p):
    # Z-Anatomy aligned by the two hip bones puts the coccygeal apex
    # at z=859 mm and the most posterior sacral ridge at y=114 mm.
    # Use the same field across the joint, fading to zero at the disc
    # and sockets. Keep the lower foramina apart as the arc lengthens.
    x, y, z = p.T
    mask = _ramp(24., 87., y) * _ramp(873., 890., z) * _ramp(49., 18., abs(x))
    down = 32. * _ramp(999., 884., z) * mask
    forward = 20. * _ramp(1009., 948., z) * mask
    # Soften the high dorsal prominence separately from the lower
    # concavity. Preserve the thickness at the coccygeal transition.
    ridge = _ramp(1026., 982., z) * _ramp(940., 975., z)
    forward += 9. * ridge * _ramp(66., 110., y) * mask
    hollow = _ramp(975., 944., z) * _ramp(895., 924., z)
    forward -= 5. * hollow * _ramp(63., 99., y) * _ramp(120., 96., y) * mask
    spread = .19 * x * _ramp(46., 20., abs(x)) * _ramp(963., 925., z) * _ramp(65., 96., y)
    return p + np.column_stack((spread, -forward, -down))


def _surface(obj, p, faces, rings):
    # Round each lip across a narrow band, keeping the cap interiors and
    # all remote landmarks fixed.
    a = np.concatenate(faces)
    b = np.roll(a, -1)
    end = np.cumsum([len(f) for f in faces]) - 1
    b[end] = a[np.r_[0, end[:-1] + 1]]
    degree = np.bincount(a, minlength=len(p)).clip(1)
    blend = np.zeros(len(p))
    blend[np.concatenate(rings)] = 1.
    for _ in range(3):
        np.maximum.at(blend, a, .5 * blend[b])
    for _ in range(5):
        avg = np.zeros_like(p)
        np.add.at(avg, a, p[b])
        p += .50 * blend[:, None] * (avg / degree[:, None] - p)

    ids = np.unique(a)
    mapping = np.empty(len(p), int)
    mapping[ids] = np.arange(len(ids))
    mesh = bpy.data.meshes.new(obj.name)
    mesh.from_pydata((p[ids] * .001).tolist(), [], [mapping[f].tolist() for f in faces])
    mesh.shade_smooth()
    mesh.update()
    for mat in obj.data.materials:
        mesh.materials.append(mat)
    obj.data = mesh
    group = obj.vertex_groups.get("Pelvis") or obj.vertex_groups.new(name="Pelvis")
    group.add(list(range(len(ids))), 1., "REPLACE")


def apply(r):
    """Replace the aligned fused pelvis with two separately closed meshes."""
    pelvis = r.objects[138, None]
    p, faces, rings = _partition(pelvis.data)
    offsets = np.zeros_like(p)
    for ring in rings:
        interior, patch = _cap(p, ring)
        normal = np.array([np.sign(p[ring[0], 0]), .5, .25])
        offsets[ring] = .24 * normal
        offsets = np.vstack((offsets, np.broadcast_to(.24 * normal, interior.shape)))
        p = np.vstack((p, interior))
        faces[0].extend(patch)
        faces[1].extend(f[::-1] for f in patch)

    p = _contour(p)
    sacrum = pelvis.copy()
    pelvis.users_collection[0].objects.link(sacrum)
    pelvis.name = "Pelvis"
    sacrum.name = "Sacrum and coccyx"
    r.objects[138, "sacrum"] = sacrum
    _surface(pelvis, p + offsets, faces[0], rings)
    _surface(sacrum, p - offsets, faces[1], rings)
