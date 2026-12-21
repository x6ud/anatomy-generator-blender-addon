"""Remesh complete source islands, retaining both connected costal arches."""

import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from surfaces import BUILDER, _array, _components


ENGINE = os.environ.get("QUAD_REMESHER") or shutil.which("xremesh")
CACHE = BUILDER / "output" / "retopo"


def _geometry(mesh):
    return (_array(mesh.vertices, "co", 3, np.float32),
            _array(mesh.loops, "vertex_index"),
            _array(mesh.polygons, "loop_start"))


def _key(obj, kind, count, adaptive):
    digest = hashlib.sha256()
    digest.update(f"1.3 {count} {adaptive} exact".encode())
    for data in _geometry(obj.data):
        digest.update(data)
    if kind == "skeleton":
        prefix = "bone_%03d" % obj["source_island"]
    else:
        prefix = "muscle_%02d_%02d" % (obj["subtool"], obj["island"])
    return prefix + "_" + digest.hexdigest()[:24]


# One side of these pairs had a usable quad layout in the first pass.
# Use that layout on both sides, regardless of which caches are installed.
MIRRORS = {
    86: 112, 91: 117, 95: 121, 111: 137, 116: 90, 134: 108, 135: 109,
    # The right wrist band folded through itself in the field solve.
    (1, 20): (1, 19), (6, 1): (6, 0), (9, 8): (9, 9), (9, 11): (9, 10),
    (11, 1): (11, 0), (13, 5): (13, 4), (15, 2): (15, 3),
}


def _part(obj):
    return obj.get("source_island", (obj.get("subtool"), obj.get("island")))


def _settings(obj):
    faces = len(obj.data.polygons)
    part = _part(obj)
    # Small joints and thin tendons need surface-adaptive patches. Keep
    # the initial Quad Remesher profiles unchanged for reusable caches.
    if part in {37, 138}:
        return (2940 if part == 37 else round(faces * .98)), "flow"
    if obj.get("role") == "detail" or part in {50, 52, 53, 55, 58, *range(64, 69), *range(72, 77)}:
        return round(faces * (1.25 if faces < 1000 else .98)), "flow"
    if (obj.get("role") == "support" or part in {
            63, 69, 70, 71, 77, 78, 101, 107, 127, 133, 151, 156,
            (7, 2), (7, 3), (8, 4), (8, 5), (11, 8), (11, 9), (12, 2), (12, 3), (15, 0), (15, 1)}
            or (isinstance(part, int) and part >= 161 and part not in {
                161, 165, 168, 172, 176, 183, 187, 190, 194, 198})):
        return faces, "patches"
    if part in {26, (8, 17), (8, 20), (12, 4), (15, 4), (15, 5), (15, 8),
                (15, 9), (15, 10), (15, 11)}:
        return round(.55 * faces), 55
    if part in {35, 89, 90, 93, 99, 104, 108, 112, 113, 117, 121, 130, 136, 137,
                152, 153, 157, 158, 161, 168, 172, 176, 183, 190, 194,
                (3, 17), (4, 3), (15, 3)}:
        return round(.91 * faces), 55
    return max(150, round(.75 * faces)), 75


def _export(obj, base):
    # The published rig may be posed. Export a fresh object without any
    # armature transform, materials or texture paths.
    mesh = obj.data.copy()
    mesh.materials.clear()
    copy = bpy.data.objects.new("Surface", mesh)
    ctx = bpy.context
    ctx.scene.collection.objects.link(copy)
    try:
        ctx.view_layer.objects.active = copy
        copy.select_set(True)
        ctx.view_layer.update()
        with contextlib.redirect_stdout(io.StringIO()):
            bpy.ops.export_scene.fbx(filepath=str(base / "input.fbx"), use_selection=True,
                                     object_types={"MESH"}, bake_anim=False)
    finally:
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _run(base, count, adaptive):
    # Keep all Blender access on the main thread. Only external file jobs
    # are concurrent. Each job has its own progress channel.
    config = base / "settings.txt"
    config.write_text(
        'HostApp=Blender\n'
        f'FileIn="{base.as_posix()}/input.fbx"\n'
        f'FileOut="{base.as_posix()}/result.fbx"\n'
        f'ProgressFile="{base.as_posix()}/progress.txt"\n'
        f'TargetQuadCount={count}\n'
        f'CurvatureAdaptivness={adaptive}\n'
        'ExactQuadCount=1\n'
        'UseVertexColorMap=False\n'
        'UseMaterialIds=0\n'
        'UseIndexedNormals=0\n'
        'AutoDetectHardEdges=0\n', encoding="utf-8")
    subprocess.run([ENGINE, "-s", config.as_posix()], check=True, timeout=300)


def _read(base):
    path = base / "result.fbx"
    if not path.is_file():
        return None
    before = set(bpy.data.objects)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            bpy.ops.import_scene.fbx(filepath=str(path), use_anim=False, use_image_search=False)
        created = list(set(bpy.data.objects) - before)
        if len(created) == 1 and created[0].type == "MESH":
            obj = created[0]
            obj.data.transform(obj.matrix_world)
            return _geometry(obj.data)
    finally:
        for obj in set(bpy.data.objects) - before:
            mesh = obj.data if obj.type == "MESH" else None
            bpy.data.objects.remove(obj, do_unlink=True)
            if mesh and not mesh.users:
                bpy.data.meshes.remove(mesh)


def _candidates(missing, temp):
    workers = min(4, 1 + (os.cpu_count() or 1) // 6)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for i, (obj, key, settings) in enumerate(missing):
            base = temp / str(i)
            base.mkdir()
            _export(obj, base)
            task = pool.submit(_run, base, *settings)
            futures[task] = obj, key, base
        for future in as_completed(futures):
            obj, key, base = futures[future]
            try:
                future.result()
                result = _read(base)
            except (subprocess.SubprocessError, RuntimeError) as exc:
                print(f"Quad Remesher failed for {obj.name}: {exc}")
                result = None
            yield obj, key, result


def _triangles(geometry):
    _, loops, start = geometry
    size = np.diff(np.append(start, len(loops)))
    triangles = []
    for step in range(1, int(size.max()) - 1):
        k = start[size > step + 1]
        triangles.append(np.column_stack((k, k + step, k + step + 1)))
    return np.concatenate(triangles)


def _topology(geometry):
    pts, loops, start = geometry
    end = np.roll(loops, -1)
    end[np.roll(start, -1) - 1] = loops[start]
    edges = np.column_stack((loops, end))
    ordered = loops.astype(np.int64) * len(pts) + end
    reverse = end.astype(np.int64) * len(pts) + loops
    if not np.array_equal(np.sort(ordered), np.sort(reverse)):
        return None
    if len(np.unique(ordered)) != len(ordered) or _components(len(pts), edges).max() > 0:
        return None
    return len(pts) - len(loops) // 2 + len(start)


def _measure(points, triangles):
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    volume = np.sum((a - points.mean(axis=0)) * normals) / 6.
    area = np.linalg.norm(normals, axis=1).sum() / 2.
    return volume, area, normals


def _project(source, dest):
    # Project to the original shell. The normal compensation recovers the
    # small volume lost between vertices as rounded sections become chords.
    src, _, _ = source
    original = src.astype(np.float64)
    points = dest[0].astype(np.float64)
    src_tris = source[1][_triangles(source)]
    tris = dest[1][_triangles(dest)]
    ref_vol, ref_area, _ = _measure(original, src_tris)
    tree = BVHTree.FromPolygons(original.tolist(), src_tris.tolist(), all_triangles=True)
    nearest = [tree.find_nearest(v) for v in points]
    positions = np.array([hit[0] for hit in nearest])
    base_vol, _, normals = _measure(points, tris)
    edge = np.full(len(points), np.inf)
    length = np.linalg.norm(points[tris] - points[np.roll(tris, 1, 1)], axis=2)
    for ids in (tris, np.roll(tris, 1, 1)):
        np.minimum.at(edge, ids, length)
    shift = positions - points
    distance = np.linalg.norm(shift, axis=1)
    points += shift * np.minimum(1., .36 * edge / np.maximum(distance, 1.e-12))[:, None]
    volume, area, n = _measure(points, tris)
    normal = np.zeros_like(points)
    np.add.at(normal, tris, n[:, None])
    normal /= np.maximum(1.e-12, np.linalg.norm(normal, axis=1))[:, None]
    amount = np.clip((ref_vol - volume) / area, -.06 * edge, .06 * edge)
    points += normal * amount[:, None]
    for attempt in range(4):
        volume, area, final = _measure(points, tris)
        flipped = (normals * final).sum(axis=1) <= 0.
        if not flipped.any() or attempt == 3:
            break
        ids = np.unique(tris[flipped])
        points[ids] = dest[0][ids]
    # Test in both directions to reject lost tips and disconnected slivers.
    revised = BVHTree.FromPolygons(points.tolist(), tris.tolist(), all_triangles=True)
    errors = np.array([revised.find_nearest(v)[3] for v in original])
    stats = dict(volume=float(volume / ref_vol), area=float(area / ref_area),
                 raw_volume=float(base_vol / ref_vol),
                 furthest=float(max(errors.max(), np.max(np.linalg.norm(points - positions, axis=1)))),
                 p99=float(np.percentile(errors, 99)),
                 flipped=int(flipped.sum()),
                 faces=len(dest[2]), source_faces=len(source[2]))
    return (points.astype(np.float32), *dest[1:]), stats


def _transfer_uv(mesh, source, dest):
    """Project corners consistently on one side of each texture seam."""
    p, loops, _ = source
    triangles = _triangles(source)
    coords = p[loops[triangles]].astype(np.float64)
    uv = _array(mesh.uv_layers[0].data, "uv", 2, np.float32)[triangles]
    tree = BVHTree.FromPolygons(p.tolist(), loops[triangles].tolist(), all_triangles=True)
    points, vertices, starts = dest
    size = np.diff(np.append(starts, len(vertices)))
    centers = np.add.reduceat(points[vertices], starts, axis=0) / size[:, None]
    vi = np.array([tree.find_nearest(v)[2] for v in points])
    fi = np.array([tree.find_nearest(v)[2] for v in centers])

    def project(query, tri, pad):
        a, b, c = coords[tri].transpose(1, 0, 2)
        x, y, z = b - a, c - a, query - a
        n = np.cross(x, y)
        scale = np.maximum(1.e-30, (n * n).sum(axis=1))
        u = (np.cross(z, y) * n).sum(axis=1) / scale
        v = (np.cross(x, z) * n).sum(axis=1) / scale
        w = np.maximum(0, np.column_stack((1. - u - v, u, v)))
        dst = uv[tri]
        closest = np.einsum("ij,ijk->ik", w / w.sum(axis=1)[:, None], dst)
        if not pad:
            return closest
        a, b, c = dst.transpose(1, 0, 2)
        delta = a + u[:, None] * (b - a) + v[:, None] * (c - a) - closest
        d = np.linalg.norm(delta, axis=1)
        return closest + delta * np.minimum(1., .001 / np.maximum(1.e-12, d))[:, None]

    # Shared vertices retain identical UVs except where a loop switches
    # charts. Limit seam extension to one texel of the original atlas.
    projected = project(points, vi, False)[vertices]
    chart = project(points[vertices], np.repeat(fi, size), True)
    step = np.ptp(uv[fi], axis=1).max(axis=1)
    seam = np.linalg.norm(chart - projected, axis=1) > np.repeat(step * 1.4, size)
    projected[seam] = chart[seam]

    # Crossing a UV cut can stretch one triangle across distant atlas
    # islands. Check the signed Jacobian against the source chart, and
    # switch the whole destination polygon to that chart if necessary.
    tris = _triangles(dest)
    face_ids = np.repeat(np.arange(len(starts)), size)[tris[:, 0]]

    def density(geom, textile):
        a, b, c = textile.transpose(1, 0, 2)
        p, q, r = geom.transpose(1, 0, 2)
        den = np.linalg.norm(np.cross(q - p, r - p), axis=1)
        u, v = b - a, c - a
        return (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / np.maximum(den, 1.e-15)

    ref = density(coords, uv)[fi[face_ids]]
    mapped = density(points[vertices[tris]], projected[tris])
    suspect = (ref * mapped <= 0) | (np.abs(mapped) > 2.8 * np.abs(ref))
    bad = np.zeros(len(starts), bool)
    bad[face_ids[suspect]] = True
    mask = np.repeat(bad, size)
    projected[mask] = chart[mask]
    return projected.astype(np.float32), float(seam.mean())


def _validate(obj, result):
    """Reject torn or joined shells, inverted faces and excessive smoothing."""
    source = _geometry(obj.data)
    if not result or not len(result[2]) or len(result[2]) > max(80, 2.5 * len(source[2])):
        return None, {}, "face count"
    if not len(result[0]) or not np.isfinite(result[0]).all():
        return None, {}, "invalid vertices"
    topology = _topology(result)
    source_topology = _topology(source)
    if source_topology is None:
        source_topology = {37: 0, 63: 2, 71: 2, 138: -16}.get(_part(obj))
    if topology is None or topology != source_topology:
        return None, {}, "topology"
    geom, stats = _project(source, result)
    extent = np.linalg.norm(np.ptp(source[0], axis=0))
    if (stats["flipped"] or not np.isfinite(list(stats.values())).all()
            or abs(1 - stats["volume"]) > .015 or abs(1 - stats["area"]) > .035):
        return None, stats, "volume or area"
    if (stats["furthest"] > np.clip(.018 * extent, .00075, .003)
            or stats["p99"] > np.clip(.011 * extent, .00055, .0014)):
        return None, stats, "surface distance"
    attrs = dict(points=geom[0], loops=geom[1], starts=geom[2])
    if obj.data.uv_layers:
        uv, change = _transfer_uv(obj.data, source, geom)
        stats["seams"] = change
        if not np.isfinite(uv).all() or change > .20:
            return None, stats, "UV"
        attrs["uv"] = uv
    return attrs, stats, "remeshed"


def _replace(obj, result):
    old = obj.data
    name = old.name
    mesh = bpy.data.meshes.new(name)
    points, loops, starts = (result[k] for k in ("points", "loops", "starts"))
    mesh.vertices.add(len(points))
    mesh.vertices.foreach_set("co", points.ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops)
    mesh.polygons.add(len(starts))
    mesh.polygons.foreach_set("loop_start", starts)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(starts), dtype=bool))
    mesh.update(calc_edges=True)
    if "uv" in result:
        layer = mesh.uv_layers.new(name=old.uv_layers[0].name)
        layer.data.foreach_set("uv", result["uv"].ravel())
    for slot in old.materials:
        mesh.materials.append(slot)
    obj.data = mesh
    if not old.users:
        bpy.data.meshes.remove(old)
    mesh.name = name


def _cache_path(obj, key):
    # UV repacks must invalidate transferred corner coordinates too.
    if obj.data.uv_layers:
        uv = _array(obj.data.uv_layers[0].data, "uv", 2, np.float32)
        key += "_" + hashlib.sha256(uv).hexdigest()[:16]
    return CACHE / (key + "_v2.npz")


def _flow(obj, count):
    """Run Blender's field solver on a clean, millimetre-scale copy."""
    import bmesh

    mesh = obj.data.copy()
    copy = bpy.data.objects.new("Field solve", mesh)
    ctx = bpy.context
    ctx.scene.collection.objects.link(copy)
    bm = bmesh.new()
    try:
        ctx.view_layer.objects.active = copy
        copy.select_set(True)
        bm.from_mesh(mesh)
        center = _geometry(mesh)[0].astype(float).mean(axis=0)
        transform = Matrix.Scale(1000, 4) @ Matrix.Translation(Vector(-center))
        bmesh.ops.transform(bm, verts=list(bm.verts), matrix=transform)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=.015)
        # Remove the isolated T1 fin and the pinched edge of the sacrum.
        # The split island numbering is guarded by read_skeleton().
        if _part(obj) == 37:
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[31]], context="FACES")
        elif _part(obj) == 138:
            bm.verts.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.verts[35], bm.verts[36]], context="VERTS")
        bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=24)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(mesh)
        mesh.update()
        ctx.view_layer.update()
        status = bpy.ops.object.quadriflow_remesh(mode="FACES", target_faces=count,
                                                  use_mesh_symmetry=False, seed=3,
                                                  use_preserve_sharp=False, use_preserve_boundary=False)
        if "FINISHED" not in status:
            return None
        copy.data.transform(Matrix.Translation(Vector(center)) @ Matrix.Scale(.001, 4))
        return _geometry(copy.data)
    finally:
        bm.free()
        mesh = copy.data
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(mesh)


def _patches(obj, ratio):
    """Quadrangulate an adaptive cage when a field solve loses narrow branches."""
    import bmesh

    mesh = obj.data.copy()
    copy = bpy.data.objects.new("Quad cage", mesh)
    bpy.context.scene.collection.objects.link(copy)
    bm = bmesh.new()
    try:
        if _part(obj) in {63, 71}:
            # An extra triangle bridges two separate sheets of cartilage
            # at a single vertex. Close just the hole on the first sheet.
            bm.from_mesh(mesh)
            fin, = (f for f in bm.faces if {v.index for v in f.verts} == {1, 2, 3368})
            bmesh.ops.delete(bm, geom=[fin], context="FACES")
            bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=3)
            bm.to_mesh(mesh)
            bm.clear()
        # Decimate in object space to retain the high curvature at tendon
        # tips. Pair triangles only across locally flat, convex patches.
        mod = copy.modifiers.new("Cage", "DECIMATE")
        mod.ratio = ratio
        evaluated = copy.evaluated_get(bpy.context.evaluated_depsgraph_get())
        bm.from_mesh(evaluated.data)
        if len(bm.faces) >= 30:
            bmesh.ops.join_triangles(bm, faces=list(bm.faces), angle_face_threshold=.75,
                                     angle_shape_threshold=1.15)
        bm.to_mesh(mesh)
        points, loops, starts = _geometry(mesh)
    finally:
        bm.free()
        bpy.data.objects.remove(copy, do_unlink=True)
        bpy.data.meshes.remove(mesh)

    # Use one edge midpoint for both incident faces. This produces only
    # quads even at a fork, without welding opposite walls of a thin shell.
    sizes = np.diff(np.append(starts, len(loops)))
    nxt = np.roll(loops, -1)
    nxt[np.roll(starts, -1) - 1] = loops[starts]
    edges, ids = np.unique(np.sort(np.column_stack((loops, nxt)), axis=1),
                           axis=0, return_inverse=True)
    mid = ids.ravel() + len(points)
    prev = np.roll(mid, 1)
    prev[starts] = mid[np.roll(starts, -1) - 1]
    centers = np.add.reduceat(points[loops], starts, axis=0) / sizes[:, None]
    vertices = np.vstack((points, points[edges].mean(axis=1), centers))
    center = np.repeat(np.arange(len(starts)) + len(points) + len(edges), sizes)
    quads = np.column_stack((loops, mid, center, prev)).astype(np.int32)
    # Relax the spacing before the projection back onto the sculpt.
    a, b = quads.ravel(), np.roll(quads, 1, axis=1).ravel()
    degree = np.bincount(a)
    relax = .055 if ratio == 1. else .22
    for _ in range(3 if len(starts) >= 30 else 0):
        target = np.zeros_like(vertices)
        np.add.at(target, a, vertices[b])
        vertices += relax * (target / degree[:, None] - vertices)
    return vertices.astype(np.float32), quads.ravel(), np.arange(len(quads), dtype=np.int32) * 4


def _native(obj, key, profile):
    target, method = profile
    if method == "flow":
        for count in (target, round(target * 1.25)):
            if _save(obj, key, _flow(obj, count), "QuadriFlow", count):
                return
    for ratio in (.60, .80, 1.):
        if len(obj.data.polygons) < 30 and ratio != 1.:
            continue
        if _save(obj, key, _patches(obj, ratio), "Adaptive quads", ratio):
            return


def _save(obj, key, geom, method="Quad Remesher", parameter=None):
    attrs, stats, status = _validate(obj, geom)
    if status != "remeshed":
        print(f"{obj.name}: rejected {method} ({status})")
        return False
    stats["method"] = method
    if parameter is None:
        stats["target"], stats["adaptive"] = _settings(obj)
    else:
        stats["parameter"] = parameter
    path = _cache_path(obj, key)
    # Publish atomically so a reader never sees a truncated archive.
    with tempfile.NamedTemporaryFile(dir=CACHE, suffix=".npz", delete=False) as stream:
        np.savez_compressed(stream, **(attrs or {}), status=status, stats=json.dumps(stats))
    os.replace(stream.name, path)
    return True


def _generate(jobs):
    if any(not isinstance(profile[1], str) for _, _, profile in jobs):
        if not ENGINE or not Path(ENGINE).is_file():
            raise RuntimeError("Set QUAD_REMESHER to the xremesh executable or build with --original.")
    if bpy.context.mode != "OBJECT":
        raise RuntimeError("Quad Remesher needs Object Mode for FBX exchange.")
    active = bpy.context.view_layer.objects.active
    selected = list(bpy.context.selected_objects)
    for obj in selected:
        obj.select_set(False)
    try:
        external = []
        for obj, key, settings in jobs:
            if isinstance(settings[1], str):
                _native(obj, key, settings)
            else:
                external.append((obj, key, settings))
        if not external:
            return
        (BUILDER / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=BUILDER / "tmp", prefix="retopo_") as tmp:
            for obj, key, geom in _candidates(external, Path(tmp)):
                if geom:
                    _save(obj, key, geom)
    finally:
        bpy.context.view_layer.objects.active = active
        for obj in selected:
            obj.select_set(True)


def _mirror(source):
    points, loops, starts = _geometry(source.data)
    points[:, 0] *= -1
    size = np.diff(np.append(starts, len(loops)))
    # Reverse each face and its UV corners together, keeping the diagonal.
    rev = np.arange(len(loops)) - np.repeat(starts, size)
    rev = np.repeat(starts, size) + (-rev % np.repeat(size, size))
    attrs = dict(points=points, loops=loops[rev], starts=starts)
    if source.data.uv_layers:
        attrs["uv"] = _array(source.data.uv_layers[0].data, "uv", 2, np.float32)[rev]
    return attrs


def apply(objects, kind, cached_only=False):
    """Require a validated quad shell or its named bilateral donor for every part."""
    by_id = {_part(obj): obj for obj in objects}
    CACHE.mkdir(parents=True, exist_ok=True)
    before = sum(len(o.data.polygons) for o in by_id.values())
    jobs = []
    paths = {}
    for part, obj in by_id.items():
        obj["retopo_source_faces"] = len(obj.data.polygons)
        if part in MIRRORS:
            continue
        settings = _settings(obj)
        key = _key(obj, kind, *settings)
        path = paths[obj] = _cache_path(obj, key)
        if not path.is_file():
            jobs.append((obj, key, settings))
    if jobs and not cached_only:
        _generate(jobs)
    failures = []
    for obj, path in paths.items():
        if not path.is_file():
            failures.append((obj.name, "missing " + path.name))
            continue
        with np.load(path) as archive:
            if str(archive["status"]) != "remeshed":
                failures.append((obj.name, str(archive["status"])))
                continue
            _replace(obj, archive)
            obj["retopo_status"] = "remeshed"
            obj["retopo_method"] = json.loads(str(archive["stats"])).get("method", "Quad Remesher")
    if failures:
        raise RuntimeError(f"Incomplete {kind} retopology: {failures}")
    for part in by_id.keys() & MIRRORS.keys():
        obj = by_id[part]
        donor = MIRRORS[part]
        _replace(obj, _mirror(by_id[donor]))
        obj["retopo_status"] = "remeshed"
        obj["retopo_method"] = by_id[donor]["retopo_method"]
        obj["retopo_mirror_source"] = str(donor)
    after = sum(len(o.data.polygons) for o in by_id.values())
    print(f"Retopology {kind}: {len(paths)} shells + {len(by_id)-len(paths)} mirrors, {before} -> {after} faces")


def _transfer(r, index, points):
    """Sample skin weights on the unsplit source surface."""
    groups = r.weights[index]
    if len(groups) == 1:
        groups[next(iter(groups))] = 1.
        return
    source = r.points[index]
    sizes = r.sizes[index]
    loops = r.loops[index]
    tris = loops[_triangles((source, loops, sizes.cumsum() - sizes))]
    tree = BVHTree.FromPolygons(source.tolist(), tris.tolist(), all_triangles=True)
    hits = [tree.find_nearest(p) for p in points]
    ids = tris[[hit[2] for hit in hits]]
    a, b, c = source[ids].transpose(1, 0, 2)
    x, y, z = b - a, c - a, np.array([hit[0] for hit in hits]) - a
    n = np.cross(x, y)
    scale = np.maximum(1.e-30, (n * n).sum(axis=1))
    u = (np.cross(z, y) * n).sum(axis=1) / scale
    v = (np.cross(x, z) * n).sum(axis=1) / scale
    bary = np.maximum(0., np.column_stack((1. - u - v, u, v)))
    bary /= bary.sum(axis=1, keepdims=True)
    for name, weights in groups.items():
        groups[name] = (bary * weights[ids]).sum(axis=1)


def skeleton(r, cached_only):
    """Keep landmarks on the original mesh until all bone pivots are defined."""
    import torso

    objects = {}
    for i in r.weights:
        mesh = bpy.data.meshes.new("Source")
        mesh.vertices.add(len(r.points[i]))
        mesh.vertices.foreach_set("co", r.points[i].astype(np.float32).ravel())
        mesh.loops.add(len(r.loops[i]))
        mesh.loops.foreach_set("vertex_index", r.loops[i].astype(np.int32))
        mesh.polygons.add(len(r.sizes[i]))
        starts = r.sizes[i].cumsum() - r.sizes[i]
        mesh.polygons.foreach_set("loop_start", starts.astype(np.int32))
        mesh.update(calc_edges=True)
        obj = objects[i] = bpy.data.objects.new(f"Source {i}", mesh)
        obj["source_island"] = i
    apply(objects.values(), "skeleton", cached_only)
    metadata = {}
    for i, obj in objects.items():
        mesh = obj.data
        points, loops, starts = _geometry(mesh)
        _transfer(r, i, points)
        r.points[i] = points
        r.edges[i] = _array(mesh.edges, "vertices", 2)
        if i in r.rib_numbers:
            # The fin in the old arch is a false shortcut between ribs.
            # Recompute geodesic labels after repair, keeping shared weights.
            r.rib_numbers[i] = torso._arch(points, r.edges[i])
        r.loops[i] = loops
        r.sizes[i] = np.diff(np.append(starts, len(loops)))
        metadata[i] = {k: v for k, v in obj.items() if k.startswith("retopo_")}
        bpy.data.objects.remove(obj)
        bpy.data.meshes.remove(mesh)
    return metadata


def relax_folds(objects):
    """Untangle small crossings in the finished surfaces, in millimetres."""
    for obj in objects:
        # Support fragments are clipped references. The continuous costal
        # arches have already been repaired before the cartilage solve.
        if obj.get("role") == "support" or obj.get("source_island") in (63, 71):
            continue
        mesh = obj.data
        base = _array(mesh.vertices, "co", 3, np.float32).astype(float) * 1000.
        points = base.copy()
        best = base
        count = None
        for step in range(15):
            tri = _array(mesh.loop_triangles, "vertices", 3)
            tree = BVHTree.FromPolygons(points.tolist(), tri.tolist(), all_triangles=True)
            pairs = [(a, b) for a, b in tree.overlap(tree)
                     if a < b and set(tri[a]).isdisjoint(tri[b])]
            if count is None or len(pairs) < count:
                count, best = len(pairs), points.copy()
            if not count or step == 14:
                break
            if step == 0:
                edges = _array(mesh.edges, "vertices", 2)
                a, b = np.vstack((edges, edges[:, ::-1])).T
                degree = np.bincount(a)
            # Only relax crossing triangles and their immediate neighbours.
            target = np.zeros_like(points)
            np.add.at(target, a, points[b])
            influence = np.zeros(len(points))
            ids = np.unique(tri[pairs])
            influence[b[np.isin(a, ids)]] = .13
            influence[ids] = .44
            points += influence[:, None] * (target / degree[:, None] - points)
            d = points - base
            length = np.maximum(1.e-9, np.linalg.norm(d, axis=1))
            points = base + d * np.minimum(1., 1.2 / length)[:, None]
            mesh.vertices.foreach_set("co", (.001 * points).astype(np.float32).ravel())
            mesh.update()
        if step:
            mesh.vertices.foreach_set("co", (.001 * best).astype(np.float32).ravel())
            mesh.update()
