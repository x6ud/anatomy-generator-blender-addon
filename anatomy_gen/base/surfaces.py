"""Fit generated meshes and sparse corrective keys from their original coordinates."""

import numpy as np

from .body import Samples

_BIND = "_anatomy_bind_surface"


def _arm(obj):
    # The wrist band and the deltoid are outside the source limb subtools.
    return (80 <= obj.get("source_island", -1) <= 137
            or obj.get("subtool") in {7, 8, 9}
            or obj.get("anatomy") in {"Deltoid", "Wrist retinaculum"})


def _reference(mesh):
    """Keep lossless sparse source coordinates through save, reload and undo."""
    keys = mesh.shape_keys
    n = len(mesh.vertices)
    names = list(keys.key_blocks.keys()) if keys else []
    if _BIND not in mesh:
        basis = _positions(mesh)
        coords = [basis]
        masks = []
        for name in names[1:]:
            points = np.empty_like(basis)
            keys.key_blocks[name].points.foreach_get("co", points.ravel())
            changed = np.any(points != basis, axis=1)
            coords.append(points[changed])
            masks.append(np.packbits(changed).tobytes())
        mesh[_BIND] = dict(count=n, keys="\n".join(names), mask=b"".join(masks),
                           xyz=np.concatenate(coords).tobytes())
    ref = mesh[_BIND]
    if ref["count"] != n or ref["keys"] != "\n".join(names):
        raise ValueError(f"Topology or shape keys changed on {mesh.name}")


def _positions(mesh):
    basis = np.empty((len(mesh.vertices), 3), np.float32)
    mesh.attributes["position"].data.foreach_get("vector", basis.ravel())
    return basis


def original(mesh):
    """Read the unscaled base when adding keys to a previously fitted model."""
    if _BIND not in mesh:
        return _positions(mesh)
    _reference(mesh)
    n = len(mesh.vertices)
    return np.frombuffer(mesh[_BIND]["xyz"], np.float32, count=3 * n).reshape(n, 3)


def add_key(obj, name, basis, points, warp):
    """Append a relative key and extend the sparse source if it already exists."""
    mesh = obj.data
    if not mesh.shape_keys:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name=name, from_mix=False)
    points = np.ascontiguousarray(points, dtype=np.float32)
    if _BIND in mesh:
        ref = mesh[_BIND]
        changed = np.any(points != basis, axis=1)
        # Replacing an existing Blender byte property in place truncates it
        # at the first NUL. Allocate fresh binary properties as in _reference.
        data = dict(count=len(basis), keys="\n".join(mesh.shape_keys.key_blocks.keys()),
                    mask=ref["mask"] + np.packbits(changed).tobytes(),
                    xyz=ref["xyz"] + points[changed].tobytes())
        del mesh[_BIND]
        mesh[_BIND] = data
        if warp:
            points = warp(points, np.full(len(points), _arm(obj))).astype(np.float32)
    key.points.foreach_set("co", points.ravel())
    return key


def _indices(mask, n):
    """Look up each key vertex in the sparse buffer or the shared basis."""
    if not mask:
        return ()
    bitmap = np.frombuffer(mask, np.uint8).reshape(-1, (n + 7) // 8)
    changed = np.unpackbits(bitmap, axis=1, count=n).astype(bool)
    indices = np.tile(np.arange(n, dtype=np.int32), (len(bitmap), 1))
    indices[changed] = n + np.arange(np.count_nonzero(changed), dtype=np.int32)
    return indices


def _fit_surface(mesh, points, indices):
    n = len(mesh.vertices)
    basis = points[:n]
    # Blender exposes bulk float buffers on the position attribute and key
    # points. Mesh.vertices and ShapeKey.data each incur per-vertex RNA calls.
    mesh.attributes["position"].data.foreach_set("vector", basis.ravel())
    keys = mesh.shape_keys
    if keys:
        keys.reference_key.points.foreach_set("co", basis.ravel())
        for key, lookup in zip(list(keys.key_blocks)[1:], indices, strict=True):
            co = np.take(points, lookup, axis=0, mode="clip")
            key.points.foreach_set("co", co.ravel())
        keys.update_tag()
    mesh.update()


def prepare(objects):
    """Validate every target before changing the skeleton or writing coordinates."""
    for obj in objects:
        _reference(obj.data)


# Retain only immutable rest values, never Blender IDs which can go stale on undo.
# Split the combined point array to cap temporary memory during evaluation.
_cache = None
_BATCH = 32768


def clear(*_):
    global _cache
    _cache = None


def fit(objects, warp, neutral):
    """Evaluate the current dimensions on one model's rest samples."""
    global _cache
    if not objects:
        return
    sources = [(obj.data[_BIND]["xyz"], _arm(obj)) for obj in objects]
    parts = [np.frombuffer(data, np.float32).reshape(-1, 3) for data, _ in sources]
    masks = [(obj.data[_BIND]["mask"], len(obj.data.vertices)) for obj in objects]

    # Read the original bytes on each call. This also detects reloaded or
    # restored meshes whose name, vertex count and session ID did not change.
    key = tuple(warp.chain.flat), sources, masks
    if _cache is None or key != _cache[0]:
        clear()
        source = np.concatenate(parts)
        arm = np.repeat([flag for _, flag in sources], [len(part) for part in parts])
        batches = [(i, Samples(source[i:i + _BATCH], arm[i:i + _BATCH], warp))
                   for i in range(0, len(source), _BATCH)]
        _cache = key, batches, [_indices(mask, n) for mask, n in masks]

    if not neutral:
        output = np.empty((sum(map(len, parts)), 3), np.float32)
        for i, samples in _cache[1]:
            output[i:i + _BATCH] = samples(warp)
    start = 0
    for obj, part, indices in zip(objects, parts, _cache[2], strict=True):
        end = start + len(part)
        _fit_surface(obj.data, part if neutral else output[start:end], indices)
        start = end
