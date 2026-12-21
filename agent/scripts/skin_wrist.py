"""Straight, twistable lines of action for the forearm muscles."""

import bpy
import numpy as np

import skin_forearm_layers
import skin_spans
from attachments import _ramp
from skin_elbow import _frame
from skin_keys import drive, key, rotation
from surfaces import _array


_ULNAR = {"Flexor carpi ulnaris", "Extensor carpi ulnaris"}
_RADIAL = {"Brachioradialis", "Extensor carpi radialis longus", "Extensor carpi radialis brevis"}


def follows(obj):
    return obj["subtool"] in (8, 9) and obj["anatomy"] not in {
        "Pronator teres", "Anconeus", "Thenar group", "Hypothenar group", "Deep thenar group"}


def path(obj, p, bone):
    """Sample transverse sections, stopping before the hand divides into fingers."""
    frame = _frame(bone, p)
    s = frame[:, 1]
    # Allow a longer run over the olecranon on the ulnar side.
    start = 46. if obj["anatomy"] in _ULNAR else 30.
    a = max(start, s.min() + 5.)
    if obj["anatomy"] == "Pronator teres":
        a = 6.
    b = min(s.max() - 4., bone.length * 1000. - 17.)
    grid = np.linspace(a, b, 33)
    sigma = min(10., (b - a) / 9.)
    weights = np.exp(-.5 * ((grid[:, None] - s) / sigma)**2)
    centers = weights @ frame / weights.sum(axis=1, keepdims=True)
    centers[:, 1] = grid
    return s, grid, centers


def helpers(rig):
    """Both directions share the same chord but transport roll from opposite ends."""
    lines = []
    bone = rig.data.bones["Ulna.l"]
    for obj in bpy.data.collections["Sculpt"].all_objects:
        if obj["side"] != "L" or not follows(obj):
            continue
        p = _array(obj.data.vertices, "co", 3, np.float32) * 1000.
        _, _, centers = path(obj, p, bone)
        if obj["anatomy"] in _RADIAL:
            # Extend the fitted line back towards the radial head. Taking
            # a new sample on the bend itself would also change its slope.
            centers[0] -= 19. * (centers[-1] - centers[0]) / (centers[-1, 1] - centers[0, 1])
        points = centers @ np.asarray(bone.matrix_local)[:3, :3].T + 1000. * np.asarray(bone.head_local)
        lines.append((obj["anatomy"], "Ulna.", points[0], "Radius.", points[-1]))
    skin_spans.install(rig, lines, reverse={line[0] for line in lines})


def adjust(obj, p, rig, weights):
    """Transfer only the shaft part of each muscle to its own stretch bones."""
    side = "." + obj["side"].lower()
    s, grid, _ = path(obj, p, rig.data.bones["Ulna" + side])
    a, b = grid[0], grid[-1]
    t = np.clip((s - a) / (b - a), 0., 1.)
    # Share the transverse motion early, then ease into roll past the fold.
    radial = obj["anatomy"] in _RADIAL
    lead = _ramp(-9., 38., s) if radial else _ramp(a - 16., a + 16., s)
    layer = lead * _ramp(b + 8., b - 22., s)
    reverse = _ramp(.045 if radial else 0., 1., t)
    trunk = weights["Ulna" + side] + weights["Radius" + side]
    weights["Ulna" + side] = trunk * (1. - layer) * (1. - t)
    weights["Radius" + side] = trunk * (1. - layer) * t
    weights["Span " + obj["anatomy"] + side] = trunk * layer * (1. - reverse)
    weights["Span Reverse " + obj["anatomy"] + side] = trunk * layer * reverse


def correctives(obj, p, rig, sections):
    """Take up the resting bow without flattening the cross sections."""
    side = "." + obj["side"].lower()
    bone = rig.data.bones["Ulna" + side]
    s, grid, centers = sections
    line = np.linspace(centers[0], centers[-1], len(grid))
    a, b = grid[0], grid[-1]
    # Smooth the translation field across rings of unequal density.
    width = 14. if obj["anatomy"] in _RADIAL else 7.
    smooth = np.exp(-.5 * ((s[:, None] - grid) / width)**2)
    smooth /= np.maximum(1.e-20, smooth.sum(axis=1, keepdims=True))
    fade = _ramp(a - 11., a + 8., s) * _ramp(b + 11., b - 8., s)
    delta = (smooth @ (line - centers)) * fade[:, None]
    strength = .63 if obj["anatomy"] in _ULNAR else .99
    shift = delta @ np.asarray(bone.matrix_local)[:3, :3].T
    shape = key(obj, "Fibre tension", p + strength * shift)
    driver = shape.driver_add("value").driver
    rotation(driver, rig, "e", bone.name, "Z")
    rotation(driver, rig, "t", "Radius" + side, "Y")
    for axis in "XZ":
        rotation(driver, rig, axis.lower(), "Palm" + side, axis)
    # Cap the combined pull so flexion and rotation cannot double the shift.
    driver.expression = "min(1,sqrt(e*e+t*t+z*z+3*x*x)*1.3)"


def _clearance(bone, path, points, shafts, twist):
    """Find one transverse direction per shaft for the entire line of action."""
    s, grid, _ = path
    t = np.clip((s - grid[0]) / (grid[-1] - grid[0]), 0., 1.)
    arch = 4. * t * (1. - t)
    angles = np.arange(48) * (2. * np.pi / 48)
    axes = np.array((np.sin(angles), np.zeros_like(angles), np.cos(angles)))
    offset = np.zeros(3)
    for shaft in shafts:
        depths = []
        for level in grid[4:-3:2]:
            ring = abs(s - level) < 8.
            if not ring.any():
                continue
            band = shaft[abs(shaft[:, 1] - points[ring, 1].mean()) < 8.]
            if not len(band):
                continue
            # Ignore isolated tips and allow shallow penetration of the inner face.
            depth = np.percentile(band @ axes, 93, axis=0) - np.percentile(points[ring] @ axes, 21, axis=0)
            depths.append(depth / (.55 + .45 * arch[ring].mean()))
        if not depths or np.max(np.min(depths, axis=1)) <= -.75:
            continue
        # Keep the worst few sections clear, without tracing each bony ridge.
        score = np.sort(depths, axis=0)[-3:].mean(axis=0)
        i = score.argmin()
        offset += .84 * max(0., score[i]) * axes[:, i]
    offset *= 5.5 / max(5.5, np.linalg.norm(offset))
    # Undo the gradual roll of the stretch bones before storing the shape.
    angle = -twist * _ramp(0., 1., t)
    x, _, z = offset
    step = np.column_stack((np.cos(angle) * x + np.sin(angle) * z, np.zeros_like(s),
                            np.cos(angle) * z - np.sin(angle) * x))
    return (step * arch[:, None]) @ np.asarray(bone.matrix_local)[:3, :3].T


def fit(rig, parts):
    """Bake broad shaft clearance for the superficial extensors at build time."""
    outer = {"Brachioradialis", "Extensor carpi radialis longus", "Extensor carpi radialis brevis",
             "Extensor carpi ulnaris", "Extensor digitorum", "Extensor digiti minimi"}
    for prefix, side in (("Left", "l"), ("Right", "r")):
        control = rig.pose.bones[prefix + "ForeArm"]
        bone = rig.data.bones["Ulna." + side]
        muscles = [obj for obj in parts if obj["side"] == side.upper() and obj["anatomy"] in outer]
        rest = {obj: _array(obj.data.vertices, "co", 3, np.float32) * 1000. for obj in muscles}
        paths = {obj: path(obj, rest[obj], bone) for obj in muscles}
        offsets = {}
        original = control.rotation_euler.copy()
        try:
            for sign in (0, -1, 1):
                twist = sign * np.pi * .5
                control.rotation_euler.y = twist
                bpy.context.view_layer.update()
                graph = bpy.context.evaluated_depsgraph_get()

                def local(obj):
                    verts = obj.evaluated_get(graph).data.vertices
                    return _frame(bone, _array(verts, "co", 3, np.float32) * 1000.)

                shafts = [local(bpy.data.objects[name + "." + side.upper()]) for name in ("Ulna", "Radius")]
                for obj in muscles:
                    offsets[obj, sign] = _clearance(bone, paths[obj], local(obj), shafts, twist)
        finally:
            control.rotation_euler = original
            bpy.context.view_layer.update()
        for obj in muscles:
            shape = obj.data.shape_keys.key_blocks["Fibre tension"]
            co = _array(shape.data, "co", 3, np.float32) + .001 * offsets[obj, 0]
            shape.data.foreach_set("co", co.astype(np.float32).ravel())
            for sign in (-1, 1):
                delta = offsets[obj, sign] - offsets[obj, 0]
                if np.linalg.norm(delta, axis=1).max() < .2:
                    continue
                shape = key(obj, f"Shaft clearance {sign:+d}", rest[obj] + delta)
                drive(shape, rig, "Radius." + side, "Y", f"max(0,{sign * 2. / np.pi:.8f}*angle)")
    bpy.context.view_layer.update()
    skin_forearm_layers.fit(rig, parts)
