"""Bake mutually constrained sliding of the forearm bellies and tendons."""

import bpy
import numpy as np

from attachments import _ramp
from bind import positions
from skin_elbow import _frame
from skin_keys import key, rotation
from surfaces import _array


# Work in the frame of the ulna, scaled to the fitted model's shaft length.
_LEVELS = np.arange(4., 260., 12.)
_ANGLES = np.arange(32) * (2. * np.pi / 32)
_AXES = np.column_stack((np.cos(_ANGLES), np.sin(_ANGLES)))


def _sections(points, edges):
    """Sample the boundary of each section along a fan of separating axes."""
    support = np.zeros((len(_LEVELS), len(points), len(_ANGLES)))
    present = np.zeros(support.shape[:2], dtype=bool)
    for i, (p, edge) in enumerate(zip(points, edges, strict=True)):
        a, b = p[edge.T]
        low = np.minimum(a[:, 1], b[:, 1])
        high = np.maximum(a[:, 1], b[:, 1])
        for k, s in enumerate(_LEVELS):
            cut = (low <= s) & (high > s)
            if cut.sum() < 3:
                continue
            base = a[cut]
            span = b[cut] - base
            ring = base + span * ((s - base[:, 1]) / span[:, 1])[:, None]
            support[k, i] = (ring[:, (0, 2)] @ _AXES.T).max(axis=0)
            present[k, i] = True
    # Minimum of B minus maximum of A. Negative on every axis means
    # that the convex hulls overlap, not necessarily the surfaces.
    low = -np.roll(support, len(_ANGLES) // 2, axis=-1)
    return low[:, None, :, :] - support[:, :, None, :], present


def _contact(rest, posed, twist, ulnar):
    """Prefer the original side of a neighbour even after passing through it."""
    neutral, seen = rest
    gaps, present = posed
    shafts = present.shape[1] - 2
    pairs = present[:, :, None] & present[:, None, :]
    pairs &= np.triu(np.ones(pairs.shape[1:], dtype=bool), 1)
    pairs[:, shafts:, :] = False
    k, i, j = np.nonzero(pairs & (np.minimum(gaps.max(-1), neutral.max(-1)) < 9.))
    gap = gaps[k, i, j]
    old = neutral[k, i, j]
    valid = seen[k, i] & seen[k, j]
    clearance = np.where(valid, old.max(axis=1), 0.)
    # Transport the separation direction as the hand turns. An oblique
    # tendon can enter a plane absent at rest, so let it slide there.
    roll = twist * _ramp(20., 243., _LEVELS[k])
    angle = _ANGLES[old.argmax(axis=1)] - roll
    bias = np.where(j >= shafts, 11., np.where(clearance > 6., 6., 17.))
    bias[~valid] = 0.
    # On the ulnar border the tendon rounds the outside of the ulna.
    # Its centre can pass through the shaft before the span tightens.
    edge = (i == ulnar) & (j == shafts)
    angle[edge] = np.interp(_LEVELS[k[edge]], (30., 105., 180., 255.), (-1.15, -1., -.6, -.2)) - roll[edge]
    bias[edge] = 48.
    score = gap + bias[:, None] * np.cos(angle[:, None] - _ANGLES)
    # The sculpt intentionally shares some volume. Keep shallow overlap
    # and a weak tether rather than separating every convex envelope.
    target = np.where(clearance < 0., .22, .25) * clearance - .95
    target = np.where(j >= shafts, np.minimum(-.75, target), target.clip(-9., 3.))
    weight = np.where(j >= shafts, 1.9, 1.)
    target[edge], weight[edge] = -.45, 3.2
    return k, i, j, gap, score, target, weight


def _solve(rest, posed, twist, names):
    """Solve coupled transverse offsets with longitudinal bending stiffness."""
    s = _LEVELS
    count = len(names) + 2
    free = np.zeros((len(s), count))
    for index, name in enumerate(names):
        f = _ramp(-4., 74., s) * _ramp(253., 147., s)
        if name in ("Extensor carpi ulnaris", "Extensor digiti minimi"):
            f *= 1. + .26 * _ramp(73., 132., s) * _ramp(220., 162., s)
        if name == "Pronator teres":
            f *= _ramp(132., 89., s)
        elif name in ("Abductor pollicis longus", "Extensor pollicis brevis",
                      "Extensor pollicis longus", "Extensor indicis"):
            start = s[rest[1][:, index]][0]
            f *= _ramp(start - 12., start + 30., s)
        free[:, index] = f
    # Both shafts have zero mobility. Implicit first and second
    # differences spread local pressure along each muscle independently.
    identity = np.eye(len(s))
    d1, d2 = (np.diff(identity, n, axis=0) for n in (1, 2))
    relax = np.linalg.inv(1.026 * identity + .45 * (d1.T @ d1 + 43. * d2.T @ d2))
    k, i, j, gap, score, target, weight = _contact(rest, posed, twist, names.index("Extensor carpi ulnaris"))
    offset = np.zeros((*free.shape, 2))
    for _ in range(2):
        # Re-evaluate the active separating plane after the first pass.
        shift = offset * free[:, :, None]
        axis = (score + (shift[k, j] - shift[k, i]) @ _AXES.T).argmax(axis=1)
        normal = _AXES[axis]
        demand = target - gap[np.arange(len(k)), axis]
        for _ in range(45):
            shift = offset * free[:, :, None]
            error = demand - np.sum((shift[k, j] - shift[k, i]) * normal, axis=1)
            impulse = (np.maximum(error, .014 * np.maximum(-8., error)) * weight)[:, None] * normal
            force = np.column_stack([np.bincount(k * count + j, v, minlength=free.size)
                                     - np.bincount(k * count + i, v, minlength=free.size)
                                     for v in impulse.T]).reshape(offset.shape)
            offset += .27 * force * free[:, :, None]
            offset = (relax @ offset.reshape(len(s), -1)).reshape(offset.shape)
            offset *= np.minimum(1., 14. / np.linalg.norm(offset, axis=2).clip(.01))[:, :, None]
    smooth = np.exp(-.5 * ((s[:, None] - s) / 15.)**2)
    smooth /= smooth.sum(axis=1, keepdims=True)
    return np.einsum("ij,jkl->kil", smooth, offset * free[:, :, None])


def _fit(rig, muscles, side, sign):
    bone = rig.data.bones["Ulna." + side]
    control = rig.pose.bones[("Left" if sign > 0 else "Right") + "ForeArm"]
    group = muscles + [bpy.data.objects[n + "." + side.upper()] for n in ("Ulna", "Radius")]
    names = [o["anatomy"] for o in muscles]
    graph = bpy.context.evaluated_depsgraph_get()
    edges = [_array(o.data.edges, "vertices", 2) for o in group]
    scale = 257.34 / (bone.length * 1000.)
    mirror = np.array((sign, 1., 1.)) * scale
    basis = [positions(o) for o in group]
    local = [_frame(bone, p) * mirror for p in basis]
    profiles = _sections(local, edges)

    # Probe the affine skinning response for all muscles in the same
    # dependency-graph update, including stretch and dual-quaternion roll.
    probes = [key(o, "Layer fitting", p) for o, p in zip(muscles, basis)]
    original = control.rotation_euler.copy()
    for probe in probes:
        probe.value = 1.

    def evaluate(delta, neutral=False):
        for o, p, probe in zip(muscles, basis, probes):
            if neutral:
                data = o.data.shape_keys.key_blocks["Fibre tension"].data
                p = _array(data, "co", 3, np.float32) * 1000.
            probe.data.foreach_set("co", ((p + delta) * .001).astype(np.float32).ravel())
            o.data.shape_keys.update_tag()
        graph.update()
        pb = rig.pose.bones[bone.name]
        origin = np.asarray(pb.head) * 1000.
        frame = np.asarray(pb.matrix)[:3, :3] * mirror
        return [(positions(o.evaluated_get(graph)) - origin) @ frame for o in group]

    fitted = {}
    try:
        for flex in (0, 100):
            for turn in (0, -1, 1):
                control.rotation_euler = np.deg2rad((0., 90. * sign * turn, -sign * flex))
                neutral = not flex and not turn
                points = evaluate(np.zeros(3), neutral)
                response = [evaluate(axis, neutral) for axis in np.eye(3)]
                offsets = _solve(profiles, _sections(points, edges), turn * .5 * np.pi, names)
                shifts = []
                for i, name in enumerate(names):
                    jac = np.stack([q[i] - points[i] for q in response], axis=2)
                    s = points[i][:, 1]
                    u = np.column_stack([np.interp(s, _LEVELS, v) for v in offsets[i].T])
                    # Keep the humeral attachment and carpal tunnel fixed.
                    fade = _ramp(-12., 31., s) * _ramp(251., 217., s) * _ramp(-20., 56., local[i][:, 1])
                    if name == "Brachioradialis" and flex:
                        fade *= _ramp(40., 91., local[i][:, 1])
                    delta = np.insert(u * fade[:, None], 1, 0., axis=1)
                    shifts.append(np.linalg.solve(jac, delta[:, :, None])[:, :, 0])
                fitted[turn, flex] = shifts
    finally:
        control.rotation_euler = original
        for o, probe in zip(muscles, probes, strict=True):
            o.shape_key_remove(probe)
        graph.update()

    # Neutral correction follows fibre tension. The two end corrections
    # interpolate with the measured radius turn, not the control's Euler Y.
    for i, obj in enumerate(muscles):
        for (turn, flex), values in fitted.items():
            shift = values[i]
            if flex:
                shift = shift - fitted[turn, 0][i]
            if np.linalg.norm(shift, axis=1).max() < .15:
                continue
            label = "Flexed" if flex else "Extended"
            shape = key(obj, f"Layer glide {label} {turn:+d}", basis[i] + shift)
            driver = shape.driver_add("value").driver
            rotation(driver, rig, "t", "Radius." + side, "Y")
            rotation(driver, rig, "e", bone.name, "Z")
            if turn:
                strength = f"min(1,max(0,{sign * turn * 2. / np.pi:.8f}*t))"
            else:
                strength = "max(0,1-abs(t)*.63661977)*min(1,sqrt(e*e+t*t)*1.3)"
            if flex:
                strength += f"*min(1,max(0,{-sign / np.deg2rad(100.):.8f}*e))"
            driver.expression = strength
    graph.update()


def fit(rig, parts):
    for side, sign in (("l", 1.), ("r", -1.)):
        muscles = [o for o in parts if o["side"] == side.upper() and o.data.shape_keys and
                   "Fibre tension" in o.data.shape_keys.key_blocks and o["subtool"] in (8, 9)]
        _fit(rig, sorted(muscles, key=lambda o: o["anatomy"]), side, sign)
