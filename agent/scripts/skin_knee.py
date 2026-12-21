"""Knee tendon paths fitted at build time, driven by the shin in pose mode.

The high end stays on the thigh. Each path has a straight run, a local
turn near the plateau and a short tail on the measured moving insertion.
Positions in this module are in millimetres on the proportioned sculpt.
"""

import bpy
import numpy as np

from attachments import _ramp
from legs import FLEXION
from skin_fit import diffuse, posed_frame
from skin_keys import drive, key
from surfaces import _array


def _fit(obj, p, rig, label, count, displacement):
    """Pull the fitted paths back through the armature before installing keys."""
    joint = "ShinControl." + obj["side"].lower()
    step = FLEXION / count
    samples = []
    for i in range(1, count + 1):
        angle = i * step
        posed, inverse = posed_frame(obj, p, rig, {joint: (-angle, 0., 0.)})
        shift = displacement(posed, angle)
        samples.append(np.einsum("nij,nj->ni", inverse, shift))

    # Rest contributes zero. Only the two neighbouring offsets are active.
    for i, delta in enumerate(samples, 1):
        shape = key(obj, f"{label} {i * step:g}", p + delta)
        drive(shape, rig, joint, "X", f"max(0.,1.-abs(-angle*{1. / np.deg2rad(step):.8f}-{i}))")


# Proximal line guide at 660 mm, local clearance from the moving
# medial rim, and the permitted rise from the bend to the tibial insertion.
_MEDIAL = {
    "Sartorius": ((35., -4.), (-5., -32., -10.), 42.),
    "Gracilis": ((37., 19.), (-7., -22., -4.), 38.),
    "Semimembranosus": ((64., 46.), (-3., -17., 3.), 36.),
    "Semitendinosus": ((70., 70.), (-4., -11., 5.), 28.),
}


def medial(obj, p, rig):
    """Guide all four tendons around the same point on the medial plateau."""
    side = "." + obj["side"].lower()
    sign = 1. if side == ".l" else -1.
    tibia = rig.data.bones["Tibia" + side]
    base = np.array(tibia.head_local) * 1000.
    frame = np.array(tibia.matrix_local)[:3, :3]
    mesh = bpy.data.objects["Tibia" + side.upper()].data
    plateau = _array(mesh.vertices, "co", 3, np.float32) * 1000.
    plateau = plateau[plateau[:, 2] > base[2] - 40.]
    rim = plateau[np.argsort(sign * plateau[:, 0])[:20]].mean(0)
    local = frame.T @ (rim - base)

    # Smooth neighbouring rest sections before subtracting the sculpted
    # bow. Retain the cross section of each muscle instead of scaling
    # the entire fan as a single sheet.
    x, y, z = p.T
    end = z < z.min() + 7.
    h = z[end].mean()
    levels = np.arange(z.min() + 3., z.max(), 7.)
    kernel = np.exp(-.5 * ((z[:, None] - levels) / 13.) ** 2)
    centers = (kernel.T @ p[:, :2]) / kernel.sum(0)[:, None]
    dx = x - np.interp(z, levels, centers[:, 0])
    dy = y - np.interp(z, levels, centers[:, 1])

    upper, offset, rise = _MEDIAL[obj["anatomy"]]
    top, pivot, radius = 660., 464., 50.
    start = np.array((sign * upper[0], upper[1], top))
    # Smooth the junction between two lines while preserving both
    # tangents outside the turn. The derivative gives the section roll.
    t = z - pivot
    turn = np.maximum(t, 0.) + np.maximum(radius - abs(t), 0.) ** 2 / (4. * radius)
    slope = np.clip(.5 + .5 * t / radius, 0., 1.)

    def displacement(posed, angle):
        tip = posed[end].mean(0)
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        rotation = np.array(((1., 0., 0.), (0., c, s), (0., -s, c)))
        contact = base + frame @ rotation @ local
        flex = .5 - .5 * c
        glide = 9. * flex - 13. * _ramp(89., FLEXION, angle)
        middle = contact + (sign * offset[0], offset[1], offset[2] + glide)
        # Leave room for a short straight tail even when the tuberosity
        # rotates above the hinge. Excess travel would curl the thin tip.
        middle[1] = min(middle[1], tip[1] - 34.)
        middle[2] = max(middle[2], tip[2] - rise)
        proximal = (start - middle) / (top - pivot)
        distal = (middle - tip) / (pivot - h)
        path = middle + t[:, None] * distal + turn[:, None] * (proximal - distal)
        tangent = distal + slope[:, None] * (proximal - distal)
        tilt = .88 * np.arctan2(-tangent[:, 1], tangent[:, 2])
        thickness = 1. - .24 * _ramp(550., 485., z) * flex
        path[:, 0] += dx
        path[:, 1] += dy * np.cos(tilt) * thickness
        path[:, 2] += dy * np.sin(tilt) * thickness
        path -= (path[end].mean(0) - tip) * _ramp(496., h, z[:, None])
        weight = _ramp(708., 532., z) * min(1., angle / 85.)
        delta = (path - posed) * weight[:, None]
        if obj["anatomy"] == "Sartorius":
            # Fade the chord and the adductor clearance together. Holding
            # the full anterior offset up to the pelvis bows the short
            # section that has to return to the iliac spine.
            pull = min(1., angle / 100.)
            iliac = _ramp(944., 752., z)
            straight = _ramp(510., 623., z)
            center = kernel.T @ (posed[:, 1] + delta[:, 1]) / kernel.sum(0)
            line = np.interp(z, (565., 927.), np.interp((565., 927.), levels, center))
            shift = straight * (line - np.interp(z, levels, center))
            # In deep flexion the tibial end retreats. Reduce the forward
            # offset gradually up the shaft to keep the ribbon in tension.
            depth = 18. - 5.5 * flex**2 * _ramp(555., 765., z)
            delta[:, 1] += (shift - depth * _ramp(446., 678., z)) * iliac * pull

            # Slide towards the inner condyle without peeling the trailing
            # edge off gracilis when the tibial insertion swings back up.
            medial = 10. * _ramp(440., 520., z) * _ramp(693., 560., z)
            medial -= 2. * _ramp(558., 651., z) * _ramp(778., 698., z)
            delta[:, 0] -= sign * medial * pull
            edge = _ramp(505., 620., z) * _ramp(729., 633., z) * _ramp(-1., 14., dy)
            delta[:, 1] += 7. * edge * pull

            # Roll the medial lip forward and spread the opposite lip over
            # the crossing. Work relative to each sculpted cross section.
            cover = _ramp(579., 659., z) * _ramp(839., 756., z) * pull
            delta[:, 1] += (.43 * sign * dx - .08 * dy) * cover
            delta[:, 0] += 8.5 * sign * _ramp(-4., 15., sign * dx) * cover
            # Relax the inside of the return where adjacent rings compress.
            fade = _ramp(417., 452., z) * _ramp(577., 513., z) * flex
            delta += (diffuse(obj.data, path, 5) - path) * fade[:, None]
        return delta

    _fit(obj, p, rig, "Medial plateau", 5, displacement)
    if obj["anatomy"] == "Sartorius":
        # In deep hip flexion the long, narrow faces at the inner edge
        # can fold over one another. Relax just that strip before skinning.
        band = _ramp(707., 729., z) * _ramp(800., 774., z) * _ramp(63., 43., abs(x))
        delta = (diffuse(obj.data, p, 2) - p) * band[:, None] * .42
        shape = key(obj, "Adductor crossing", p + delta)
        drive(shape, rig, "ThighControl" + side, "X", "min(1.,max(0.,(angle-1.85)*1.8))", "ZYX")


def _lateral_profile(p, raised, fascia, angle, rim):
    x, y, z = p.T
    sign = np.sign(x.mean())
    foot = z < (416. if fascia else 423.)
    y0, z0 = p[foot, 1:].mean(0)
    y1, z1 = raised[foot, 1:].mean(0)
    top = 634.
    mid = 31. if fascia else 50.
    t = np.clip((z - z0) / (top - z0), -.04, 1.)
    u = np.sin(np.deg2rad(angle / 2))
    # Carry each section along a line that turns gently toward the
    # condyle and meets the measured footprint of the tibia or fibula.
    power = 2.3 + .70 * u**4 if fascia else 1.68 + .53 * u**4
    arc = .30 + .46 * u**4 if fascia else .30
    q = raised.copy()
    q[:, 1] = mid + (y1 - mid) * (1. - t)**power
    q[:, 2] = z1 + (top - z1) * t * (1. - arc * (1. - t))
    dy = (y1 - mid) * power * (1. - t)**(power - 1.)
    dz = (top - z1) * (1. - arc + 2. * arc * t)
    theta = np.arctan2(dy, dz)
    if fascia:
        # Partially turn the band with the tangent. Taper the footprint and
        # keep the broad anterior edge seated over the lateral condyle.
        offset = (y - (y0 + (32. - y0) * t)) * (1. + .16 * _ramp(0., .25, t))
        theta *= .84
        q[:, 2] -= 10. * u**4 * _ramp(416., 454., z) * _ramp(562., 469., z)
        offset *= .68 + .32 * _ramp(414., 462., z)
        q[:, 1] -= u**3 * _ramp(414., 467., z) * _ramp(620., 545., z)
        q[:, 0] += sign * 4.5 * _ramp(481., 565., z) * _ramp(647., 587., z)
        q[:, 0] -= sign * 3.5 * _ramp(443., 416., z) * _ramp(37., 58., y)
        q[:, 0] += sign * .25 * np.minimum(0., offset) * _ramp(414., 470., z)
        q[:, 0] += sign * (1.5 + 5. * (1. - u**4)) * _ramp(417., 476., z) * _ramp(595., 508., z)
        # Roll the raised rear edge back onto the biceps. Let the
        # anterior lip glide toward the patella, superficial to the vasti.
        rear = _ramp(14., 49., y)
        wrap = _ramp(418., 467., z) * _ramp(635., 526., z)
        q[:, 0] -= sign * (13. - 3. * u**4) * rear * wrap * _ramp(116., 145., abs(x))
        lip = (1. - rear) * _ramp(422., 476., z) * _ramp(572., 476., z)
        q[:, 0] += sign * 5. * lip
        q[:, 1:] -= (9. * u * lip)[:, None]
    else:
        # Unbend the resting posterior bow before applying the new tangent.
        # The superficial belly still thickens as the knee closes.
        offset = y - np.interp(z, [z0, 450., 480., 535.], [y0, 63., 63., 55.])
        offset *= 1. - .17 * u**6
        q[:, 1] -= 4. * u * _ramp(423., 485., z)
        q[:, 1] += 7. * _ramp(446., 539., z) * _ramp(26., 67., y)
        q[:, 0] += sign * 1.5 * _ramp(423., 482., z)
        q[:, 0] -= sign * 4. * _ramp(105., 140., abs(x)) * _ramp(442., 512., z)
    q[:, 1] += offset * np.cos(theta)
    q[:, 2] += offset * np.sin(theta)
    # The deep fibres track the posterior edge of the femur. Ease toward
    # its support only where a positive gap opens beneath the tendon.
    posterior = np.interp(q[:, 2], *rim)
    depth = q[:, 1] - posterior
    slip = np.clip(depth, 0., 15.) * _ramp(422., 481., z) * _ramp(7., -15., offset)
    q[:, 1] -= .83 * slip
    delta = (q - raised) * _ramp(653., 529., z)[:, None]
    if fascia:
        delta[:, 0] += sign * 1.8 * u * _ramp(574., 638., z) * _ramp(734., 675., z)
    return delta


def lateral(obj, p, rig):
    """Fit the band and the biceps tendon over the posterior femoral rim."""
    fascia = obj["anatomy"] == "Iliotibial tract"
    mesh = bpy.data.objects["Femur." + obj["side"]].data
    x, y, z = _array(mesh.vertices, "co", 3, np.float32).T * 1000.
    levels = np.arange(460., 631., 10.)
    rear = [np.percentile(y[(np.abs(z - h) < 9.) & (np.abs(x) > 114.)], 95) for h in levels]

    # Lateral support for the tract, in the femur frame.
    condyle = (abs(x) > 124.) & (z < 506.)
    outer, front, height = abs(x[condyle]), y[condyle], z[condyle]

    def displacement(posed, angle):
        shift = _lateral_profile(p, posed, fascia, angle, (levels, rear))
        if fascia:
            # Fit a rounded support to the bone at the posed band. Ease
            # out of contact away from the rim and at the tibial footprint.
            mask = (p[:, 2] > 418.) & (p[:, 2] < 550.)
            q = posed[mask] + shift[mask]
            dy = q[:, 1, None] - front
            dz = q[:, 2, None] - height
            support = (outer - (dy**2 + dz**2) / 28.).max(axis=1)
            depth = support + 5. - abs(q[:, 0])
            weight = _ramp(418., 450., p[mask, 2]) * _ramp(550., 498., p[mask, 2])
            shift[mask, 0] += np.sign(q[:, 0]) * .38 * weight * (depth + np.hypot(2., depth))
        return shift

    _fit(obj, p, rig, "Lateral condyle", 4, displacement)
