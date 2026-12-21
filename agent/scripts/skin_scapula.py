"""Scapular muscles on the mobile thorax of the Ecorche sculpt."""

import bpy
import numpy as np

import skin_spans
from attachments import _ramp
from skin_keys import drive, drive_length, key
from skin_torso import _bands, _mix, _spine, _to


# The sculpt's nine slips end along the lateral border of the blade.
# Each pair runs from its rib tip to the middle of the posterior edge (mm).
_SERRATUS = (
    ((75, -33, 1408), (153, 74, 1347)),
    ((92, -48, 1364), (149, 81, 1332)),
    ((101, -63, 1321), (148, 80, 1324)),
    ((103, -77, 1283), (144, 82, 1322)),
    ((111, -79, 1235), (144, 82, 1308)),
    ((115, -64, 1199), (143, 88, 1291)),
    ((124, -50, 1160), (135, 96, 1277)),
    ((123, -32, 1120), (135, 98, 1252)),
    ((128, -4, 1096), (130, 102, 1239)),
)

_RHOMBOID = (
    ("Rhomboid upper", "C7", (5, 68, 1500), "ScapulaBlade.", (56, 95, 1410)),
    ("Rhomboid middle", "T3", (6, 99, 1425), "ScapulaBlade.", (72, 107, 1352)),
    ("Rhomboid lower", "T6", (12, 109, 1358), "ScapulaBlade.", (94, 109, 1265)),
)


def helpers(rig):
    paired = tuple((f"Serratus {n}", f"Rib{n}-Start.", tip, "ScapulaBlade.", rear)
                   for n, (tip, rear) in enumerate(_SERRATUS, 1))
    skin_spans.install(rig, paired + _RHOMBOID)
    for n in range(1, 10):
        for side in (".l", ".r"):
            span = rig.pose.bones[f"Span Serratus {n}" + side]
            stretch = span.constraints["Muscle length"]
            stretch.volume = "VOLUME_XZX"
            stretch.bulge = .75


def _rhomboid(p, rig, side):
    x, _, z = p.T
    x = abs(x)
    column = _spine(rig, z, ("T7", "T6", "T5", "T4", "T3", "T2", "T1", "C7", "C6"), 46.)
    # The medial edge of the scapula slopes outwards below the spine.
    edge = 56. + .267 * (1410. - np.minimum(z, 1410.))
    u = np.clip((x - 4.) / (edge - 6.), 0., 1.)
    u *= _ramp(1555., 1410., z)
    line = z + 1.35 * x
    upper = np.clip((line - 1440.) / 60., 0., 1.)
    lower = np.clip((1440. - line) / 60., 0., 1.)
    spans = {"Span Rhomboid upper" + side: upper, "Span Rhomboid middle" + side: 1. - upper - lower,
             "Span Rhomboid lower" + side: lower}
    base = _mix(column, spans, u * .42)
    return _to(base, "ScapulaBlade" + side, u)


def _tip_weights(obj, p, n, side):
    # Pick up the actual shaft/cartilage blend underneath each tip.
    label = f"Rib {n:02d}" if n < 6 else "Costal arch 06-10"
    rib = bpy.data.objects[label + side.upper()]
    tip = p[obj["serratus_tip"]] * .001
    hit, _, _, face = rib.closest_point_on_mesh(tip)
    if not hit:
        raise ValueError("Missing serratus attachment on " + rib.name)
    ids = rib.data.polygons[face].vertices
    out = {}
    for i in ids:
        for g in rib.data.vertices[i].groups:
            name = rib.vertex_groups[g.group].name
            out[name] = out.get(name, 0.) + g.weight / len(ids)
    return out


def _serratus(obj, p, rig, side):
    n = int(obj["anatomy"].split()[-1])
    _, y, z = p.T
    names = [f"Rib{i}-Start" + side for i in range(9, 0, -1)]
    joints = np.array([rig.data.bones[b].tail_local for b in names]) * 1000.
    # Interpolate rib levels across the lateral wall using measured local
    # rise along the shafts, which is shallower than the posterior necks.
    slope = np.array([.92, .85, .79, .72, .65, .55, .52, .50, .55])
    levels = joints[:, 2:3] + np.maximum(0., y - joints[:, 1:2]) * slope[:, None]
    wall = dict(zip(names, _bands(z, levels, 56.), strict=True))
    tip = p[obj["serratus_tip"]]
    wall = _mix(_tip_weights(obj, p, n, side), wall, _ramp(7., 45., np.linalg.norm(p - tip, axis=1)))
    # Leave each anterior tooth on its rib. Let the posterior third slide
    # under the blade while sharing part of its excursion with latissimus.
    amount = .17 + .54 * _ramp(1240., 1345., z)
    amount *= _ramp(-30., 86., y)
    sheet = _to(wall, f"Span Serratus {n}" + side, amount)
    border = _ramp(29., 95., y) * (.04 + .32 * _ramp(1220., 1320., z))
    return _to(sheet, "ScapulaBlade" + side, border)


def weights(obj, p, rig):
    side = "." + obj["side"].lower()
    if obj["anatomy"] == "Rhomboid":
        return _rhomboid(p, rig, side)
    return _serratus(obj, p, rig, side)


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    if obj["anatomy"] != "Rhomboid":
        # As the shoulder protracts, roll the posterior ends underneath
        # the moving lateral border without disturbing the costal teeth.
        shoulder = "LeftShoulder" if side == ".l" else "RightShoulder"
        sign = 1. if side == ".l" else -1.
        amount = _ramp(-4., 74., p[:, 1]) * _ramp(1205., 1268., p[:, 2])
        q = p + amount[:, None] * (-6. * sign, -9., 0.)
        shape = key(obj, "Scapular glide", q)
        drive(shape, rig, shoulder, "Z", f"min(1.,max(0.,{-2.2 * sign}*angle))")

        # Tuck the highest posterior slips under the axillary fold as the
        # inferior angle rotates away from the ribs in a shrug.
        edge = _ramp(12., 83., p[:, 1]) * _ramp(1140., 1245., p[:, 2])
        q = p + edge[:, None] * (-13. * sign, -5., 0.)
        shrug = key(obj, "Axillary glide", q)
        drive(shrug, rig, shoulder, "X", "min(1.,max(0.,3.*angle-.58))")
        return

    # Scale thickness normal to the back as the lower fibres extend.
    # Preserve both the spinal and scapular attachments.
    x, y, z = p.T
    blade = weights["ScapulaBlade" + side]
    mask = _ramp(3., 22., abs(x)) * _ramp(1., .75, blade)
    plane = np.interp(z, [1270., 1320., 1360., 1410., 1465., 1510.],
                      [110., 111., 109., 95., 80., 66.])
    q = p.copy()
    q[:, 1] -= .66 * mask * (y - plane)
    shape = key(obj, "Rhomboid thickness", q)
    drive_length(shape, rig, "Span Rhomboid lower" + side, "1.62*(1.-1./max(.5,length_ratio))")
    shape.slider_min = -.35
