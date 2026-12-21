"""Shared quadriceps tendon and the patellar ligament across the rolling knee."""

import bpy
import numpy as np

from attachments import _ramp
from skin_fit import posed_frame
from skin_keys import drive, key
from skin_legs import _blend
from skin_spans import install
from skin_torso import _to
from surfaces import _array

_LINES = (
    ("Rectus origin", "Trochanter.", (125, -23, 773), "Pelvis", (123, -36, 956)),
    ("Rectus femoris", "Femur.", (110, -31, 660), "Pelvis", (123, -36, 956)),
    ("Vastus lateralis", "Femur.", (144, 17, 829), "Patella.", (116, 10, 475)),
    ("Vastus intermedius", "Femur.", (135, 6, 836), "Patella.", (111, 14, 475)),
    ("Vastus medialis", "Femur.", (96, 41, 788), "Patella.", (94, 13, 470)),
    ("Patellar ligament", "Patella.", (106, 9, 433), "Tibia.", (109, 20, 381)),
)


def helpers(rig):
    install(rig, _LINES)


def weights(obj, p, rig):
    name = obj["anatomy"]
    side = "." + obj["side"].lower()
    z = p[:, 2]
    skin = {"Femur" + side: np.ones(len(z))}
    if name == "Rectus femoris":
        skin = _to(skin, "Span " + name + side, _blend(604., 907., z))
        skin = _to(skin, "Span Rectus origin" + side, .47 * _blend(717., 953., z))
    else:
        pull = _ramp(816., 659., z) * _ramp(521., 647., z)
        skin = _to(skin, "Span " + name + side, .22 * pull)

    if name in {"Vastus intermedius", "Vastus lateralis"}:
        skin = _to(skin, "Trochanter" + side, .57 * _blend(727., 838., z))

    skin = _to(skin, "Patella" + side, _blend(585., 474., z))
    if name == "Rectus femoris":
        skin = _to(skin, "Span Patellar ligament" + side, _blend(444., 416., z))
        skin = _to(skin, "Tibia" + side, _blend(391., 373., z))
    return skin


def _seat(line, z, femur):
    """Pull the shared tendon toward the sagittal outline of the condyles."""
    a = np.radians(np.arange(-10., 116., 2.))
    n = np.array([-np.cos(a), -np.sin(a)])
    support = (femur @ n).max(axis=0)
    clearance = line @ n - support
    distance = clearance.max(axis=1)
    # Blend the supporting normals across bony edges. Retain room for
    # the deep layer, increasing the allowance toward the thicker belly.
    w = np.exp((clearance - distance[:, None]) / 3.)
    normal = (w @ n.T) / w.sum(axis=1)[:, None]
    gap = distance - 10.5 - 4. * _ramp(521., 574., z)
    travel = .32 * (gap + np.hypot(2., gap)) * _ramp(586., 545., z)
    return line - normal * travel[:, None]


def _seat_edges(p, name, u):
    """Roll the free borders onto the sides of the femur as the belly thins."""
    x, y, z = p.T
    shift = np.zeros_like(p)
    width = abs(abs(x) - 106.)
    if name == "Rectus femoris":
        # Tuck the edges of the superficial belly over the two vasti.
        edge = _ramp(17., 39., width) * _ramp(550., 626., z) * _ramp(774., 683., z)
        shift[:, 1] = 7. * u * edge
        return shift

    # Release the deep margins from the patellar pull. The medial belly
    # meets sartorius earlier and extends lower on the condyle.
    medial = name == "Vastus medialis"
    pull = u * (2. - u) if medial else u
    edge = _ramp(476. if medial else 499., 552., z) * _ramp(638., 565., z)
    edge *= _ramp(9., 38., width) * _ramp(-19., 14., y)
    shift[:, 1] = (12. if medial else 8.) * pull * edge
    shift[:, 2] = 13. * pull * edge
    if medial:
        turn = _ramp(459., 489., z) * _ramp(571., 511., z)
        turn *= _ramp(8., 45., width)
        shift[:, 0] = np.sign(x) * 6. * pull * turn
    else:
        # Keep both lateral layers on the same sweep under the tract.
        turn = _ramp(511., 555., z) * _ramp(648., 567., z)
        turn *= _ramp(14., 37., width) * _ramp(-23., 7., y)
        shift[:, 0] = -np.sign(x) * 11. * u * turn
    return shift


def _knee(obj, p, rig, side):
    joint = "ShinControl" + side
    # Follow the upper pole of the patella around the trochlea. A cubic
    # guide joins its moving tangent to the straight quadriceps belly.
    _, y, z = p.T
    start = np.array([0., 475.])
    end = np.array([-23., 605.])
    t = np.clip((z - 475.) / 130., 0., 1.)[:, None]
    v = 1. - t

    def profile(a, b, c, d):
        value = v**3 * a + 3 * t * v**2 * b + 3 * t**2 * v * c + t**3 * d
        tangent = v**2 * (b - a) + 2 * t * v * (c - b) + t**2 * (d - c)
        angle = np.arctan2(tangent[:, 1], tangent[:, 0])
        return value, angle

    # Measure the motion on the actual armature to include the patellar
    # slide, both sides of the sculpt and the two control frames.
    rest, tangent = profile(start, start + (-7., 43.), end + (8., -43.), end)
    delta = p[:, 1:] - rest
    # Fit only the strip moving rigidly with the patella. The continuation
    # below the lower pole follows a separate span to the tibial tuberosity.
    pole = (z < 475.) & (z > 444.)
    fit = np.column_stack((p[pole], np.ones(pole.sum())))
    bone = bpy.data.objects["Femur" + side.upper()]
    femur = 1000. * _array(bone.data.vertices, "co", 3, np.float32)
    rim = femur[femur[:, 2] < 550., 1:]
    belly = _ramp(520., 610., z) * _ramp(797., 659., z)
    wing = _ramp(504., 551., z) * _ramp(606., 562., z)
    cap = _ramp(447., 484., z) * _ramp(512., 480., z) * _ramp(23., -8., y)
    samples = []
    for angle in (85., 170.):
        raised, inverse = posed_frame(obj, p, rig, {joint: (-angle, 0., 0.)})
        matrix = np.linalg.lstsq(fit, raised[pole], rcond=None)[0]
        origin = np.array([106. if side == ".l" else -106., *start, 1.]) @ matrix
        axis = (np.array([0., -7., 43., 0.]) @ matrix)[1:]
        u = angle / 170.
        # At full flexion the patellar tangent points away from the
        # femur. Turn it back at the distal rim before fitting contact.
        limit = rim[:, 1].min() - 9. - origin[2]
        guide = axis * (1. + .76 * u)
        guide[1] = np.maximum(guide[1], limit)
        line, heading = profile(origin[1:], origin[1:] + guide,
                                end + (8., -43. - 28. * u), end)
        line = _seat(line, z, rim)
        # Thin the tendon across the condyle, more on the inside of the
        # turn where preserving the full depth would fold the deep layers.
        scale = 1. - .36 * u * _ramp(475., 503., z) * _ramp(620., 550., z)
        scale -= .14 * u * _ramp(479., 507., z) * _ramp(540., 516., z) * _ramp(5., 27., y)
        c = np.cos(heading - tangent) * scale
        s = np.sin(heading - tangent) * scale
        line[:, 0] += delta[:, 0] * c - delta[:, 1] * s
        line[:, 1] += delta[:, 0] * s + delta[:, 1] * c
        displacement = np.zeros_like(p)
        displacement[:, 1:] = (line - raised[:, 1:]) * _ramp(475., 498., z)[:, None]
        displacement *= _ramp(621., 581., z)[:, None]
        # Distribute the patellar pull up the shaft and thin the front.
        # The deep wings stay against the sides of the distal femur.
        displacement[:, 1] += .20 * u * belly * np.maximum(0., 4. - y)
        displacement[:, 2] -= 15. * u * belly
        displacement[:, 1] += 10. * u * wing * _ramp(0., 31., y)
        # Take up the outer fold over the upper pole in deep flexion.
        displacement[:, 2] += 7. * u**2 * cap
        displacement += _seat_edges(p, obj["anatomy"], u)
        offset = np.einsum("nij,nj->ni", inverse, displacement)
        if obj["anatomy"] == "Rectus femoris":
            # The ligament span stretches between two moving insertions.
            # Bring its deep face back to the tibial rim, keeping a much
            # straighter superficial line. Above the patella the tendon
            # turns over the femoral condyles later in the movement.
            lower = _ramp(409., 422., z) * _ramp(445., 427., z)
            upper = _ramp(454., 481., z) * _ramp(534., 494., z)
            deep = _ramp(0., 20., y)
            offset[:, 1] += u * lower * (2.2 + 14.9 * deep)
            offset[:, 2] += u * lower * 3. * deep
            # Relieve compression where the span re-enters the tibial shaft.
            tuberosity = _ramp(381., 403., z) * _ramp(417., 405., z)
            offset[:, 1] -= 5.5 * u * tuberosity * deep
            offset[:, 1] += u**2 * upper * (1.6 + 8.6 * _ramp(-8., 9., y))
            # Spread the thinning over the full ligament and the front of
            # the patella. The deep surface keeps its own bony contacts.
            apron = _ramp(389., 423., z) * _ramp(472., 440., z)
            strain = u * (1.6 - .6 * u)
            offset[:, 1] += .32 * strain * apron * np.maximum(0., 16. - y)
        # Compress the common tendon together above the patella, leaving
        # room for the bony crest between the two stretched portions.
        above = _ramp(473., 496., z) * _ramp(577., 510., z)
        offset[:, 1] += .29 * u * above * np.maximum(0., 8. - y)
        samples.append(offset)

    # Interpolate the two fitted poses and the neutral sculpt in a single
    # quadratic. The input is the measured fraction of full knee flexion.
    u = "max(0.,-angle*.337034)"
    for tag, offset, expression in (("Patellar glide", samples[0], f"4*{u}*(1-{u})"),
                                    ("Condyle wrap", samples[1], f"{u}*(2*{u}-1)")):
        shape = key(obj, tag, p + offset)
        shape.slider_min = -.2
        drive(shape, rig, joint, "X", expression)


def _origin(obj, p, rig, side):
    joint = "ThighControl" + side
    sign = 1. if side == ".l" else -1.
    # In deep flexion the iliac anchor moves behind the shaft in the
    # femur frame. Guide the short upper fibres past the anterior surface
    # before letting them approach the moving attachment.
    bone = rig.data.bones[joint]
    frame = np.array(bone.matrix_local)
    x, y, z = p.T
    attach = np.array((sign * 123., -36., 956.))
    travel = np.clip((z - 600.) / 356., 0., 1.)
    tip = np.clip((z - 646.) / 310., 0., 1.)
    radius = y + 31. - 9. * _ramp(714., 833., z) + 14. * _ramp(866., 956., z)
    strength = _ramp(610., 756., z) * _ramp(963., 915., z)
    outer = _ramp(100., 142., np.abs(x))
    spread = _ramp(690., 832., z) * _ramp(965., 850., z)
    samples = []
    for angle in (90., 150.):
        raised, inverse = posed_frame(obj, p, rig, {joint: (angle, 0., 0.)})
        a = np.deg2rad(angle)
        c, s = np.cos(a), np.sin(a)
        rotation = frame[:3, :3] @ np.array(((1., 0., 0.), (0., c, -s), (0., s, c))) @ frame[:3, :3].T
        pivot = frame[:3, 3] * 1000.
        anchor = (attach - pivot) @ rotation + pivot
        target = p.copy()
        target[:, 0] += tip * (anchor[0] - attach[0])
        target[:, 1] = -32. + (anchor[1] + 32.) * tip**3 + 1.22 * radius
        # The lateral half follows the short tensor toward the crest.
        # The inner edge continues along the front of the femur.
        target[:, 1] += (8. + 19. * outer) * spread
        target[:, 2] += (10. + 15. * outer) * spread
        target[:, 2] += (anchor[2] - attach[2]) * travel**1.22
        target[:, 2] -= .006 * (anchor[1] + 32.) * tip**2 * radius
        shift = ((target - pivot) @ rotation.T + pivot - raised) * strength[:, None]
        samples.append(np.einsum("nij,nj->ni", inverse, shift))
    u = "max(0.,angle*.63661977)"
    for tag, delta, expression in (("Hip support", samples[0], f"max(0.,(1.666667-{u})*{u}*1.5)"),
                                   ("Iliac glide", samples[1], f"{u}*({u}-1.)*.9")):
        shape = key(obj, tag, p + delta)
        shape.slider_min = -.25
        drive(shape, rig, joint, "X", expression, "ZYX")


def correctives(obj, p, rig, weights):
    side = "." + obj["side"].lower()
    _knee(obj, p, rig, side)
    if obj["anatomy"] == "Rectus femoris":
        _origin(obj, p, rig, side)
    elif obj["anatomy"] in ("Vastus lateralis", "Vastus intermedius"):
        # Keep the deep lateral edge under the gliding iliotibial band.
        sign = 1. if side == ".l" else -1.
        x, y, z = p.T
        glide = _ramp(885., 785., z) * _ramp(634., 760., z)
        glide *= _ramp(87., 133., abs(x)) * _ramp(-19., 36., y)
        shape = key(obj, "Fascial glide", p + glide[:, None] * (-4. * sign, -12., 5.))
        drive(shape, rig, "ThighControl" + side, "X", "max(0.,min(1.,angle*.56))", "ZYX")
