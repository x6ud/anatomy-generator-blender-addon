"""Let the latissimus and trapezius slide over the moving scapular bed."""

import bpy
import numpy as np

import skin_drape
from attachments import _ramp
from bind import positions
from skin_keys import rotation


def fit(parts):
    muscles = {(obj["anatomy"], obj["side"]): obj for obj in parts}
    for side, prefix in (("L", "Left"), ("R", "Right")):
        def muscle(name):
            return muscles[name, side]

        def bone(name):
            return bpy.data.objects[name + "." + side]

        arch = bone("Costal arch 06-10")
        ribs = [arch] + [bone(f"Rib {i:02d}") for i in range(2, 6)]
        blade = bone("Scapula")
        controls = ("Spine1", prefix + "Shoulder", "Scapula." + side.lower())
        bed = [arch, blade, muscle("Infraspinatus"), muscle("Rhomboid")]

        # The rhomboid is exposed between the two sheets. Support this
        # layer first, while leaving its insertion on the inferior angle.
        rhomboid = muscle("Rhomboid")
        p = positions(rhomboid)
        x, y, z = p.T
        free = _ramp(3., 41., abs(x)) * _ramp(1475., 1390., z) * _ramp(57., 86., y)
        angle = np.column_stack((abs(x) - 93., y - 108., z - 1265.))
        free *= _ramp(2., 32., np.linalg.norm(angle, axis=1))
        axis = np.column_stack((.26 * x, np.full_like(y, 105.), np.zeros_like(z)))
        skin_drape.install(rhomboid, ribs, axis, 1.14 * free, 12., steps=10, limit=31.,
                           name="Medial rib support", controls=controls, rms=True)

        trap = muscle("Trapezius")
        x, y, z = positions(trap).T
        # Preserve the exposed ridge of the scapular spine, and let the
        # thinner caudal edge drape across the blade and rhomboid.
        medial = 43. * _ramp(111., 77., abs(x))
        free = _ramp(5., 32., abs(x)) * _ramp(1410., 1379., z - medial) * _ramp(68., 95., y)
        axis = np.column_stack((.30 * x / 95., y / 125., np.zeros_like(z)))
        _drape(trap, bed + ribs[1:], axis, free, 16., "Scapular drape", controls, .28)

        lat = muscle("Latissimus dorsi")
        x, y, z = positions(lat).T
        lateral = abs(x)
        free = _ramp(1115., 1170., z) * _ramp(1301., 1266., z) * _ramp(0., 32., lateral)
        free *= (.92 + .08 * _ramp(29., 73., y))
        free *= 1. - .18 * _ramp(155., 181., lateral) * _ramp(1215., 1276., z)
        # The visible side turns anterolaterally under the inferior
        # angle. A posterior ray there would push *into* the blade.
        lip = _ramp(125., 172., lateral) * _ramp(128., 74., y) * _ramp(1100., 1220., z)
        axis = np.column_stack((.74 * x / 155., y / 105. - 1.74 * lip, -.51 * lip))
        # The inferior angle bears on a narrow area of the rolled edge.
        # Restore pressure lost to diffusion, stopping short of the tendon.
        rim = _ramp(157., 184., lateral) * _ramp(87., 45., y)
        free *= 1. + .86 * rim * _ramp(1165., 1222., z) * _ramp(1297., 1255., z)
        slips = [muscle(f"Serratus anterior slip {n}") for n in range(4, 10)]
        targets = bed + ribs[-2:] + [muscle("Teres major")] + slips
        _drape(lat, targets, axis, free, 15. + 4. * lip, "Axillary drape",
               controls + (prefix + "Arm", "Spine", "LowerBack"), .52)


def _drape(obj, bed, axis, free, thickness, label, controls, preload):
    driver = skin_drape.install(obj, bed, axis, 1.09 * free, thickness, steps=26, limit=31.,
                                name=label, controls=controls, preload=preload, rms=True)
    # With the blade fully raised the latissimus has already been pulled
    # around the inferior angle. Do not turn its short lip inside out.
    rotation(driver, obj.parent, "lift", controls[1], "X")
    rotation(driver, obj.parent, "tilt", controls[2], "X")
    driver.expression += "*min(1.,max(0.,(1.36-1.25*lift+.57*min(0.,tilt))*2.4))"
