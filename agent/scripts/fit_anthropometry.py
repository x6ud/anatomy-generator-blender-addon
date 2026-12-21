"""Reproduce the add-on's allometry from ANSUR II MALE Public.csv (offline)."""

import csv
import math
import statistics
import sys


MEASURES = {
    "skull_size": "headcircumference",
    "neck_length": "stature-cervicaleheight",
    "neck_girth": "neckcircumference",
    "shoulder_width": "biacromialbreadth",
    "ribcage_width": "chestbreadth",
    "ribcage_depth": "chestdepth",
    "ribcage_height": "suprasternaleheight-tenthribheight",
    "waist_length": "tenthribheight-iliocristaleheight",
    "waist_width": "waistbreadth",
    "pelvis_width": "bicristalbreadth",
    "pelvis_depth": "buttockdepth",
    "pelvis_height": "iliocristaleheight-trochanterionheight",
    "upper_arm_length": "acromionradialelength",
    "forearm_length": "radialestylionlength",
    "upper_arm_girth": "bicepscircumferenceflexed",
    "forearm_girth": "forearmcircumferenceflexed",
    "hand_size": "handlength",
    "finger_length": "handlength-palmlength",
    "thigh_length": "trochanterionheight-lateralfemoralepicondyleheight",
    "shin_length": "lateralfemoralepicondyleheight-lateralmalleolusheight",
    "thigh_girth": "thighcircumference",
    "shin_girth": "calfcircumference",
    "foot_length": "footlength",
    "foot_width": "footbreadthhorizontal",
    "foot_height": "lateralmalleolusheight",
}


def fit(rows):
    for name, measure in MEASURES.items():
        top, _, bottom = measure.partition("-")
        pairs = [(float(r["stature"]), float(r[top]) - (float(r[bottom]) if bottom else 0.))
                 for r in rows]
        x, y = zip(*[(math.log(s), math.log(m)) for s, m in pairs if m > 0 and s > 0])
        exponent, _ = statistics.linear_regression(x, y)
        print(f"{name:20} {exponent:.4f}  n={len(x)}  {measure}")


if __name__ == "__main__":
    with open(sys.argv[1], newline="", encoding="cp1252") as source:
        fit(list(csv.DictReader(source)))
