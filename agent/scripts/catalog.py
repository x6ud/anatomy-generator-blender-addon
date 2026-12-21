"""Anatomical names for the mesh islands in the original ZBrush export."""

# The original object has no material or part names. Use the island order
# established in surfaces.py, including the copies of the third toe.
DUPLICATES = {180: 169, 181: 170, 182: 171, 202: 191, 203: 192, 204: 193}


def names():
    entries = {}

    def add(index, region, label):
        if index in entries:
            raise ValueError(f"Multiple assignments for {index}")
        entries[index] = region, label

    add(0, "Skull", "Cranium")
    add(18, "Skull", "Mandible")
    add(63, "Rib cage", "Costal arch 06-10.R")
    add(71, "Rib cage", "Costal arch 06-10.L")
    add(79, "Rib cage", "Sternum")
    add(138, "Pelvis", "Pelvis and sacrum")
    for region, ids in (("C", [30, 31, 36, 35, 34, 33, 32]),
                        ("T", [37, *range(48, 37, -1)]), ("L", [57, 56, 54, 51, 49])):
        for n, index in enumerate(ids, 1):
            add(index, "Spine", f"Vertebra {region}{n}")
    for i, level in zip((58, 55, 53, 52, 50), ("L1-L2", "L2-L3", "L3-L4", "L4-L5", "L5-S1")):
        add(i, "Spine", "Disc " + level)

    for left, suffix in ((True, ".L"), (False, ".R")):
        def pair(indices, region, labels):
            for i, label in zip(indices, labels, strict=True):
                add(i, region, label + suffix)

        for jaw, ids in (
            ("Upper", (26, 27, 28, 22, 13, 29, 14) if left else (24, 25, 20, 19, 12, 23, 21)),
            ("Lower", (16, 9, 17, 6, 8, 7, 10) if left else (11, 15, 4, 1, 3, 2, 5)),
        ):
            pair(ids, "Teeth", (f"{jaw} tooth {n}" for n in range(1, 8)))
        pair((60, 61, 81, 83, 84) if left else (59, 62, 80, 82, 85), "Arms",
             ("Clavicle", "Scapula", "Humerus", "Ulna", "Radius"))
        pair((76, 74, 73, 75, 72, 78, 77) if left else (68, 66, 65, 67, 64, 70, 69),
             "Rib cage", (f"Rib {n:02d}" for n in (1, 2, 3, 4, 5, 11, 12)))
        pair(range(112, 119) if left else range(86, 93), "Hands",
             ("Lunate", "Trapezium", "Trapezoid", "Capitate", "Hamate", "Triquetrum", "Scaphoid"))
        pair((139, 142, 143, 146) if left else (140, 141, 144, 145), "Legs",
             ("Femur", "Patella", "Tibia", "Fibula"))
        pair((148, 150, 156, 157, 158, 159, 160) if left else (147, 149, 151, 152, 153, 154, 155),
             "Feet", ("Talus", "Calcaneus", "Intermediate cuneiform", "Cuboid",
                      "Lateral cuneiform", "Medial cuneiform", "Navicular"))
    return entries


def label(index, bone, catalog):
    if index in catalog:
        return catalog[index]
    if 93 <= index <= 137 or 161 <= index <= 201:
        name = bone[:-1] + bone[-1].upper()
        name = name.replace(" hand ", " finger phalanx ").replace(" foot ", " toe phalanx ")
        return ("Hands" if index < 138 else "Feet"), name
    raise ValueError(f"Unknown island {index}")
