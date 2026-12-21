"""Shoulder girdle, humeral hinge and independent radioulnar rotation."""

from math import radians

from mathutils import Matrix, Vector


def _arm(r, prefix, side, sign, indices):
    clavicle, scapula, humerus, ulna, radius = indices

    def point(x, y, z):
        # Bilateral landmarks in mm on the 1.75 m, feet-grounded source.
        return Vector((sign * x, y, z)) * .001

    # Centroids of the contact patches at the sternum and the acromion.
    sternoclavicular = point(22.2, -28.5, 1450.5)
    acromion = point(170.5, 9.6, 1448.2)
    medial_edge = point(87, 95, 1400)
    # Sphere fitted to the humeral head facing the glenoid (24.6 mm radius).
    shoulder = point(179.85, 15.3, 1410.76)
    # Sagittal slices of the trochlea and capitulum define the flexion axis.
    elbow = point(205, 17.7, 1074.7)
    wrist = point(215, -3, 816)
    # Fit the axial line through cross-sections of the two heads and check
    # shaft clearance over the twist arc. The thumb points forward at rest,
    # placing neutral near the middle of the range.
    radial_head = point(227.2, 26.4, 1056)
    ulnar_head = point(213.7, 12.3, 826)

    def mirrored(lo, hi):
        return (lo, hi) if sign > 0 else (-hi, -lo)

    shoulder_ctrl = prefix + "Shoulder"
    scapula_ctrl = "Scapula." + side
    arm = prefix + "Arm"
    forearm = prefix + "ForeArm"
    r.bone(shoulder_ctrl, sternoclavicular, acromion, "Sternum-Offset",
           control=True, z_axis=(0, 0, 1),
           limits=((-10, 55), (-15, 15), mirrored(-30, 8)))
    r.bone(scapula_ctrl, acromion, medial_edge, shoulder_ctrl,
           control=True, connect=True, z_axis=(0, 0, 1),
           limits=((-55, 15), (-20, 20), (-25, 25)))
    r.bone(arm, shoulder, elbow, scapula_ctrl, control=True,
           x_axis=(-1, 0, 0), order="ZYX",
           limits=((-70, 180), mirrored(-110, 60), mirrored(-90, 165)))
    # Positive local Z points laterally on either side. The flexion signs
    # are mirrored so each wrist travels anteriorly (negative world Y).
    hinge = (sign, -.006, 0)
    flexion = mirrored(-140, 18)
    control = r.bone(forearm, elbow, wrist, arm, control=True, connect=True,
                     z_axis=hinge, order="YZX",
                     limits=((0, 0), (-90, 90), flexion))

    # The centred reference frame keeps the middle YZX angle inside
    # [-79, 79] across the entire arc, including bends past a right angle.
    centre = radians(sum(flexion) * .5)
    ref = control.matrix.to_3x3() @ Matrix.Rotation(centre, 3, "Z")
    pivot = "ElbowLimit." + side
    r.bone(pivot, elbow, elbow + ref.col[1] * .025, arm, deform=False,
           z_axis=ref.col[2])

    r.bone("Clavicle-X." + side, sternoclavicular, acromion, shoulder_ctrl,
           z_axis=(0, 0, 1))
    r.bone("ScapulaBlade." + side, acromion, medial_edge, scapula_ctrl,
           z_axis=(0, 0, 1))
    r.bone("Humerus." + side, shoulder, elbow, arm, x_axis=(-1, 0, 0))
    r.bone("Ulna." + side, elbow, wrist, arm, z_axis=hinge)
    r.bone("Radius." + side, radial_head, ulnar_head, "Ulna." + side,
           x_axis=(1, 0, 0))
    for island, label in ((clavicle, "Clavicle-X"), (scapula, "ScapulaBlade"),
                          (humerus, "Humerus"), (ulna, "Ulna"), (radius, "Radius")):
        r.bind(island, label + "." + side)

    def constraints(rig):
        poses = rig.pose.bones
        limit = poses[forearm].constraints["Joint limit"]
        limit.space_object = rig
        limit.space_subtarget = pivot
        limit.owner_space = "CUSTOM"
        limit.min_z -= centre
        limit.max_z -= centre

        # Aiming at the wrist ignores axial rotation of the control. The
        # ulna and radius inherit the same elbow bend from this one bone.
        bend = poses["Ulna." + side].constraints.new("DAMPED_TRACK")
        bend.name = "Elbow hinge"
        bend.target = rig
        bend.subtarget = forearm
        bend.head_tail = 1.
        bend.track_axis = "TRACK_Y"

        # Rotate around the two articular heads. The hand's deform chain
        # follows this offset axis instead of twisting about the wrist centre.
        twist = poses["Radius." + side].constraints.new("COPY_ROTATION")
        twist.name = "Pronation and supination"
        twist.target = rig
        twist.subtarget = forearm
        twist.space_object = rig
        twist.space_subtarget = pivot
        twist.owner_space = "LOCAL"
        twist.target_space = "CUSTOM"
        twist.euler_order = "YZX"
        twist.use_x = twist.use_z = False
        twist.use_y = True

    r.after(constraints)


def build(r):
    """Attach each arm to the moving upper sternum."""
    _arm(r, "Left", "l", 1, (60, 61, 81, 83, 84))
    _arm(r, "Right", "r", -1, (59, 62, 80, 82, 85))
