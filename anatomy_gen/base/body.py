"""Continuous rest-space maps shared by the skeleton, muscle spans and surfaces."""

import numpy as np


HEIGHT = 1.75
# Exponents of measured dimensions on stature. See scripts/fit_anthropometry.py.
# Measurements of externally visible landmarks approximate internal segments.
EXPONENTS = {
    "skull_size": .2465, "neck_length": .6704, "neck_girth": .3247,
    "shoulder_width": .6296, "ribcage_width": .5559, "ribcage_depth": .5804,
    "ribcage_height": .8471, "waist_length": 1., "waist_width": .6797,
    "pelvis_width": .8267, "pelvis_depth": .5855, "pelvis_height": .8869,
    "upper_arm_length": 1.0645, "forearm_length": 1.0540,
    "upper_arm_girth": .4707, "forearm_girth": .5481,
    "hand_size": .8873, "finger_length": 1.0164,
    "thigh_length": 1.1863, "shin_length": 1.2330,
    "thigh_girth": .6077, "shin_girth": .5158,
    "foot_length": .8917, "foot_width": .5895, "foot_height": .9336,
}

# Sole, ankle, knee, femoral head, crest, costal margin, shoulder, chin, scalp.
# The lengths here and the blend zones below are measured on the 1750 mm asset.
LEVELS = np.array([0., 79., 467.1, 883.2, 1010., 1130., 1440., 1528., 1750.])
SEGMENTS = ("foot_height", "shin_length", "thigh_length", "pelvis_height",
            "waist_length", "ribcage_height", "neck_length", "skull_size")


def effective(params):
    # The rig supplies the common linear factor. Hold relative allometry at
    # the ends of the survey range for miniature and oversized characters.
    ratio = min(max(params["height"], 1.491), 1.993) / HEIGHT
    base = {k: ratio ** (b - 1.) for k, b in EXPONENTS.items()}
    mean = np.average([base[k] for k in SEGMENTS], weights=np.diff(LEVELS))
    scales = {k: base[k] / mean * params[k] for k in base}
    # Let the palm carry the fingers and the thorax carry the shoulders.
    scales["finger_length"] *= params["hand_size"]
    scales["shoulder_width"] *= params["ribcage_width"]
    return scales


def _ramp(a, b, x):
    u = np.clip((x - a) / (b - a), 0., 1.)
    # Most batches miss each narrow transition entirely. Keep constant
    # weights as scalars to avoid retaining millions of zeros and ones.
    if not u.any():
        return 0.
    if u.min() == 1.:
        return 1.
    return u * u * (3. - 2. * u)


def _mix(a, b, t):
    return a + (b - a) * t


def _profile(levels, scales):
    """Exact knot positions and monotone tangents for all samples on this chain."""
    positions = np.r_[0., np.cumsum(np.diff(levels) * scales)]
    tangents = np.r_[scales[0], 2 / (1 / scales[1:] + 1 / scales[:-1]), scales[-1]]
    # Blender surfaces use float32, while bind bone frames stay in float64.
    return {np.dtype(dtype): tuple(a.astype(dtype, copy=False) for a in (positions, scales, tangents))
            for dtype in (np.float32, np.float64)}


class _Height:
    """Hermite basis at immutable rest samples, with true joint breakpoints."""

    def __init__(self, z, levels):
        lengths = np.diff(levels)
        i = np.clip(np.searchsorted(levels, z) - 1, 0, len(lengths) - 1)
        self.interval = i[0] if len(i) and i.max() == i.min() else i
        dz = z - levels[i]
        t = np.clip(dz / lengths[i], 0., 1.)
        weight = lengths[i] * t * (1. - t)
        self.enter = (weight * (1. - t)).astype(z.dtype)
        self.exit = (-weight * t).astype(z.dtype)
        self.linear = (dz - self.enter - self.exit).astype(z.dtype)

    def __call__(self, profile):
        i = self.interval
        positions, scales, tangents = profile[self.linear.dtype]
        return positions[i] + self.linear * scales[i] + self.enter * tangents[i] + self.exit * tangents[i + 1]


class _Torso:
    def __init__(self, p, body):
        x, y, z = p.T
        self.height = _Height(z, body.levels)
        self.waist = _ramp(946., 1070., z)
        self.chest = _ramp(1050., 1210., z)
        self.shoulder = _ramp(1140., float(body.chain[0, 2]), z)
        self.neck = _ramp(1380., 1490., z)
        # The chin sits lower than the occipital attachment.
        self.head = _ramp(1445., 1530. + 78. * _ramp(-65., 70., y), z)
        self.center = _mix(24., 0., self.waist) + 30. * (self.neck - self.head)
        self.x, self.y = x.copy(), y - self.center

    def __call__(self, body):
        s = body.s
        upper = _mix(s["ribcage_width"], s["shoulder_width"], self.shoulder)
        width = _mix(_mix(s["pelvis_width"], s["waist_width"], self.waist), upper, self.chest)
        depth = _mix(s["pelvis_depth"], s["ribcage_depth"], self.chest)
        top = _mix(s["neck_girth"], s["skull_size"], self.head)
        return np.column_stack((self.x * _mix(width, top, self.neck),
                                self.center + self.y * _mix(depth, top, self.neck),
                                self.height(body.trunk)))


class _Legs:
    def __init__(self, p):
        x, y, z = p.T
        # Keep the existing turnout and move the whole leg with the socket.
        self.x, self.y = x.copy(), y.copy()
        self.sign = np.sign(x)
        self.dx = x - self.sign * np.interp(z, LEVELS[1:4], [120.8, 104., 87.6]).astype(p.dtype)
        self.dy = y - np.interp(z, LEVELS[1:4], [83., 57.6, 21.9]).astype(p.dtype)
        self.foot = _ramp(185., 80., z)
        self.thigh = _ramp(375., 565., z)
        self.shaft = _ramp(36., 145., abs(z - float(LEVELS[2])))

    def __call__(self, body):
        s = body.s
        radius = _mix(s["shin_girth"], s["thigh_girth"], self.thigh)
        radius = _mix(body.joint, radius, self.shaft)
        width = _mix(radius, s["foot_width"], self.foot)
        depth = _mix(radius, s["foot_length"], self.foot)
        offset = 87.6 * (s["pelvis_width"] - 1.)
        return (self.x + self.sign * offset + self.dx * (width - 1.),
                self.y + self.dy * (depth - 1.))


class _Arms:
    def __init__(self, p, body):
        a, b, c = body.chain.astype(p.dtype)
        x, y, z = p.T
        self.down = _Height(a[2] - z, body.arm_levels)
        u = np.clip((a[2] - z) / (a[2] - b[2]), 0., 1.)
        v = np.clip((b[2] - z) / (b[2] - c[2]), 0., 1.)
        self.sign = np.sign(x)
        self.dx = abs(x) - (a[0] + u * (b[0] - a[0]) + v * (c[0] - b[0]))
        self.dy = y - (a[1] + u * (b[1] - a[1]) + v * (c[1] - b[1]))
        self.upper = _ramp(1370., 1220., z)
        self.lower = _ramp(1190., 1050., z)
        self.hand = _ramp(945., 865., z)

    def __call__(self, body):
        s = body.s
        a, b, c = body.chain.astype(self.dx.dtype)
        origin = body.origin.astype(self.dx.dtype)
        down = self.down(body.arms)
        u = np.clip(down / (a[2] - b[2]), 0., s["upper_arm_length"])
        v = np.clip((down - s["upper_arm_length"] * (a[2] - b[2])) / (b[2] - c[2]), 0., s["forearm_length"])
        radius = _mix(1., s["upper_arm_girth"], self.upper)
        radius = _mix(radius, s["forearm_girth"], self.lower)
        radius = _mix(radius, s["hand_size"], self.hand)

        def section(delta, i):
            return origin[i] + u * (b[i] - a[i]) + v * (c[i] - b[i]) + radius * delta
        return self.sign * section(self.dx, 0), section(self.dy, 1), origin[2] - down


class Samples:
    """Precompute rest geometry shared by all slider values for this bone chain."""

    def __init__(self, points, arm, body):
        p = points * 1000.
        x, _, z = p.T
        # Share the axilla across subtools. Below it the distal arm must
        # never inherit pelvis or waist proportions, even on long tendons.
        outer = _ramp(124., 196., abs(x)) * _ramp(1440., 1340., z)
        blend = _mix(outer, arm.astype(points.dtype), _ramp(1335., 1278., z))
        self.torso = None if (blend == 1.).all() else _Torso(p, body)
        self.arm = self.legs = None
        if blend.any():
            self.arm_ids = np.flatnonzero(blend) if self.torso else slice(None)
            self.arm = _Arms(p[self.arm_ids], body)
            if self.torso:
                self.arm_w = blend[self.arm_ids]
        legs = (z < 885.) & ~arm
        if legs.any():
            self.leg_ids = np.flatnonzero(legs) if not legs.all() else slice(None)
            self.legs = _Legs(p[self.leg_ids])
            self.leg_w = _ramp(685., 885., z[self.leg_ids])

    def __call__(self, body):
        if not self.torso:
            return np.column_stack(self.arm(body)) * .001
        q = self.torso(body)
        if self.legs:
            legs = self.legs(body)
            for i in range(2):
                q[self.leg_ids, i] = _mix(legs[i], q[self.leg_ids, i], self.leg_w)
        if self.arm:
            arms = self.arm(body)
            for i in range(3):
                q[self.arm_ids, i] = _mix(q[self.arm_ids, i], arms[i], self.arm_w)
        return q * .001


class Body:
    """Work in millimetres internally. The public map takes armature-space metres."""

    def __init__(self, params, bind):
        self.s = {k: float(x) for k, x in effective(params).items()}
        foot, shin, thigh, *trunk = (self.s[k] for k in SEGMENTS)
        # The patellar track is in knee-local units. Keep the distal femur
        # and proximal tibia together, putting extra length into the shafts.
        ankle, knee, hip = LEVELS[1:4]
        self.joint = min(1., 1.6 * min(shin, thigh))
        self.levels = np.r_[0., ankle, knee - 60., knee, knee + 60., LEVELS[3:]]
        lower = shin + (shin - self.joint) * 60. / (knee - ankle - 60.)
        upper = thigh + (thigh - self.joint) * 60. / (hip - knee - 60.)
        self.chain = 1000. * np.array([bind["LeftArm"][:3], bind["LeftArm"][3:6],
                                       bind["LeftForeArm"][3:6]])
        self.trunk = _profile(self.levels, np.array([foot, lower, self.joint, self.joint, upper, *trunk]))
        shoulder = _Torso(self.chain[:1], self)
        self.origin = shoulder(self)[0]
        a, b, c = self.chain
        s = self.s
        # Share the proximal humerus with the chest. Put exaggerated arm
        # length in the free shaft, keeping the lat and pec out of the elbow.
        upper = s["upper_arm_length"]
        chest = s["ribcage_height"]
        proximal = min(1.18 * chest, 2. * chest * upper / (chest + upper))
        shaft = (upper - .4 * proximal) / .6
        self.arm_levels = np.array([0., .4 * (a[2] - b[2]), a[2] - b[2], a[2] - c[2], a[2] - 790., a[2] - 680.])
        lengths = np.array([proximal, shaft, s["forearm_length"], s["hand_size"], s["finger_length"]])
        self.arms = _profile(self.arm_levels, lengths)

    def __call__(self, points, arm):
        samples = Samples(points, arm, self)
        return samples(self)
