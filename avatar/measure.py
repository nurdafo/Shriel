"""Tape measurements of a body mesh, independent of its topology.

The same code measures the old MakeHuman avatar and a new SMPL-X avatar: nothing
here depends on vertex numbering, skinning weights or a template. Everything is
found from plane sections of the surface.

Input convention
    vertices (N,3) float, METRES, +Y up, person faces +Z, person's left = +X.
    faces (M,3) int (triangles). The mesh should be closed or nearly closed.
    The module re-zeroes Y so the lowest vertex is the floor. Expected pose:
    standing A-pose (arms 30-50 degrees off the torso, feet apart).
Output
    centimetres. Levels are reported as cm above the floor and as a fraction of
    the height. Points in `landmarks` / `slices` are metres in the mesh frame
    (X, Z as given, Y above the floor).

Girth algorithm (the part a differentiable re-implementation must copy)
    1. Plane y = level. Every mesh edge (a, b) with y_a <= level < y_b (or the
       reverse) gives one point  p = v_a + t (v_b - v_a),  t = (level - y_a) /
       (y_b - y_a).
    2. Neighbouring triangles link these points into closed loops. The torso
       loop is the largest loop that contains the body axis x = x_center (below
       the crotch there is none: the hip tape then runs around both leg loops).
       Arm loops are other loops and are simply left out. If an arm is fused
       with the torso at that level (level above the armpit, or arms touching),
       the loop is clipped to  x_lo <= x <= x_hi  (the armpit x-limits) and
       `fused: True` is reported.
    3. Project the points to (x, z), take the 2D convex hull, sum the hull edge
       lengths: this is the tape ("hull"). The perimeter of the loop itself is
       returned as "raw".
    For PyTorch: call `measure_rings` (or `girth_ring`) to get, per girth, the
    level, the edge list (a, b) of the torso loop and the x-limits; recompute
    t and p from the current vertices, drop points outside the x-limits, take
    the hull indices with scipy on the detached points and sum the edge lengths
    of p[hull]. Refresh the rings every few iterations because the set of
    crossing edges changes as the shape moves.

Definitions (all levels are found the same way on every mesh)
    height      max Y - min Y.
    crotch      highest level where the section is still two leg loops.
    armpit L/R  top of the longest unbroken run of levels where the arm is a
                loop of its own; its x is the middle of the last gap between
                arm and torso.
    neck        level of the narrowest section between 0.80 H and 0.93 H.
    neck-shoulder point (SNP)  going down from the neck, the first point of the
                frontal outline that turns through 45 degrees (neck -> shoulder).
    C7          back surface on the body axis at the SNP level (+-1.5 cm; pass
                landmarks['c7'] when a model joint is available).
    shoulder point  in the frontal plane: F = foot of the armpit point on the
                upper-arm axis (line through the centroids of the arm loops
                0.015-0.05 H below the armpit); the point 0.25 arm radius above
                F on the axis marks the edge of
                the acromion; the shoulder point is the top of the body outline
                at that x. Falls back to the corner of the outline when the arm
                is not a separate loop.
    bust        bust point level = maximum front protrusion (mean of both
                sides) inside 0.67-0.77 H and at most 0.03 H above the armpits.
                It must be an interior maximum (a belly that is further forward
                at the bottom of the band is ignored), else the fixed level
                0.72 H is used. The girth is the largest hull girth within
                +-0.015 H of that level.
                Bust points = most forward point of each side at that level;
                if the chest is one bulge peaking on the axis there is none:
                bustSpan is None and the front lengths use the surface point
                0.055 H off the axis.
    underbust   the breast fold under the bust points: first local minimum of
                the front profile below the bust (never lower than 0.02 H above
                the waist), else the knee of that profile, else 0.04 H below
                the bust.
    waist       natural waist. Searched inside 0.585-0.665 H, independently of
                the underbust: the level of minimum hull girth if that minimum is
                interior and clear (>= 0.5 % below both ends of the band), else
                the level of minimum frontal width under the same test, else the
                fixed anatomical level 0.62 H. A minimum sitting on the edge of
                the band is never accepted: on a figure such as 100/92/102 that
                edge is the rib cage right under the bust, not the waist.
    hip         largest hull girth within +-0.025 H of the buttock apex (most
                rearward point of the section between crotch/0.455 H and 0.57 H).
    thigh       largest hull girth of the left leg loop just under the crotch.
    knee        left leg loop at 0.28 H (fixed level).
    upperArm    largest girth of the left arm, plane perpendicular to the arm
                axis, 0.02-0.07 H below the armpit along the axis.
    shoulders   taut arc from shoulder point to shoulder point across the back
                through C7 (plane through the three points). `shouldersStraight`
                is the straight distance.
    backWidth   taut arc across the back between the armpit x-limits, 0.015 H
                above the armpits.
    backLength  C7 to the waist level down the middle of the back, taut (the
                tape bridges the hollow of the back).
    bustHeight  neck-shoulder point to the bust point over the surface, taut.
    frontLength bustHeight continued from the bust point straight down to the
                waist level, taut. Mean of left and right.
    bustSpan    straight distance between the two bust points.
    inseam      height of the crotch above the floor (vertical).

`landmarks` (optional) overrides the geometric guesses. Values are metres in the
INPUT frame: a Y level (float) or a 3D point. Keys: crotch_y, neck_y, c7,
shoulder_l, shoulder_r, armpit_l, armpit_r, snp_l, snp_r, bust_l, bust_r,
bust_y, underbust_y, waist_y, hip_y, knee_y.
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.spatial import ConvexHull

__all__ = ['measure_body', 'measure_levels', 'measure_rings', 'girth_at_level', 'girth_ring',
           'level_of', 'load_mesh', 'format_table', 'MEASURES']

MEASURES = ['height', 'bust', 'underbust', 'waist', 'hip', 'thigh', 'knee', 'upperArm', 'shoulders',
            'shouldersStraight', 'backWidth', 'backLength', 'frontLength', 'bustHeight', 'bustSpan', 'inseam']
GIRTHS = ['bust', 'underbust', 'waist', 'hip', 'thigh', 'knee', 'upperArm']

# Search bands and fixed levels, as fractions of the height.
BUST_BAND = (.67, .77)
BUST_FIXED = .72
BUST_HALF_ZONE = .015
UNDERBUST_DROP = (.015, .085)
UNDERBUST_FIXED_DROP = .04
WAIST_BAND = (.585, .665)
WAIST_FIXED = .62
HIP_BAND = (.455, .57)
HIP_FIXED = .52
HIP_HALF_ZONE = .025
KNEE_FIXED = .28
NECK_BAND = (.80, .93)
STEP = .0025          # scan step, fraction of the height
CLEAR_MINIMUM = .005  # a waist minimum must be this far (relative) below both band ends
SHOULDER_UP = .25     # shoulder point above the foot of the armpit point on the arm axis, in arm radii
BUST_HALF_SPAN = .055 # fallback offset of a bust point from the body axis when none is distinct


# ----- 2D helpers ---------------------------------------------------------------------------
def _area_centroid(p):
    x, y = p[:, 0], p[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    c = x * y2 - x2 * y
    area = c.sum() / 2
    if abs(area) < 1e-14:
        return 0., p.mean(0)
    return abs(area), np.array([((x + x2) * c).sum(), ((y + y2) * c).sum()]) / (6 * area)


def _perimeter(p):
    return float(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1).sum()) if len(p) > 1 else 0.


def _hull_indices(p):
    """Indices of the convex hull of 2D points, counter-clockwise."""
    if len(p) < 3:
        return np.arange(len(p))
    try:
        return ConvexHull(p).vertices
    except Exception:  # collinear points
        d = p - p.mean(0)
        axis = np.linalg.svd(d, full_matrices=False)[2][0]
        s = d @ axis
        return np.array([int(s.argmin()), int(s.argmax())])


def _inside(poly, q):
    x, y = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cond = (y > q[1]) != (y2 > q[1])
    if not cond.any():
        return False
    xi = x[cond] + (q[1] - y[cond]) * (x2[cond] - x[cond]) / (y2[cond] - y[cond])
    return bool(np.count_nonzero(xi > q[0]) % 2)


def _line_hits(poly, origin, direction):
    """Sorted parameters u where the line origin + u * direction crosses the closed polygon."""
    normal = np.array([-direction[1], direction[0]])
    s = (poly - origin) @ normal
    s2 = np.roll(s, -1)
    cross = (s > 0) != (s2 > 0)
    if not cross.any():
        return np.zeros(0)
    p, q = poly[cross], np.roll(poly, -1, axis=0)[cross]
    t = (s[cross] / (s[cross] - s2[cross]))[:, None]
    return np.sort((p + (q - p) * t - origin) @ direction)


def _clip_x(poly, idx, lo, hi):
    """Clip a closed polygon to lo <= x <= hi. idx follows the points; new points get -1."""
    for sign, lim in ((1., lo), (-1., hi)):
        if lim is None or not len(poly):
            continue
        inside = sign * (poly[:, 0] - lim) >= 0
        if inside.all():
            continue
        out_p, out_i = [], []
        n = len(poly)
        for i in range(n):
            j = (i + 1) % n
            if inside[i]:
                out_p.append(poly[i])
                out_i.append(idx[i])
            if inside[i] != inside[j]:
                t = (lim - poly[i, 0]) / (poly[j, 0] - poly[i, 0])
                out_p.append(poly[i] + t * (poly[j] - poly[i]))
                out_i.append(-1)
        poly, idx = np.array(out_p).reshape(-1, 2), np.array(out_i, int)
    return poly, idx


def _taut(points, upper):
    """Taut tape over 2D points sorted by the first coordinate: upper or lower hull chain."""
    pts = points[np.lexsort((points[:, 1], points[:, 0]))]
    sign = 1. if upper else -1.
    chain = []
    for q in pts:
        while len(chain) > 1:
            a, b = chain[-2], chain[-1]
            if sign * ((b[0] - a[0]) * (q[1] - a[1]) - (b[1] - a[1]) * (q[0] - a[0])) >= 0:
                chain.pop()
            else:
                break
        chain.append(q)
    # Points sharing the first or last abscissa make an end run straight across: not tape.
    while len(chain) > 2 and abs(chain[-1][0] - chain[-2][0]) < 1e-9:
        chain.pop()
    while len(chain) > 2 and abs(chain[0][0] - chain[1][0]) < 1e-9:
        chain.pop(0)
    chain = np.array(chain)
    return float(np.linalg.norm(np.diff(chain, axis=0), axis=1).sum()), chain


# ----- mesh and sections ----------------------------------------------------------------------
class _Loop:
    __slots__ = ('p3', 'uv', 'a', 'b', 'closed', 'area', 'c', 'lo', 'hi')

    def __init__(self, p3, uv, a, b, closed):
        self.p3, self.uv, self.a, self.b, self.closed = p3, uv, a, b, closed
        self.area, self.c = _area_centroid(uv)
        self.lo, self.hi = uv.min(0), uv.max(0)


class _Mesh:
    """Welded triangle mesh with the floor at y = 0 and plane sections as loops."""

    def __init__(self, vertices, faces):
        v = np.array(vertices, float)
        f = np.array(faces, np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
            raise ValueError('vertices must be (N,3) and faces (M,3)')
        # Weld duplicated positions (UV seams) so sections come out as closed loops.
        key = np.round(v / 1e-6).astype(np.int64)
        _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inverse = inverse.ravel()
        self.orig = first                       # welded id -> original vertex id
        v, f = v[first], inverse[f]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        self.y0 = float(v[:, 1].min())
        v[:, 1] -= self.y0
        self.v, self.f = v, f
        self.H = float(v[:, 1].max())
        n = len(v)
        e = np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        uniq, inv = np.unique(e[:, 0] * n + e[:, 1], return_inverse=True)
        self.edges = np.column_stack((uniq // n, uniq % n))
        self.face_edges = inv.reshape(-1, 3)    # edge ids of (v0v1, v1v2, v2v0)
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        u, w = b - a, c - a
        det = u[:, 0] * w[:, 2] - u[:, 2] * w[:, 0]
        self._ray = (a, u, w, np.abs(det) > 1e-14, 1 / np.where(np.abs(det) > 1e-14, det, 1.))

    def points(self, normal, d):
        """Plane/edge intersection points (K,3) and their edges (a, b) (welded ids)."""
        s = self.v @ normal - d
        above = s > 0
        a, b = self.edges.T
        cross = above[a] != above[b]
        a, b = a[cross], b[cross]
        t = (s[a] / (s[a] - s[b]))[:, None]
        return self.v[a] * (1 - t) + self.v[b] * t, a, b

    def loops(self, normal, d, eu, ev):
        """Section loops of the plane normal . p = d, with 2D coordinates (p . eu, p . ev)."""
        s = self.v @ normal - d
        above = s > 0
        fa = above[self.f]
        count = fa.sum(1)
        tri = np.flatnonzero((count == 1) | (count == 2))
        if not len(tri):
            return []
        fa = fa[tri]
        cross = fa != np.roll(fa, -1, axis=1)            # exactly two of the three edges
        pick = np.argsort(~cross, axis=1, kind='stable')[:, :2]
        rows = np.arange(len(tri))
        e1, e2 = self.face_edges[tri][rows, pick[:, 0]], self.face_edges[tri][rows, pick[:, 1]]
        used, inv = np.unique(np.r_[e1, e2], return_inverse=True)
        n1, n2 = inv[:len(tri)], inv[len(tri):]
        a, b = self.edges[used].T
        t = (s[a] / (s[a] - s[b]))[:, None]
        pts = self.v[a] * (1 - t) + self.v[b] * t
        neighbours = [[] for _ in range(len(used))]
        for p, q in zip(n1.tolist(), n2.tolist()):
            neighbours[p].append(q)
            neighbours[q].append(p)
        seen = [False] * len(used)
        out = []
        starts = [i for i, nb in enumerate(neighbours) if len(nb) == 1] + list(range(len(used)))
        for start in starts:
            if seen[start]:
                continue
            path, cur = [start], start
            seen[start] = True
            while True:
                nxt = next((c for c in neighbours[cur] if not seen[c]), None)
                if nxt is None:
                    break
                seen[nxt] = True
                path.append(nxt)
                cur = nxt
            if len(path) < 3:
                continue
            ids = np.array(path)
            p3 = pts[ids]
            out.append(_Loop(p3, np.column_stack((p3 @ eu, p3 @ ev)), a[ids], b[ids], start in neighbours[cur]))
        return out

    def ray_y(self, x, z):
        """Sorted Y of every crossing of the vertical line through (x, z) with the surface."""
        a, u, w, ok, idet = self._ray
        dx, dz = x - a[:, 0], z - a[:, 2]
        s = (dx * w[:, 2] - dz * w[:, 0]) * idet
        t = (u[:, 0] * dz - u[:, 2] * dx) * idet
        hit = ok & (s >= -1e-9) & (t >= -1e-9) & (s + t <= 1 + 1e-9)
        return np.sort(a[hit, 1] + s[hit] * u[hit, 1] + t[hit] * w[hit, 1])


_UP = np.array([0., 1., 0.])
_EX = np.array([1., 0., 0.])
_EZ = np.array([0., 0., 1.])


class _Level:
    __slots__ = ('y', 'central', 'left', 'right')

    def __init__(self, y, central, left, right):
        self.y, self.central, self.left, self.right = y, central, left, right

    def side(self, s):
        """Largest loop of its own on the person's left (s = +1) or right (s = -1)."""
        loops = self.left if s > 0 else self.right
        return max(loops, key=lambda l: l.area) if loops else None


# ----- the body -------------------------------------------------------------------------------
class _Body:
    def __init__(self, vertices, faces, landmarks=None, sex='female'):
        self.mesh = _Mesh(vertices, faces)
        self.H = H = self.mesh.H
        if H <= 0:
            raise ValueError('mesh has no height')
        self.sex = sex
        self.given = dict(landmarks or {})
        self.step = STEP * H
        self.min_area = 1e-4 * H * H            # 2.8 cm2 at 1.67 m: fingers and toes drop out
        self.cache = {}
        self.warnings = []
        self.method = {}
        self.lm = {}                            # landmarks found, metres, mesh frame
        if not .5 < H < 2.5:
            self.warnings.append(f'height {H:.3f} m is not a human height in metres: check the units')
        # Body axis: centroid of the largest loop around the waist.
        cs = []
        for fr in (.56, .58, .60, .62):
            loops = self.mesh.loops(_UP, fr * H, _EX, _EZ)
            if loops:
                cs.append(max(loops, key=lambda l: l.area).c)
        if not cs:
            raise ValueError('no section through the torso: is +Y up?')
        self.xc, self.zc = (float(c) for c in np.mean(cs, axis=0))
        # Toes point forward: the soles must reach further to +Z than to -Z from the ankles.
        feet = self.mesh.v[self.mesh.v[:, 1] < .02 * H]
        ankles = [l.c[1] for l in self.mesh.loops(_UP, .06 * H, _EX, _EZ)]
        if len(feet) > 20 and ankles:
            mid = float(np.mean(ankles))
            if feet[:, 2].max() - mid < .8 * (mid - feet[:, 2].min()):
                self.warnings.append('the feet point to -Z: the mesh seems to face backwards (front/back measures swap)')
        self._landmarks()

    # -- sections ---------------------------------------------------------------------------
    def level(self, y):
        key = int(round(y * 1e5))
        hit = self.cache.get(key)
        if hit is None:
            loops = [l for l in self.mesh.loops(_UP, y, _EX, _EZ) if l.area >= self.min_area]
            loops.sort(key=lambda l: -l.area)
            keep = []
            for l in loops:                     # drop inner surfaces (mouth, eyes)
                if not any(_inside(k.uv, l.uv[0]) and _inside(k.uv, l.c) for k in keep):
                    keep.append(l)
            m = .01 * self.H
            central = next((l for l in keep if l.lo[0] < self.xc - m and l.hi[0] > self.xc + m), None)
            rest = [l for l in keep if l is not central]
            hit = _Level(y, central, [l for l in rest if l.c[0] > self.xc], [l for l in rest if l.c[0] <= self.xc])
            self.cache[key] = hit
        return hit

    def grid(self, lo, hi):
        k0, k1 = int(np.ceil(lo / self.step - 1e-9)), int(np.floor(hi / self.step + 1e-9))
        return np.arange(k0, k1 + 1) * self.step

    def _given_y(self, name):
        v = self.given.get(name)
        if v is None:
            return None
        v = np.asarray(v, float).ravel()
        return float(v[0] if v.size == 1 else v[1]) - self.mesh.y0

    def _given_p(self, name):
        v = self.given.get(name)
        if v is None or np.size(v) != 3:
            return None
        p = np.asarray(v, float).ravel().copy()
        p[1] -= self.mesh.y0
        return p

    def _bisect(self, lo, hi, test, rounds=10):
        """test(lo) is True, test(hi) is False: returns the highest y found where test holds."""
        for _ in range(rounds):
            mid = .5 * (lo + hi)
            if test(mid):
                lo = mid
            else:
                hi = mid
        return lo

    # -- landmarks --------------------------------------------------------------------------
    def _landmarks(self):
        H = self.H
        # Crotch.
        self.crotch = self._given_y('crotch_y')
        if self.crotch is None:
            two_legs = lambda y: (lambda L: L.central is None and bool(L.left) and bool(L.right))(self.level(y))
            ys = [y for y in self.grid(.30 * H, .60 * H) if two_legs(y)]
            if ys:
                self.crotch = self._bisect(ys[-1], ys[-1] + self.step, two_legs)
                self.method['crotch'] = 'highest section that is still two leg loops'
            else:
                self.warnings.append('legs are not separate loops: crotch not found, pelvis band starts at 0.455 H')
                self.method['crotch'] = 'not found'
        else:
            self.method['crotch'] = 'landmark'
        # Armpits and upper-arm axes.
        self.armpit, self.arm_axis, self.arm_low = {}, {}, {}
        for s, tag in ((1, 'l'), (-1, 'r')):
            self.armpit[s], self.arm_axis[s] = self._armpit(s, tag)
        ys = [p[1] for p in self.armpit.values() if p is not None]
        self.armpit_y = float(np.mean(ys)) if ys else None
        # Neck.
        self.neck = self._given_y('neck_y')
        if self.neck is None:
            ys = [y for y in self.grid(NECK_BAND[0] * H, NECK_BAND[1] * H) if self.level(y).central is not None]
            if ys:
                widths = [self.level(y).central.hi[0] - self.level(y).central.lo[0] for y in ys]
                self.neck = float(ys[int(np.argmin(widths))])
                self.method['neck'] = 'narrowest section between 0.80 H and 0.93 H'
        else:
            self.method['neck'] = 'landmark'
        self.snp = {s: self._snp(s, tag) for s, tag in ((1, 'l'), (-1, 'r'))}
        self.c7 = self._c7()
        self.shoulder = {s: self._shoulder(s, tag) for s, tag in ((1, 'l'), (-1, 'r'))}
        for name, p in (('crotch', None if self.crotch is None else [self.xc, self.crotch, self.zc]),
                        ('armpit_l', self.armpit[1]), ('armpit_r', self.armpit[-1]),
                        ('snp_l', self.snp[1]), ('snp_r', self.snp[-1]), ('c7', self.c7),
                        ('shoulder_l', self.shoulder[1]), ('shoulder_r', self.shoulder[-1])):
            if p is not None:
                self.lm[name] = [float(c) for c in p]

    def _armpit(self, s, tag):
        H = self.H
        point = self._given_p('armpit_' + tag)

        def arm(y):
            L = self.level(y)
            a = L.side(s) if L.central is not None else None
            return a if a is not None and a.area >= 2e-4 * H * H else None

        # The arm is the longest unbroken run of levels with a loop of its own on this side
        # (shoulder caps that rise above the hollow next to the neck make a short run higher up).
        ys, run = [], []
        for y in self.grid(.50 * H, .86 * H):
            if arm(y) is not None:
                run.append(y)
                if len(run) > len(ys):
                    ys = list(run)
            else:
                run = []
        self.arm_low[s] = ys[0] if ys else None
        if point is None and len(ys) >= 8 and ys[-1] >= .66 * H:
            y = self._bisect(ys[-1], ys[-1] + self.step, lambda q: arm(q) is not None)
            L = self.level(y)
            torso_edge = L.central.hi[0] if s > 0 else L.central.lo[0]
            arm_edge = arm(y).lo[0] if s > 0 else arm(y).hi[0]
            k = int(np.argmax(s * L.central.uv[:, 0]))
            point = np.array([.5 * (torso_edge + arm_edge), y, L.central.uv[k, 1]])
            self.method['armpit_' + tag] = ('top of the longest run of levels where the arm is a separate loop; '
                                            'x = middle of the last gap')
        elif point is not None:
            self.method['armpit_' + tag] = 'landmark'
        else:
            self.method['armpit_' + tag] = 'not found (arm never a separate loop above 0.66 H)'
            self.warnings.append(f'armpit_{tag} not found: arms are fused with the torso; '
                                 'girths fall back to the thickness valley between arm and torso')
        axis = None
        if point is not None:
            # Upper arm only: lower down the forearm may bend away from the axis.
            rows = [(arm(y), y) for y in self.grid(point[1] - .05 * H, point[1] - .015 * H)]
            rows = [(a, y) for a, y in rows if a is not None]
            if len(rows) >= 5:
                c = np.array([[a.c[0], y, a.c[1]] for a, y in rows])
                p0 = c.mean(0)
                d = np.linalg.svd(c - p0, full_matrices=False)[2][0]
                d = d * np.sign(d[1])
                r = float(np.median([np.sqrt(a.area * abs(d[1]) / np.pi) for a, _ in rows]))
                axis = (p0, d, r)
        return point, axis

    def _snp(self, s, tag):
        """Neck-shoulder point: first 45-degree turn of the frontal outline below the neck."""
        given = self._given_p('snp_' + tag)
        if given is not None:
            self.method['snp_' + tag] = 'landmark'
            return given
        if self.neck is None:
            return None
        H = self.H
        f = .001 * H

        def edge(y):
            c = self.level(y).central
            return None if c is None else s * ((c.hi[0] if s > 0 else c.lo[0]) - self.xc)

        y = self.neck
        while y - 2 * f > .74 * H:
            e0, e2 = edge(y), edge(y - 2 * f)
            if e0 is None or e2 is None:
                break
            if e2 - e0 >= 2 * f:
                c = self.level(y - f).central
                k = int(np.argmax(s * c.uv[:, 0]))
                self.method['snp_' + tag] = 'first 45-degree turn of the frontal outline below the neck'
                return np.array([c.uv[k, 0], y - f, c.uv[k, 1]])
            y -= f
        self.method['snp_' + tag] = 'not found'
        return None

    def _c7(self):
        given = self.given.get('c7')
        if given is not None and np.size(given) == 3:
            self.method['c7'] = 'landmark'
            return self._given_p('c7')
        y = self._given_y('c7')
        how = 'landmark level; back surface on the body axis'
        if y is None:
            ys = [p[1] for p in self.snp.values() if p is not None]
            if not ys:
                return None
            y = float(np.mean(ys))
            how = 'back surface on the body axis at the neck-shoulder point level'
        z = self._back(y)
        if z is None:
            return None
        self.method['c7'] = how
        return np.array([self.xc, y, z])

    def _back(self, y):
        c = self.level(y).central
        if c is None:
            return None
        hits = _line_hits(c.uv, np.array([self.xc, 0.]), np.array([0., 1.]))
        return float(hits[0]) if len(hits) else None

    def _shoulder(self, s, tag):
        given = self._given_p('shoulder_' + tag)
        if given is not None:
            self.method['shoulder_' + tag] = 'landmark'
            return given
        H = self.H
        axis, pit, snp = self.arm_axis[s], self.armpit[s], self.snp[s]
        if axis is not None and pit is not None and snp is not None:
            # Frontal plane. F = foot of the armpit point on the arm axis (one arm radius from the
            # armpit). The head of the humerus sits about 0.6 radius further up the axis and the
            # edge of the acromion about 1 cm outside it: 0.25 radius above F for a 40-50 degree
            # A-pose. On the MakeHuman template this lands within 2 mm of its acromion vertex.
            p0, d, r = axis
            d2 = d[:2] / np.linalg.norm(d[:2])
            foot = p0[:2] + ((pit[:2] - p0[:2]) @ d2) * d2
            x = float((foot + SHOULDER_UP * r * d2)[0])

            def reaches(y):
                c = self.level(y).central
                return c is not None and s * ((c.hi[0] if s > 0 else c.lo[0]) - x) >= 0

            ys = [y for y in self.grid(pit[1] + self.step, snp[1]) if reaches(y)]
            if ys and s * (x - snp[0]) > .02 * H and ys[-1] < snp[1] - self.step:
                y = self._bisect(ys[-1], ys[-1] + self.step, reaches)
                c = self.level(y).central
                k = int(np.argmax(s * c.uv[:, 0]))
                self.method['shoulder_' + tag] = ('top of the shoulder outline above the arm axis, 0.25 arm radius '
                                                  'above the foot of the armpit point (edge of the acromion)')
                return np.array([c.uv[k, 0], y, c.uv[k, 1]])
        # Fallback: corner of the frontal outline between the neck-shoulder point and the arm.
        if snp is None:
            self.method['shoulder_' + tag] = 'not found'
            return None
        pts = []
        for y in self.grid(.70 * H, snp[1])[::-1]:
            c = self.level(y).central
            if c is None:
                continue
            k = int(np.argmax(s * c.uv[:, 0]))
            pts.append([c.uv[k, 0], y, c.uv[k, 1]])
        if len(pts) < 5:
            self.method['shoulder_' + tag] = 'not found'
            return None
        pts = np.array(pts)
        a, b = pts[0, :2], pts[-1, :2]
        chord = (b - a) / np.linalg.norm(b - a)
        off = (pts[:, :2] - a) @ np.array([-chord[1], chord[0]])
        self.warnings.append(f'shoulder_{tag}: arm axis not available, outline corner used (less exact)')
        self.method['shoulder_' + tag] = 'corner of the frontal outline between neck-shoulder point and arm (fallback)'
        return pts[int(np.argmax(np.abs(off)))]

    # -- torso section with the arms removed ------------------------------------------------
    def _valley(self, loop, s):
        """x of the thickness valley between the torso and a fused arm, or None."""
        H = self.H
        xs = np.arange(.06 * H, s * ((loop.hi[0] if s > 0 else loop.lo[0]) - self.xc), .002 * H)
        if len(xs) < 8:
            return None
        thick = []
        for x in xs:
            hits = _line_hits(loop.uv, np.array([self.xc + s * x, 0.]), np.array([0., 1.]))
            thick.append(hits[-1] - hits[0] if len(hits) > 1 else 0.)
        thick = np.convolve(np.array(thick), np.ones(3) / 3, mode='same')
        thick[0], thick[-1] = thick[1], thick[-2]
        for i in range(1, len(xs) - 1):
            if thick[i] <= thick[i - 1] and thick[i] <= thick[i + 1] and thick[i + 1:].max() >= 1.15 * thick[i] \
                    and thick[i] <= .8 * thick[:i].max():
                return float(self.xc + s * xs[i])
        return None

    def torso(self, y):
        """Torso loop at a level with fused arms cut off. Returns a dict or None."""
        L = self.level(y)
        loop, legs = L.central, False
        if loop is None:
            parts = [l for l in (L.side(1), L.side(-1)) if l is not None]
            if not parts:
                return None
            uv = np.vstack([l.uv for l in parts])
            a, b = np.concatenate([l.a for l in parts]), np.concatenate([l.b for l in parts])
            raw = sum(_perimeter(l.uv) for l in parts)
            return dict(y=y, poly=uv, a=a, b=b, raw=raw, fused=False, cut=False, limits=(None, None),
                        legs=True, loop=uv)
        limits, fused, cut = [None, None], False, False
        for i, s in ((1, 1), (0, -1)):
            pit = self.armpit[s]
            edge = loop.hi[0] if s > 0 else loop.lo[0]
            lim = None
            if pit is not None and y > pit[1]:
                # Above the armpit the arm is part of the loop: cut at the armpit x.
                if s * (edge - pit[0]) > .003 * self.H:
                    lim = pit[0]
            elif pit is not None:
                # Below the armpit the arm should be a loop of its own. If it is missing inside the
                # arm's range it touches the torso: cut at the thickness valley between the two.
                low = self.arm_low.get(s)
                if low is not None and low < y and L.side(s) is None:
                    lim = self._valley(loop, s)
                    fused = True
            elif self.H * .60 < y < self.H * .80:
                lim = self._valley(loop, s)
            if lim is not None:
                fused = cut = True
                limits[i] = float(lim)
        poly, idx = loop.uv, np.arange(len(loop.uv))
        if cut:
            poly, idx = _clip_x(poly, idx, limits[0], limits[1])
        a = np.where(idx >= 0, loop.a[np.maximum(idx, 0)], -1)
        b = np.where(idx >= 0, loop.b[np.maximum(idx, 0)], -1)
        return dict(y=y, poly=poly, a=a, b=b, raw=_perimeter(poly), fused=fused, cut=cut,
                    limits=tuple(limits), legs=legs, loop=loop.uv)

    def girth(self, y):
        t = self.torso(y)
        if t is None or len(t['poly']) < 3:
            return None
        hull = _hull_indices(t['poly'])
        t['hull'] = t['poly'][hull]
        t['hull_ids'] = hull
        t['girth'] = _perimeter(t['hull'])
        return t

    def _front(self, y, x):
        """Most forward surface point of the torso loop on the line x = const."""
        t = self.torso(y)
        if t is None:
            return None
        hits = _line_hits(t['poly'], np.array([x, 0.]), np.array([0., 1.]))
        return float(hits[-1]) if len(hits) else None

    # -- levels -----------------------------------------------------------------------------
    def find_levels(self):
        H = self.H
        lv = {}
        # Bust.
        lo, hi = BUST_BAND[0] * H, BUST_BAND[1] * H
        if self.armpit_y is not None:
            hi = min(hi, max(self.armpit_y + .03 * H, lo + .04 * H))
        m = .015 * H

        def side_front(t, s):
            p = t['poly']
            sel = s * (p[:, 0] - self.xc) > m
            if not sel.any():
                return None
            q = p[sel]
            return q[int(np.argmax(q[:, 1]))]

        y = self._given_y('bust_y')
        if y is not None:
            self.method['bust'] = 'landmark level'
        else:
            ys, f, g = [], [], []
            for q in self.grid(lo, hi):
                t = self.girth(q)
                if t is None or t['legs']:
                    continue
                pts = [side_front(t, s) for s in (1, -1)]
                if any(p is None for p in pts):
                    continue
                ys.append(q)
                f.append(.5 * (pts[0][1] + pts[1][1]))
                g.append(t['girth'])
            f = np.array(f)
            if self.sex == 'male':
                f = np.array(g)
            k = self._interior_peak(f, +1, local=.001 * H) if len(f) > 4 else None
            if k is not None:
                y = float(ys[k])
                self.method['bust'] = ('largest hull girth inside the chest band' if self.sex == 'male' else
                                       'largest hull girth within +-0.015 H of the bust point level (maximum front '
                                       'protrusion, mean of both sides, inside 0.67-0.77 H, at most 0.03 H above '
                                       'the armpits)')
            else:
                y = BUST_FIXED * H
                self.method['bust'] = 'no interior maximum of the front protrusion: fixed level 0.72 H'
                self.warnings.append('bust: no distinct bust level, fixed 0.72 H used')
            lv['bust'] = y
            if k is not None and self.sex != 'male':
                zone = np.abs(np.array(ys) - y) <= BUST_HALF_ZONE * H + 1e-9
                lv['bust'] = float(np.array(ys)[zone][int(np.argmax(np.array(g)[zone]))])
        lv.setdefault('bust', y)
        self.bust_point_y = y
        t = self.girth(y)
        self.apex, self.apex_distinct = {}, {}
        found = {s: (side_front(t, s) if t is not None else None) for s in (1, -1)}
        mid = self._front(y, self.xc)
        # A bust point is distinct when it lies off the axis and in front of the chest middle.
        distinct = mid is not None and all(
            q is not None and s * (q[0] - self.xc) >= .03 * H and q[1] > mid for s, q in found.items())
        if not distinct and not all(self._given_p('bust_' + tag) is not None for tag in 'lr'):
            self.warnings.append('no distinct bust points (the chest is most forward on the body axis): the surface '
                                 f'points {BUST_HALF_SPAN} H off the axis are used for the front lengths, '
                                 'bustSpan is not measured')
        for s, tag in ((1, 'l'), (-1, 'r')):
            p = self._given_p('bust_' + tag)
            self.apex_distinct[s] = distinct or p is not None
            if p is None and distinct:
                p = np.array([found[s][0], y, found[s][1]])
            elif p is None:
                x = self.xc + s * BUST_HALF_SPAN * H
                z = self._front(y, x)
                p = None if z is None else np.array([x, y, z])
            self.apex[s] = p
            if p is not None:
                self.lm['bust_' + tag] = [float(c) for c in p]
        # Hip.
        y = self._given_y('hip_y')
        if y is not None:
            self.method['hip'] = 'landmark level'
        else:
            lo = HIP_BAND[0] * H if self.crotch is None else max(HIP_BAND[0] * H, self.crotch + .004 * H)
            hi = max(HIP_BAND[1] * H, lo + .05 * H)
            ys, rear, g = [], [], []
            for q in self.grid(lo, hi):
                t = self.girth(q)
                if t is None:
                    continue
                ys.append(q)
                rear.append(-t['poly'][:, 1].min())
                g.append(t['girth'])
            k = self._interior_peak(np.array(rear), +1, local=.001 * H) if len(ys) > 4 else None
            if k is None:
                apex = HIP_FIXED * H
                how = 'no interior buttock apex: zone centred on 0.52 H'
            else:
                apex = ys[k]
                how = 'zone centred on the buttock apex (most rearward point)'
                self.lm['buttock'] = [self.xc, float(apex), float(-rear[k])]
            ys, g = np.array(ys), np.array(g)
            zone = np.abs(ys - apex) <= HIP_HALF_ZONE * H + 1e-9
            if zone.any():
                y = float(ys[zone][int(np.argmax(g[zone]))])
                self.method['hip'] = 'largest hull girth within +-0.025 H of the buttock apex; ' + how
            else:
                y = float(apex)
                self.method['hip'] = 'fixed level; ' + how
        lv['hip'] = y
        # Waist. It does not depend on the underbust: the waist is the tape target.
        y = self._given_y('waist_y')
        if y is not None:
            self.method['waist'] = 'landmark level'
        else:
            lo = max(WAIST_BAND[0] * H, lv['hip'] + .03 * H)
            hi = min(WAIST_BAND[1] * H, self.bust_point_y - .03 * H)
            y = float(np.clip(WAIST_FIXED * H, min(lo, hi), max(lo, hi)))
            self.method['waist'] = 'no clear interior minimum of girth or width in 0.585-0.665 H: fixed level 0.62 H'
            ys, g, w = [], [], []
            for q in self.grid(lo, hi):
                t = self.girth(q)
                if t is None or t['legs']:
                    continue
                ys.append(q)
                g.append(t['girth'])
                w.append(np.ptp(t['poly'][:, 0]))
            for values, how in ((g, 'minimum hull girth'), (w, 'minimum frontal width')):
                k = self._interior_peak(-np.array(values), +1, clear=CLEAR_MINIMUM) if len(ys) > 6 else None
                if k is not None:
                    y = float(ys[k])
                    self.method['waist'] = f'natural waist: clear interior {how} inside 0.585-0.665 H'
                    break
        lv['waist'] = y
        # Underbust: between the bust and the waist.
        y = self._given_y('underbust_y')
        if y is not None:
            self.method['underbust'] = 'landmark level'
        else:
            top = self.bust_point_y - UNDERBUST_DROP[0] * H
            low = max(self.bust_point_y - UNDERBUST_DROP[1] * H, lv['waist'] + .02 * H)
            y = max(self.bust_point_y - UNDERBUST_FIXED_DROP * H, min(low, top))
            self.method['underbust'] = 'no breast fold in the front profile: fixed 0.04 H below the bust'
            xs = [p[0] for p in self.apex.values() if p is not None]
            ys = self.grid(low, top)[::-1]
            prof = []
            for q in ys:
                zs = [self._front(q, x) for x in xs]
                prof.append(np.mean(zs) if zs and all(z is not None for z in zs) else np.nan)
            prof = np.array(prof)
            if len(prof) > 4 and np.isfinite(prof).all():
                k = next((i for i in range(1, len(prof) - 1) if prof[i] <= prof[i - 1] and prof[i] < prof[i + 1]
                          and prof[i + 1:].max() - prof[i] >= .001 * H), None)
                if k is not None:
                    y = float(ys[k])
                    self.method['underbust'] = 'breast fold: first local minimum of the front profile below the bust points'
                else:
                    chord = prof[0] + (prof[-1] - prof[0]) * (ys - ys[0]) / (ys[-1] - ys[0])
                    k = int(np.argmax(chord - prof))
                    if chord[k] - prof[k] >= .002 * H and 0 < k < len(prof) - 1:
                        y = float(ys[k])
                        self.method['underbust'] = 'breast fold: knee of the front profile below the bust points'
        lv['underbust'] = y
        # Legs.
        y = self._given_y('knee_y')
        lv['knee'] = KNEE_FIXED * H if y is None else y
        self.method['knee'] = 'left leg loop at the fixed level 0.28 H' if y is None else 'landmark level'
        self.levels = lv
        return lv

    @staticmethod
    def _interior_peak(values, sign, clear=0., local=0.):
        """Index of the maximum of sign * values if it is not on the edge of the band (else None).

        clear: the peak must exceed both ends of the band by this relative amount.
        local: if the overall maximum sits on an edge (a belly under the bust band), accept the highest
        interior local maximum that stands at least `local` above the lowest value on each side."""
        v = sign * np.asarray(values, float)
        if len(v) < 5 or not np.isfinite(v).all():
            return None
        smooth = np.convolve(v, np.ones(3) / 3, mode='same')
        smooth[0], smooth[-1] = v[0], v[-1]
        k = int(np.argmax(smooth))
        if 2 <= k <= len(v) - 3:
            if clear and min(smooth[k] - smooth[0], smooth[k] - smooth[-1]) < clear * abs(smooth[k]):
                return None
            return k
        if not local:
            return None
        best = None
        for i in range(2, len(v) - 2):
            peak = smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]
            stands = smooth[i] - smooth[:i].min() >= local and smooth[i] - smooth[i + 1:].min() >= local
            if peak and stands and (best is None or smooth[i] > smooth[best]):
                best = i
        return best

    # -- measures ---------------------------------------------------------------------------
    def _leg(self, y, s=1):
        L = self.level(y)
        return None if L.central is not None else L.side(s)

    def _thigh(self):
        if self.crotch is None:
            self.method['thigh'] = 'not measured: legs are not separate loops'
            return None
        best = None
        for y in self.grid(self.crotch - .035 * self.H, self.crotch - .004 * self.H):
            leg = self._leg(y)
            if leg is None:
                continue
            g = _perimeter(leg.uv[_hull_indices(leg.uv)])
            if best is None or g > best[0]:
                best = (g, y, leg)
        if best is None:
            self.method['thigh'] = 'not measured: no leg loop under the crotch'
            return None
        self.method['thigh'] = 'largest hull girth of the left leg loop within 0.035 H under the crotch (horizontal)'
        return best

    def _knee(self):
        y = self.levels['knee']
        leg = self._leg(y)
        if leg is None:
            self.method['knee'] = 'not measured: no separate leg loop at the knee level'
            return None
        return _perimeter(leg.uv[_hull_indices(leg.uv)]), y, leg

    def _upper_arm(self):
        axis, pit = self.arm_axis[1], self.armpit[1]
        if axis is None or pit is None:
            self.method['upperArm'] = 'not measured: the left arm is not separable from the torso'
            return None
        p0, d, r = axis
        eu = np.cross(d, _EZ)
        eu /= np.linalg.norm(eu)
        ev = np.cross(d, eu)
        s0 = (pit[1] - p0[1]) / d[1]
        best = None
        for ds in np.linspace(.02, .07, 6) * self.H:
            q = p0 + (s0 - ds) * d
            quv = np.array([q @ eu, q @ ev])
            for loop in self.mesh.loops(d, float(q @ d), eu, ev):
                if loop.area < self.min_area or not _inside(loop.uv, quv):
                    continue
                if max(loop.hi - loop.lo) > 5 * r:      # ran into the torso
                    continue
                g = _perimeter(loop.uv[_hull_indices(loop.uv)])
                if best is None or g > best[0]:
                    best = (g, float(q[1]))
        if best is None:
            self.method['upperArm'] = 'not measured: no clean arm section'
            return None
        self.method['upperArm'] = ('largest hull girth of the left arm, plane perpendicular to the arm axis, '
                                   '0.02-0.07 H below the armpit along the axis')
        return best

    def _shoulders(self):
        L, R, c7 = self.shoulder[1], self.shoulder[-1], self.c7
        if L is None or R is None:
            self.method['shoulders'] = self.method['shouldersStraight'] = 'not measured: shoulder points not found'
            return None, None
        straight = float(np.linalg.norm(L - R))
        self.method['shouldersStraight'] = 'straight distance between the two shoulder points'
        if c7 is None:
            self.method['shoulders'] = 'not measured: C7 not found'
            return None, straight
        eu = (L - R) / straight
        n = np.cross(eu, c7 - R)
        if np.linalg.norm(n) < 1e-9:
            self.method['shoulders'] = 'C7 lies on the shoulder line: straight distance'
            return straight, straight
        n /= np.linalg.norm(n)
        ev = np.cross(n, eu)
        if (c7 - R) @ ev < 0:
            ev = -ev
        pts, _, _ = self.mesh.points(n, float(R @ n))
        u, v = (pts - R) @ eu, (pts - R) @ ev
        top = (c7 - R) @ ev + .01 * self.H
        keep = (u > 0) & (u < straight) & (v >= 0) & (v <= top)
        cloud = np.vstack(([[0., 0.], [straight, 0.]], np.column_stack((u[keep], v[keep]))))
        length, _ = _taut(cloud, upper=True)
        self.method['shoulders'] = ('taut arc between the shoulder points across the back through C7 '
                                    '(section by the plane through the three points)')
        return length, straight

    def _back_width(self):
        pits = [self.armpit[1], self.armpit[-1]]
        if any(p is None for p in pits):
            self.method['backWidth'] = 'not measured: armpits not found'
            return None
        y = self.armpit_y + .015 * self.H
        loop = self.level(y).central
        if loop is None:
            self.method['backWidth'] = 'not measured: no torso section above the armpits'
            return None
        lo, hi = pits[1][0], pits[0][0]
        poly, _ = _clip_x(loop.uv, np.arange(len(loop.uv)), lo, hi)
        if len(poly) < 3:
            return None
        length, chain = _taut(poly, upper=False)
        self.method['backWidth'] = ('taut arc across the back between the armpit x-limits, horizontal section '
                                    '0.015 H above the armpits')
        return length, y, chain

    def _back_length(self):
        if self.c7 is None:
            self.method['backLength'] = 'not measured: C7 not found'
            return None
        y0, y1 = self.levels['waist'], self.c7[1]
        ys = np.r_[y0, self.grid(y0 + 1e-6, y1 - 1e-6)]
        pts = [(y, self._back(y)) for y in ys]
        pts = np.array([p for p in pts if p[1] is not None] + [(y1, self.c7[2])])
        if len(pts) < 3:
            return None
        length, chain = _taut(pts, upper=False)
        raw = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        self.method['backLength'] = 'C7 to the waist level down the middle of the back, taut tape (bridges the hollow)'
        return length, raw

    def _front_lengths(self):
        """(bustHeight, frontLength) per side: SNP -> bust point -> waist level, taut."""
        out = {}
        for s in (1, -1):
            snp, apex = self.snp[s], self.apex.get(s)
            if snp is None or apex is None:
                continue
            o = np.array([snp[0], snp[2]])
            d = np.array([apex[0], apex[2]]) - o
            reach = float(np.linalg.norm(d))
            if reach < 1e-6 or apex[1] >= snp[1]:
                continue
            d /= reach
            pts = [(snp[1], 0.), (apex[1], reach)]
            for y in self.grid(apex[1] + 1e-6, snp[1] - 1e-6):
                c = self.level(y).central
                hits = _line_hits(c.uv, o, d) if c is not None else []
                hits = [h for h in hits if h > 0]
                if hits:
                    pts.append((y, min(hits[-1], reach)))
            upper, _ = _taut(np.array(pts), upper=True)
            y0 = self.levels['waist']
            pts = [(apex[1], apex[2])]
            for y in np.r_[y0, self.grid(y0 + 1e-6, apex[1] - 1e-6)]:
                z = self._front(y, apex[0])
                if z is not None:
                    pts.append((y, z))
            lower = _taut(np.array(pts), upper=True)[0] if len(pts) > 1 else 0.
            out[s] = (upper, upper + lower)
        return out

    def measure(self):
        H = self.H
        lv = self.find_levels()
        cm = lambda x: None if x is None else round(100. * float(x), 3)
        out = {'units': 'cm', 'height': cm(H)}
        self.method['height'] = 'max Y - min Y'
        girths, slices = {}, {}

        def record(name, value, y, extra=None):
            girths[name] = {'hull': cm(value), 'y_cm': cm(y), 'y_frac': None if y is None else round(y / H, 4)}
            girths[name].update(extra or {})
            out[name] = cm(value)

        for name in ('bust', 'underbust', 'waist', 'hip'):
            if name == 'underbust' and self.sex == 'male':
                self.method[name] = 'not measured for a male body'
                out[name] = None
                continue
            t = self.girth(lv[name])
            if t is None:
                out[name] = None
                self.method[name] = self.method.get(name, '') + '; no section at this level'
                continue
            note = '; tape = convex hull of the torso loop'
            if t['legs']:
                note = '; tape = convex hull around both leg loops (level below the crotch)'
            if t['cut']:
                note += '; arm fused with the torso, cut at the armpit x-limits'
            elif t['fused']:
                note += '; arm fused with the torso and NOT cut (no valley found): the value includes the arm'
                self.warnings.append(f'{name}: an arm touches the torso at this level and could not be cut off')
            self.method[name] = self.method.get(name, '') + note
            record(name, t['girth'], lv[name], {
                'raw': cm(t['raw']), 'fused': bool(t['fused']), 'cut': bool(t['cut']),
                'x_limits_cm': [cm(x) for x in t['limits']],
                'width_cm': cm(np.ptp(t['poly'][:, 0])), 'depth_cm': cm(np.ptp(t['poly'][:, 1]))})
            slices[name] = {'y_m': float(lv[name]), 'y_input': float(lv[name] + self.mesh.y0),
                            'loop_xz': t['poly'].tolist(), 'hull_xz': t['hull'].tolist(),
                            'section_xz': t['loop'].tolist(), 'fused': bool(t['fused'])}
        for name, fn in (('thigh', self._thigh), ('knee', self._knee)):
            got = self._safe(name, fn)
            if got is None:
                out[name] = None
                continue
            record(name, got[0], got[1], {'raw': cm(_perimeter(got[2].uv)), 'fused': False, 'cut': False})
            lv[name] = got[1]
            slices[name] = {'y_m': float(got[1]), 'y_input': float(got[1] + self.mesh.y0),
                            'loop_xz': got[2].uv.tolist(), 'hull_xz': got[2].uv[_hull_indices(got[2].uv)].tolist()}
        got = self._safe('upperArm', self._upper_arm)
        if got is None:
            out['upperArm'] = None
        else:
            record('upperArm', got[0], got[1], {'fused': False, 'cut': False})
        arc, straight = self._safe('shoulders', self._shoulders) or (None, None)
        out['shoulders'], out['shouldersStraight'] = cm(arc), cm(straight)
        got = self._safe('backWidth', self._back_width)
        out['backWidth'] = cm(got[0]) if got else None
        if got:
            slices['backWidth'] = {'y_m': float(got[1]), 'y_input': float(got[1] + self.mesh.y0),
                                   'chain_xz': got[2].tolist()}
        got = self._safe('backLength', self._back_length)
        out['backLength'] = cm(got[0]) if got else None
        detail = {'backLengthSurface': cm(got[1]) if got else None}
        sides = self._safe('frontLength', self._front_lengths) or {}
        if sides and self.sex != 'male':
            out['bustHeight'] = cm(np.mean([v[0] for v in sides.values()]))
            out['frontLength'] = cm(np.mean([v[1] for v in sides.values()]))
            self.method['bustHeight'] = ('neck-shoulder point to the bust point, taut over the surface in the '
                                         'vertical plane through both; mean of left and right')
            self.method['frontLength'] = ('neck-shoulder point over the bust point, then straight down to the '
                                          'waist level, taut; mean of left and right')
            detail['frontBySide'] = {('left' if s > 0 else 'right'): [cm(v[0]), cm(v[1])] for s, v in sides.items()}
        else:
            out['bustHeight'] = out['frontLength'] = None
            why = 'not measured: neck-shoulder point or bust point not found'
            self.method.setdefault('bustHeight', why)
            self.method.setdefault('frontLength', why)
        if self.apex_distinct.get(1) and self.apex_distinct.get(-1) and self.sex != 'male':
            out['bustSpan'] = cm(np.linalg.norm(self.apex[1] - self.apex[-1]))
            self.method['bustSpan'] = 'straight distance between the bust points (most forward point of each side at the bust level)'
        else:
            out['bustSpan'] = None
            self.method['bustSpan'] = 'not measured: no distinct bust point on each side of the chest'
        out['inseam'] = cm(self.crotch)
        self.method['inseam'] = ('vertical height of the crotch above the floor; ' + self.method.get('crotch', '')
                                 if self.crotch is not None else 'not measured: crotch not found')
        ref = {'crotch': self.crotch, 'armpit': self.armpit_y, 'neck': self.neck,
               'c7': None if self.c7 is None else self.c7[1],
               'shoulder': (np.mean([p[1] for p in self.shoulder.values() if p is not None])
                            if any(p is not None for p in self.shoulder.values()) else None)}
        levels = {k: {'y_cm': cm(v), 'y_frac': round(float(v) / H, 4)} for k, v in {**lv, **ref}.items() if v is not None}
        out.update(girths=girths, levels=levels, method={k: self.method[k] for k in sorted(self.method)},
                   landmarks=self.lm, slices=slices, detail=detail, warnings=self.warnings,
                   x_center_m=self.xc, floor_y_input=self.mesh.y0, sex=self.sex)
        return out

    def _safe(self, name, fn):
        try:
            return fn()
        except Exception as error:  # one failed measure must not lose the others
            self.method[name] = f'failed: {type(error).__name__}: {error}'
            self.warnings.append(f'{name} failed: {error}')
            return None

    def ring(self, y):
        """Torso ring at a level for a differentiable re-implementation."""
        t = self.girth(y)
        if t is None:
            return None
        orig = self.mesh.orig
        a = np.where(t['a'] >= 0, orig[np.maximum(t['a'], 0)], -1)
        b = np.where(t['b'] >= 0, orig[np.maximum(t['b'], 0)], -1)
        return {'y_m': float(y), 'y_input': float(y + self.mesh.y0), 'a': a, 'b': b, 'hull': t['hull_ids'],
                'points_xz': t['poly'], 'x_limits': t['limits'], 'fused': bool(t['fused']),
                'girth_cm': 100. * t['girth'], 'raw_cm': 100. * t['raw']}


# ----- public API -----------------------------------------------------------------------------
def measure_body(vertices, faces, landmarks=None, sex='female'):
    """All tape measurements of a body mesh (see the module docstring for every definition).

    vertices (N,3) metres, +Y up, facing +Z, left = +X; faces (M,3). Returns a dict:
      height, bust, underbust, waist, hip, thigh, knee, upperArm, shoulders, shouldersStraight,
      backWidth, backLength, frontLength, bustHeight, bustSpan, inseam   -- cm, or None if the
          measure could not be taken (the reason is in method[name]);
      girths[name]   {hull, raw, y_cm, y_frac, fused, cut, x_limits_cm, width_cm, depth_cm};
      levels[name]   {y_cm, y_frac} for every girth and for crotch, armpit, neck, c7, shoulder;
      method[name]   how the level / path was chosen on this mesh;
      landmarks      points found, metres, mesh frame with the floor at y = 0;
      slices[name]   {y_m, y_input, loop_xz, hull_xz, section_xz} polylines in metres for overlays;
      warnings       list of strings.
    """
    return _Body(vertices, faces, landmarks, sex).measure()


def level_of(result, name):
    """Height above the floor (metres) at which `name` was measured in a measure_body result."""
    return result['levels'][name]['y_cm'] / 100.


def measure_levels(vertices, faces, landmarks=None, sex='female'):
    """Levels only: {name: metres above the floor} for bust, underbust, waist, hip, thigh, knee,
    plus 'x_center', 'height' and 'armpit_x' (x-limits (right, left) used to cut fused arms, or None).
    Use these with `girth_at_level` / `girth_ring` to measure at fixed levels while a shape changes."""
    body = _Body(vertices, faces, landmarks, sex)
    lv = dict(body.find_levels())
    thigh = body._safe('thigh', body._thigh)
    if thigh:
        lv['thigh'] = thigh[1]
    lv.update(x_center=body.xc, height=body.H,
              armpit_x=tuple(None if body.armpit[s] is None else float(body.armpit[s][0]) for s in (-1, 1)))
    return lv


def measure_rings(vertices, faces, landmarks=None, sex='female', names=('bust', 'underbust', 'waist', 'hip')):
    """Torso rings for a differentiable tape: {name: ring}. ring = {y_m, a, b, hull, x_limits, fused,
    girth_cm, raw_cm, points_xz}. a, b are ORIGINAL vertex indices of the mesh edges crossed by the
    plane, in loop order; a point is v[a] + t (v[b] - v[a]) with t = (y - y_a) / (y_b - y_a), y measured
    from the lowest vertex. Entries with a = -1 are points made by cutting a fused arm at x_limits:
    keep them fixed or rebuild the ring. `hull` indexes the ring points; the girth is the perimeter of
    points[hull] in (x, z)."""
    body = _Body(vertices, faces, landmarks, sex)
    lv = body.find_levels()
    return {name: body.ring(lv[name]) for name in names if name in lv}


def girth_at_level(vertices, faces, y, x_limits=None, x_center=None, loop='torso', details=False,
                   absolute_y=False):
    """Tape girth (cm) of a horizontal section, without any landmark search.

    y: metres above the lowest vertex (or the mesh's own Y when absolute_y=True).
    Algorithm: plane/edge intersections -> loops -> pick the loop -> clip to x_limits -> 2D convex hull
    of the (x, z) points -> perimeter.
      loop='torso'    largest loop containing x = x_center (default: centroid x of the largest loop);
                      if no loop contains it (below the crotch) the hull runs around all loops.
      loop='largest'  the loop of largest area.   loop='all'  every point of the section.
    x_limits=(lo, hi) in metres cuts fused arms (None on a side = no cut).
    details=True returns {girth_cm, raw_cm, y_m, loops, fused_cut, hull_xz, loop_xz}."""
    mesh = _Mesh(vertices, faces)
    level = float(y) - (mesh.y0 if absolute_y else 0.)
    loops = [l for l in mesh.loops(_UP, level, _EX, _EZ) if len(l.uv) >= 3]
    if not loops:
        return None
    loops.sort(key=lambda l: -l.area)
    xc = loops[0].c[0] if x_center is None else float(x_center)
    if loop == 'largest':
        chosen = [loops[0]]
    elif loop == 'all':
        chosen = loops
    else:
        chosen = [l for l in loops if l.lo[0] < xc < l.hi[0]][:1] or loops
    poly = np.vstack([l.uv for l in chosen])
    cut = False
    if x_limits is not None and len(chosen) == 1:
        before = len(poly)
        poly, idx = _clip_x(poly, np.arange(before), x_limits[0], x_limits[1])
        cut = bool((idx < 0).any())
    if len(poly) < 3:
        return None
    hull = poly[_hull_indices(poly)]
    girth = 100. * _perimeter(hull)
    if not details:
        return girth
    raw = 100. * (_perimeter(poly) if len(chosen) == 1 else sum(_perimeter(l.uv) for l in chosen))
    return {'girth_cm': girth, 'raw_cm': raw, 'y_m': level, 'loops': len(loops), 'fused_cut': cut,
            'hull_xz': hull, 'loop_xz': poly}


def girth_ring(vertices, faces, y, landmarks=None, sex='female'):
    """Ring of one level (metres above the lowest vertex) with the arm handling of measure_body.
    Same format as an entry of `measure_rings`."""
    return _Body(vertices, faces, landmarks, sex).ring(float(y))


# ----- files and command line -----------------------------------------------------------------
def load_mesh(path, unit='m', group=None):
    """(vertices in metres, faces) from a mesh file. OBJ is read directly (polygons are fanned;
    `group` keeps only faces of one `g`/`o` group, e.g. 'body' of the MakeHuman base). Other formats
    go through trimesh."""
    scale = {'m': 1., 'cm': .01, 'mm': .001, 'dm': .1}[unit]
    path = str(path)
    if path.lower().endswith('.obj'):
        verts, faces, current = [], [], ''
        with open(path, encoding='utf-8', errors='replace') as stream:
            for line in stream:
                if line.startswith('v '):
                    verts.append([float(x) for x in line.split()[1:4]])
                elif line.startswith(('g ', 'o ')):
                    current = line[2:].strip()
                elif line.startswith('f ') and (group is None or current == group):
                    ids = [int(k.split('/')[0]) for k in line.split()[1:]]
                    ids = [i - 1 if i > 0 else len(verts) + i for i in ids]
                    faces.extend((ids[0], ids[j], ids[j + 1]) for j in range(1, len(ids) - 1))
        v, f = np.array(verts, float), np.array(faces, np.int64)
        if not len(f):
            raise ValueError(f'no faces read from {path}' + (f' (group {group!r})' if group else ''))
        used, inverse = np.unique(f, return_inverse=True)
        return v[used] * scale, inverse.reshape(-1, 3)
    import trimesh
    mesh = trimesh.load(path, force='mesh', process=False)
    return np.asarray(mesh.vertices, float) * scale, np.asarray(mesh.faces, np.int64)


def format_table(result, tape=None):
    """Text table `measure | tape | mesh | delta cm` followed by levels and methods."""
    tape = tape or {}
    names = MEASURES + [k for k in tape if k not in MEASURES]
    fmt = lambda x: '      -' if x is None else f'{x:7.1f}'
    lines = [f"{'measure':<18}|{'tape':>8} |{'mesh':>8} |{'Δ cm':>8} | level", '-' * 66]
    for name in names:
        t, m = tape.get(name), result.get(name)
        delta = None if t is None or m is None else m - t
        lvl = result['levels'].get(name)
        where = f"{lvl['y_cm']:6.1f} cm = {lvl['y_frac']:.3f} H" if lvl else ''
        g = result['girths'].get(name) or {}
        if g.get('raw') is not None:
            where += f"  raw {g['raw']:.1f}"
        if g.get('fused'):
            where += '  FUSED arm cut'
        sign = '' if delta is None else f'{delta:+8.1f}'
        lines.append(f'{name:<18}|{fmt(t)} |{fmt(m)} |{sign:>8} | {where}')
    lines.append('')
    lines.append('method')
    for name in names:
        if name in result['method']:
            lines.append(f'  {name}: {result["method"][name]}')
    for w in result['warnings']:
        lines.append(f'  warning: {w}')
    return '\n'.join(lines)


# ----- self-test on synthetic shapes ----------------------------------------------------------
def _loft(rings):
    """Closed surface through a stack of rings (R, n, 3), capped at both ends."""
    rings = np.asarray(rings, float)
    R, n = rings.shape[:2]
    v = np.vstack((rings.reshape(-1, 3), rings[0].mean(0), rings[-1].mean(0)))
    j = np.arange(n)
    k = (j + 1) % n
    f = []
    for r in range(R - 1):
        a, b = r * n, (r + 1) * n
        f.append(np.column_stack((a + j, a + k, b + k)))
        f.append(np.column_stack((a + j, b + k, b + j)))
    f.append(np.column_stack((np.full(n, R * n), k, j)))
    f.append(np.column_stack((np.full(n, R * n + 1), (R - 1) * n + j, (R - 1) * n + k)))
    return v, np.vstack(f)


def _prism(outline, height=1.7, rings=18):
    """Vertical prism over a closed (x, z) outline."""
    ys = np.linspace(0, height, rings)
    return _loft([np.column_stack((outline[:, 0], np.full(len(outline), y), outline[:, 1])) for y in ys])


def _join(parts):
    vs, fs, n = [], [], 0
    for v, f in parts:
        vs.append(v)
        fs.append(f + n)
        n += len(v)
    return np.vstack(vs), np.vstack(fs)


class _Mannequin:
    """Analytic figure: lofted trunk-neck-head with two bust bumps, cylinder legs and arms."""
    H = 1.70
    Y = np.array([.45, .47, .52, .57, .625, .68, .72, .76, .80, .825, .845, .865, .89, .93, .97, 1.])
    A = np.array([.10, .165, .185, .17, .14, .15, .16, .17, .19, .13, .065, .055, .06, .075, .06, .012])
    B = np.array([.06, .10, .115, .10, .09, .095, .105, .10, .085, .07, .055, .05, .06, .09, .07, .012])
    ARM_TOP, ARM_ANGLE, ARM_R, ARM_LEN = np.array([.175, .775 * 1.70, 0.]), np.radians(35.), .042, .60
    LEG_X, LEG_R, LEG_TOP = .09, .075, .47

    def __init__(self):
        from scipy.interpolate import PchipInterpolator
        self.a = PchipInterpolator(self.Y * self.H, self.A)
        self.b = PchipInterpolator(self.Y * self.H, self.B)

    def section(self, y, n=180):
        """(x, z) outline of the trunk at height y (metres)."""
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a, b = float(self.a(y)), float(self.b(y))
        r = a * b / np.sqrt((b * np.cos(th)) ** 2 + (a * np.sin(th)) ** 2)
        bump = sum(np.exp(-((th - c) / np.radians(18.)) ** 2) for c in (np.radians(55.), np.radians(125.)))
        r = r * (1 + .12 * bump * np.exp(-((y - .72 * self.H) / (.03 * self.H)) ** 2))
        return np.column_stack((r * np.cos(th), r * np.sin(th)))

    def mesh(self):
        H = self.H
        ys = np.linspace(.45 * H, H, 139)
        trunk = _loft([np.insert(self.section(y), 1, y, axis=1) for y in ys])
        th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        circle = np.column_stack((np.cos(th), np.zeros(72), np.sin(th)))
        parts = [trunk]
        for s in (1, -1):
            leg = [circle * self.LEG_R + [s * self.LEG_X, y, 0] for y in np.linspace(0, self.LEG_TOP * H, 60)]
            parts.append(_loft(leg))
            # Round cylinder cut by horizontal planes: every level is an ellipse centred on the axis.
            d = np.array([s * np.sin(self.ARM_ANGLE), -np.cos(self.ARM_ANGLE), 0.])
            ring = circle * [self.ARM_R / np.cos(self.ARM_ANGLE), 0, self.ARM_R]
            top = self.ARM_TOP * [s, 1, 1]
            parts.append(_loft([top + t * d + ring for t in np.linspace(self.ARM_LEN, 0, 60)]))
        return _join(parts)


def _selftest():
    """Synthetic shapes with known answers. Prints every check; returns the number of failures."""
    import os
    import tempfile
    from types import SimpleNamespace
    from scipy.special import ellipe
    failed = []

    def check(name, got, want, tol):
        ok = got is not None and abs(got - want) <= tol * max(abs(want), 1e-9)
        shown = 'None' if got is None else f'{got:.4f}'
        print(f"  {'ok  ' if ok else 'FAIL'} {name}: {shown} (expected {want:.4f}, tolerance {tol:g})")
        if not ok:
            failed.append(name)

    def truth(cond, name):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}")
        if not cond:
            failed.append(name)

    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    print('cylinder and ellipse')
    cyl = _prism(np.column_stack((.15 * np.cos(th), .15 * np.sin(th))))
    check('cylinder r=15 cm girth', girth_at_level(*cyl, .8123), 2 * np.pi * 15, 1e-4)
    ell = _prism(np.column_stack((.18 * np.cos(th), .11 * np.sin(th))))
    want = 4 * 18 * ellipe(1 - (11 / 18) ** 2)
    check('ellipse 18 x 11 cm girth', girth_at_level(*ell, .5), want, 1e-4)
    check('ellipse scaled x1.25', girth_at_level(ell[0] * 1.25, ell[1], .5), 1.25 * want, 1e-4)
    check('ellipse, absolute_y with a shifted mesh', girth_at_level(ell[0] + [.3, 5., -.2], ell[1], 5.5, absolute_y=True), want, 1e-4)
    with tempfile.TemporaryDirectory() as tmp:
        for unit, k in (('m', 1.), ('cm', 100.), ('mm', 1000.)):
            path = os.path.join(tmp, f'ellipse_{unit}.obj')
            with open(path, 'w') as stream:
                stream.writelines(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in ell[0] * k)
                stream.writelines(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in ell[1])
            v, f = load_mesh(path, unit)
            check(f'OBJ written in {unit}, read with unit={unit}', girth_at_level(v, f, .5), want, 1e-4)
            check(f'OBJ in {unit}: height', 100 * np.ptp(v[:, 1]), 170., 1e-6)
    print('tape bridges hollows, cut of fused arms')
    r, d = .10, .06
    a0 = np.pi - np.arccos(d / r)
    al = np.linspace(-a0, a0, 400)
    peanut = np.vstack((np.column_stack((d + r * np.cos(al), r * np.sin(al))),
                        np.column_stack((-d - r * np.cos(al), -r * np.sin(al)))))
    got = girth_at_level(*_prism(peanut), .9, details=True)
    check('two fused circles: hull', got['girth_cm'], 100 * (2 * np.pi * r + 4 * d), 2e-4)
    check('two fused circles: raw perimeter', got['raw_cm'], 100 * 4 * r * a0, 2e-4)
    ta, tb, c, rho, xl = .15, .10, .17, .045, .13
    xs = np.linspace(.149, .126, 2000)                       # where the arm circle meets the torso ellipse
    xi = float(np.interp(0, tb * np.sqrt(1 - (xs / ta) ** 2) - np.sqrt(rho ** 2 - (xs - c) ** 2), xs))
    zi = tb * np.sqrt(1 - (xi / ta) ** 2)
    te = np.linspace(np.arctan2(zi / tb, xi / ta), np.pi - np.arctan2(zi / tb, xi / ta), 600)[1:-1]
    tc = np.linspace(-np.arctan2(zi, xi - c), np.arctan2(zi, xi - c), 300)
    upper = np.column_stack((ta * np.cos(te), tb * np.sin(te)))
    right = np.column_stack((c + rho * np.cos(tc), rho * np.sin(tc)))
    lobes = _prism(np.vstack((right, upper, -right, -upper)))
    tt = np.linspace(np.arccos(xl / ta), np.pi - np.arccos(xl / ta), 20001)
    speed = np.sqrt((ta * np.sin(tt)) ** 2 + (tb * np.cos(tt)) ** 2)
    arc = float(((speed[1:] + speed[:-1]) / 2 * np.diff(tt)).sum())
    want = 100 * (2 * arc + 4 * tb * np.sqrt(1 - (xl / ta) ** 2))
    got = girth_at_level(*lobes, .9, x_limits=(-xl, xl), details=True)
    check('torso + fused arms, cut at x = +-13 cm', got['girth_cm'], want, 3e-4)
    truth(got['fused_cut'], 'cut is reported')
    truth(girth_at_level(*lobes, .9) > want + 10, 'without the cut the arms are inside the tape')
    loop = _Mesh(*lobes).loops(_UP, .9, _EX, _EZ)[0]
    notch = _Body._valley(SimpleNamespace(H=1.7, xc=0.), loop, 1)
    check('thickness valley between torso and fused arm (x, cm)', None if notch is None else 100 * notch, 100 * xi, .03)
    body = _Body(*lobes)                                     # no armpit can be found: valley cut inside measure
    got = body.girth(.70 * 1.7)
    truth(got['fused'] and got['cut'] and all(abs(abs(x) - xi) < .005 for x in got['limits']),
          'fused arms detected and cut at the valley without landmarks')
    check('  girth with that cut = girth_at_level with the same limits', 100 * got['girth'],
          girth_at_level(*lobes, .70 * 1.7, x_limits=got['limits']), 1e-9)

    print('analytic mannequin')
    man = _Mannequin()
    H = man.H
    v, f = man.mesh()
    res = measure_body(v, f)
    for w in res['warnings']:
        print('    warning:', w)

    def hull_cm(y):
        pts = man.section(y, 4000)
        return 100 * _perimeter(pts[ConvexHull(pts).vertices])

    lv = {k: x['y_cm'] / 100 for k, x in res['levels'].items()}
    check('height', res['height'], 170., 1e-6)
    ys = np.linspace(.585 * H, .665 * H, 801)
    y_waist = ys[int(np.argmin([hull_cm(y) for y in ys]))]
    check('waist level = analytic girth minimum (cm)', 100 * lv['waist'], 100 * y_waist, .006)
    check('waist girth', res['waist'], hull_cm(lv['waist']), 1e-3)
    truth('interior' in res['method']['waist'], 'waist method is the interior minimum: ' + res['method']['waist'])
    ys = np.linspace(.495 * H, .545 * H, 501)
    check('hip girth = analytic maximum near the buttock apex', res['hip'], max(hull_cm(y) for y in ys), 1e-3)
    check('hip level (cm)', 100 * lv['hip'], 100 * .52 * H, .01)
    ys = np.linspace(.705 * H, .735 * H, 301)
    check('bust girth = analytic maximum near the bust points', res['bust'], max(hull_cm(y) for y in ys), 1e-3)
    dense = np.array([[*p, y] for y in np.linspace(.70 * H, .74 * H, 161) for p in man.section(y, 1440)])
    left = dense[dense[:, 0] > .03 * H]
    apex = left[int(np.argmax(left[:, 1]))]
    check('bust point level (cm)', 100 * res['landmarks']['bust_l'][1], 100 * apex[2], .006)
    check('bustSpan (flat peak: within two mesh edges)', res['bustSpan'], 200 * apex[0], .08)
    check('underbust girth at its level', res['underbust'], hull_cm(lv['underbust']), 1e-3)
    truth(lv['waist'] + .02 * H <= lv['underbust'] <= res['landmarks']['bust_l'][1] - .015 * H, 'underbust lies between waist and bust')
    check('inseam = crotch height', res['inseam'], 100 * .45 * H, .004)
    check('thigh', res['thigh'], 100 * 2 * np.pi * man.LEG_R, 1e-3)
    check('knee', res['knee'], 100 * 2 * np.pi * man.LEG_R, 1e-3)
    check('upperArm (plane perpendicular to the arm axis)', res['upperArm'], 100 * 2 * np.pi * man.ARM_R, 5e-3)
    body = _Body(v, f)
    for sgn, tag in ((1, 'left'), (-1, 'right')):
        axis = body.arm_axis[sgn]
        truth(axis is not None, f'{tag} arm axis found')
        if axis is not None:
            check(f'{tag} arm angle from vertical (deg)', np.degrees(np.arccos(axis[1][1])), 35., .01)
            check(f'{tag} arm radius (cm)', 100 * axis[2], 100 * man.ARM_R, .01)
    check('neck level (cm)', 100 * lv['neck'], 100 * .865 * H, .01)
    ys = np.r_[lv['waist'], np.arange(lv['waist'], lv['c7'], .0005)[1:], lv['c7']]
    prof = np.array([[y, -man.section(y, 720)[:, 1].max()] for y in ys])
    far = np.array([[.5 * (ys[0] + ys[-1]), 1e3]])
    hull = np.vstack((prof, far))[ConvexHull(np.vstack((prof, far))).vertices]
    want = 100 * (_perimeter(hull) - np.linalg.norm(prof[0] - far[0]) - np.linalg.norm(prof[-1] - far[0]))
    check('backLength = taut back profile from C7 to the waist', res['backLength'], want, 3e-3)
    truth(res['backLength'] <= res['detail']['backLengthSurface'] + 1e-6, 'taut back length <= surface length')
    truth(res['shoulders'] is not None and res['shoulders'] >= res['shouldersStraight'] > 0, 'shoulder arc >= straight width')
    L, R = res['landmarks'].get('shoulder_l'), res['landmarks'].get('shoulder_r')
    truth(L is not None and R is not None and abs(L[0] + R[0]) < .004 and abs(L[1] - R[1]) < .004, 'shoulder points symmetric')
    truth(res['frontLength'] > res['bustHeight'] > 0 and res['backWidth'] > 0, 'front lengths and back width measured')
    names = [k for k in MEASURES if res[k] is not None]
    truth(len(names) == len(MEASURES), f'all {len(MEASURES)} measures returned ({len(names)})')
    print('invariance')
    big = measure_body(v * 1.1, f)
    worst = max(abs(big[k] / res[k] - 1.1) for k in names)
    check('all measures scale linearly (x1.1), worst ratio', 1.1 + worst, 1.1, 1e-3)
    moved = measure_body(v + [.31, 4.2, -.17], f)
    worst = max(abs(moved[k] - res[k]) for k in names)
    check('translation changes nothing (worst difference, cm)', 1 + worst, 1., 1e-3)
    truth(abs(level_of(res, 'bust') - res['levels']['bust']['y_cm'] / 100) < 1e-12, 'level_of')
    levels = measure_levels(v, f)
    truth(all(abs(levels[k] - lv[k]) < 1e-5 for k in ('bust', 'underbust', 'waist', 'hip')), 'measure_levels agrees with measure_body')
    print('rings for a differentiable tape')
    yy = v[:, 1] - v[:, 1].min()
    for name, ring in measure_rings(v, f).items():
        a, b = ring['a'], ring['b']
        t = ((ring['y_m'] - yy[a]) / (yy[b] - yy[a]))[:, None]
        pts = (v[a] + t * (v[b] - v[a]))[:, [0, 2]]
        check(f'{name}: girth recomputed from ring edges', 100 * _perimeter(pts[ConvexHull(pts).vertices]), res[name], 1e-5)
        check(f'{name}: girth_at_level at the same level', girth_at_level(v, f, ring['y_m'], x_center=0.), res[name], 1e-5)
    print(f"{'ALL CHECKS PASSED' if not failed else str(len(failed)) + ' CHECK(S) FAILED: ' + ', '.join(failed)}")
    return len(failed)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(prog='python -m avatar.measure', description='Tape measurements of a body mesh.')
    parser.add_argument('mesh', nargs='?')
    parser.add_argument('--selftest', action='store_true', help='run the synthetic-shape checks and exit')
    parser.add_argument('--unit', default='m', choices=['m', 'cm', 'mm', 'dm'], help='unit of the mesh file')
    parser.add_argument('--height', type=float, help='cm; rescale a mesh of unknown scale to this height')
    parser.add_argument('--tape', help='JSON file {measure: cm} to compare with')
    parser.add_argument('--sex', default='female', choices=['female', 'male'])
    parser.add_argument('--group', help='OBJ group to keep (e.g. body)')
    parser.add_argument('--landmarks', help='JSON file {name: y or [x, y, z]} in metres, mesh frame')
    parser.add_argument('--json', help='write the full result to this file')
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    if args.selftest:
        return 1 if _selftest() else 0
    if not args.mesh:
        parser.error('mesh is required')
    read = lambda p: json.loads(open(p, encoding='utf-8-sig').read())
    tape = read(args.tape) if args.tape else {}
    tape = tape.get('measurements_cm', tape) if isinstance(tape, dict) else {}
    tape = {k: float(v) for k, v in tape.items() if isinstance(v, (int, float))}
    vertices, faces = load_mesh(args.mesh, args.unit, args.group)
    if args.height:
        vertices = vertices * (args.height / 100. / np.ptp(vertices[:, 1]))
    result = measure_body(vertices, faces, read(args.landmarks) if args.landmarks else None, args.sex)
    print(format_table(result, tape))
    if args.json:
        with open(args.json, 'w', encoding='utf-8') as stream:
            json.dump(result, stream, ensure_ascii=False, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
