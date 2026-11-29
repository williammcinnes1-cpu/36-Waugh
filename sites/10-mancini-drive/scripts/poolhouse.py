"""Pool house for 10 Mancini Drive: the IGES pool house along the pavers' north-west side (15.8 x 8.1 m), hipped roof
(15°) with a 30° through-gable centred on the pool. The gable carries a scissor-truss raked ceiling and runs out over
the pavers as an open porch on two pillars beside the pool. Open to the pool (no glass on the pool side), windows elsewhere, a galley
kitchen and a 6-seat table (under the raised ceiling) inside.

Geometry is built in the paver frame (u along the pavers from the south-west end to the north-east wall, v across from
the house side to the pool house; data/paver_frame.json) and returned as triangle lists per material, in MGA + height.
"""
import json, math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon, box
from shapely import constrained_delaunay_triangles

DATA = Path(__file__).resolve().parent.parent / "data"

# ---- design (metres, paver frame)
BAR = (0.0, 15.82, 9.84, 17.95)        # u0, u1, v0, v1: the IGES pool house, widened to butt the pavers
PORCH_V = 8.45                        # gable porch: pillar line over the pavers, beside the pool's step-out (pool edge v 8.27)
PORCH_OVER = 0.3                      # gable overhang past the pillars
PILLAR = 0.3                          # square pillars
SLAB = 0.07                           # slab top above ground
EAVE = 2.55                           # wall plate height above the slab
PITCH = math.radians(15)
OVER = 0.45                           # eave overhang
GABLE_U, GABLE_W = 7.55, 6.0          # through-gable over the bar, centred on the pool (u of the pool centre), 6 m wide
GABLE_PITCH = math.radians(30)        # steeper feature gable
CEIL_PITCH = math.radians(15)         # scissor truss: raked ceiling at half the roof pitch
T = 0.15                              # wall thickness

L_POLY = [(BAR[0], BAR[2]), (BAR[1], BAR[2]), (BAR[1], BAR[3]), (BAR[0], BAR[3])]


def openings():
    """per edge of L_POLY (edge i from vertex i to i+1): list of (s0, s1, z0, z1) along the edge from its start"""
    door, sill = (SLAB + 0.03, 2.4), (0.9, 2.2)
    return [
        [(0.6, 4.9, *door), (5.5, 10.3, *door), (10.9, 15.2, *door)],  # facing the pool: open bays (no glass)
        [(1.0, 3.4, *sill)],                                           # north-east end: window clear of the kitchen return
        [(1.5, 4.5, 1.3, 2.2), (5.9, 7.0, 1.3, 2.2), (9.5, 10.6, 1.3, 2.2), (11.3, 15.0, 1.3, 2.2)],  # outer side: kitchen
                                                                       # window, narrow windows either side of the
                                                                       # chimney breast, high window by the pool table
        [(2.0, 6.1, *sill)],                                           # south-west end: window
    ]


class Mesh:
    def __init__(self):
        self.k = {}

    def tri(self, kind, a, b, c):
        self.k.setdefault(kind, []).extend([a, b, c])

    def quad(self, kind, a, b, c, d):
        self.tri(kind, a, b, c); self.tri(kind, a, c, d)

    def box(self, kind, origin, ex, ey, h0, h1):
        """box from a base parallelogram origin + s*ex + t*ey (s, t in 0..1) between heights h0 and h1"""
        o = np.array(origin, float); ex = np.array(ex, float); ey = np.array(ey, float)
        P = [o, o + ex, o + ex + ey, o + ey]
        lo = [(p[0], p[1], h0) for p in P]; hi = [(p[0], p[1], h1) for p in P]
        self.quad(kind, *hi); self.quad(kind, *lo[::-1])
        for i in range(4):
            j = (i + 1) % 4
            self.quad(kind, lo[i], lo[j], hi[j], hi[i])

    def poly(self, kind, ring, z, flip=False):
        g = Polygon(ring)
        for t in constrained_delaunay_triangles(g).geoms:
            c = list(t.exterior.coords)[:3]
            if Polygon(c).area < 1e-9:
                continue
            pts = [(x, y, z if not callable(z) else z(x, y)) for x, y in c]
            self.tri(kind, *(pts[::-1] if flip else pts))


def build():
    m = Mesh()
    Lg = Polygon(L_POLY)
    # slab
    m.poly("slab", L_POLY, SLAB)
    ring = L_POLY + [L_POLY[0]]
    for (a, b), (c, d) in zip(ring[:-1], ring[1:]):
        m.quad("slab", (a, b, 0.0), (c, d, 0.0), (c, d, SLAB), (a, b, SLAB))
    # walls with openings, glass and frames
    for i, ops in enumerate(openings()):
        p, q = np.array(L_POLY[i]), np.array(L_POLY[(i + 1) % len(L_POLY)])
        L = np.linalg.norm(q - p); e = (q - p) / L
        n = np.array([-e[1], e[0]])
        mid = (p + q) / 2
        if Lg.contains(Polygon([tuple(mid + n * 0.05 + e * 0.01), tuple(mid + n * 0.05 - e * 0.01), tuple(mid + n * 0.06)]).centroid):
            n = -n                                                     # n points outside
        inward = -n * T
        segs, s = [], 0.0
        for s0, s1, z0, z1 in sorted(ops):
            if s0 > s:
                segs.append((s, s0, SLAB, EAVE))
            segs.append((s0, s1, SLAB, z0)); segs.append((s0, s1, z1, EAVE))
            s = s1
        if s < L:
            segs.append((s, L, SLAB, EAVE))
        for s0, s1, z0, z1 in segs:
            if s1 - s0 > 1e-3 and z1 - z0 > 1e-3:
                m.box("wall", p + e * s0, e * (s1 - s0), inward, z0, z1)
        for s0, s1, z0, z1 in ops:
            if i == 0:
                continue                                               # pool side is open: no glass, no frames
            a, b = p + e * s0 + inward / 2, p + e * s1 + inward / 2
            m.quad("glass", (*a, z0), (*b, z0), (*b, z1), (*a, z1))
            k = max(1, round((s1 - s0) / 1.5))
            for j in range(k + 1):                                     # mullions, head and sill
                c0 = p + e * (s0 + (s1 - s0) * j / k - 0.03) + inward * 0.35
                m.box("frame", c0, e * 0.06, inward * 0.3, z0, z1)
            for zz in (z0, z1 - 0.06):
                m.box("frame", p + e * s0 + inward * 0.35, e * (s1 - s0), inward * 0.3, zz, zz + 0.06)
    # roof: hipped bar (run through the corner) and hipped wing, plus a steeper through-gable over the middle of the bar,
    # centred on the pool. Each unit's roof is the lowest of its planes inside its rectangle; the combined roof is the
    # highest unit at each point, which gives the hips, the valleys and the gable meeting the hips properly.
    tp = math.tan(PITCH)
    ze = EAVE - OVER * tp
    gu0, gu1 = GABLE_U - GABLE_W / 2, GABLE_U + GABLE_W / 2
    tg = math.tan(GABLE_PITCH)

    def plane(ax, c, sgn, t):
        return (ax, c, sgn, t)

    def zf(pl):
        ax, c, sgn, t = pl
        z0 = EAVE - OVER * t
        return (lambda x, y: z0 + t * sgn * ((x if ax == "u" else y) - c))

    def hip_unit(r):
        u0, u1, v0, v1 = r
        h = min(u1 - u0, v1 - v0) / 2
        if (u1 - u0) >= (v1 - v0):
            A, B = (u0 + h, (v0 + v1) / 2), (u1 - h, (v0 + v1) / 2)
            F = [([(u0, v0), (u1, v0), B, A], plane("v", v0, 1, tp)), ([(u1, v1), (u0, v1), A, B], plane("v", v1, -1, tp)),
                 ([(u0, v1), (u0, v0), A], plane("u", u0, 1, tp)), ([(u1, v0), (u1, v1), B], plane("u", u1, -1, tp))]
        else:
            A, B = ((u0 + u1) / 2, v0 + h), ((u0 + u1) / 2, v1 - h)
            F = [([(u1, v0), (u1, v1), B, A], plane("u", u1, -1, tp)), ([(u0, v1), (u0, v0), A, B], plane("u", u0, 1, tp)),
                 ([(u0, v0), (u1, v0), A], plane("v", v0, 1, tp)), ([(u1, v1), (u0, v1), B], plane("v", v1, -1, tp))]
        return box(u0, v0, u1, v1), [(Polygon(f), pl) for f, pl in F]

    def gable_unit(r):
        u0, u1, v0, v1 = r
        um = (u0 + u1) / 2
        return box(u0, v0, u1, v1), [(Polygon([(u0, v0), (um, v0), (um, v1), (u0, v1)]), plane("u", u0, 1, tg)),
                                     (Polygon([(um, v0), (u1, v0), (u1, v1), (um, v1)]), plane("u", u1, -1, tg))]

    def higher(pl_other, pl_self, bound):
        """part of a box around `bound` where plane pl_other is above plane pl_self (half-plane clip)"""
        zo, zs = zf(pl_other), zf(pl_self)
        f0 = zo(0, 0) - zs(0, 0); fu = zo(1, 0) - zs(1, 0) - f0; fv = zo(0, 1) - zs(0, 1) - f0
        x0, y0, x1, y1 = bound.bounds
        big = box(x0 - 5, y0 - 5, x1 + 5, y1 + 5)
        if abs(fu) < 1e-12 and abs(fv) < 1e-12:
            return big if f0 > 0 else Polygon()
        pts = list(big.exterior.coords)[:-1]
        out = []
        val = lambda q: f0 + fu * q[0] + fv * q[1]
        for k in range(len(pts)):
            P, Q = pts[k], pts[(k + 1) % len(pts)]
            vp, vq = val(P), val(Q)
            if vp > 0: out.append(P)
            if (vp > 0) != (vq > 0):
                t = vp / (vp - vq); out.append((P[0] + t * (Q[0] - P[0]), P[1] + t * (Q[1] - P[1])))
        return Polygon(out) if len(out) >= 3 else Polygon()

    units = [hip_unit((BAR[0] - OVER, BAR[1] + OVER, BAR[2] - OVER, BAR[3] + OVER)),
             gable_unit((gu0 - OVER, gu1 + OVER, PORCH_V - PORCH_OVER, BAR[3] + OVER))]
    for i, (Ri, Fi) in enumerate(units):
        for F, pl in Fi:
            vis = F
            for j, (Rj, Fj) in enumerate(units):
                if j == i or not Rj.intersects(F):
                    continue
                cover = Rj
                for G, gl in Fj:
                    cover = cover.intersection(higher(gl, pl, Rj))
                vis = vis.difference(cover)
            vis = vis.buffer(0)
            for part in getattr(vis, "geoms", [vis]):
                if part.geom_type == "Polygon" and part.area > 1e-4:
                    m.poly("roof", list(part.exterior.coords)[:-1], zf(pl))
    outer = units[0][0]
    oc = list(outer.exterior.coords)
    for (a_, b_), (c_, d_) in zip(oc[:-1], oc[1:]):                   # fascia along the hip eaves
        m.quad("fascia", (a_, b_, ze - 0.2), (c_, d_, ze - 0.2), (c_, d_, ze), (a_, b_, ze))
    soff = outer.difference(Lg)
    for part in getattr(soff, "geoms", [soff]):                        # eave lining
        m.poly("soffit", list(part.exterior.coords)[:-1], ze - 0.2, flip=True)
    # gable ends: barge boards along the rakes, glazed triangle to the pool (up to the raked ceiling), clad above it
    gm = GABLE_U
    apex = EAVE + tg * GABLE_W / 2                                     # roof apex at the wall line
    capex = EAVE + math.tan(CEIL_PITCH) * GABLE_W / 2                  # scissor-truss ceiling apex
    for vw, glazed in ((BAR[2], True), (BAR[3], False)):
        vb = PORCH_V - PORCH_OVER if vw == BAR[2] else vw + OVER
        zb0 = EAVE - OVER * tg
        for (x0, z0), (x1, z1) in (((gu0 - OVER, zb0), (gm, apex + 0.0)), ((gm, apex), (gu1 + OVER, zb0))):
            m.quad("fascia", (x0, vb, z0 - 0.22), (x1, vb, z1 - 0.22), (x1, vb, z1 + 0.02), (x0, vb, z0 + 0.02))
        if glazed:
            # pool side is open: no gable glass; clad band above the raked ceiling only, beam at the plate
            m.tri("wall", (gu0, vw, EAVE), (gm, vw, apex), (gm, vw, capex))
            m.tri("wall", (gm, vw, capex), (gm, vw, apex), (gu1, vw, EAVE))
            m.box("fascia", (gu0, vw - 0.1), (GABLE_W, 0), (0, 0.2), EAVE - 0.3, EAVE)
        else:
            m.tri("wall", (gu0, vw, EAVE), (gu1, vw, EAVE), (gm, vw, apex))
    # ceilings: flat at the plate, except a scissor-truss raked ceiling under the gable
    flat = Lg.difference(box(gu0, BAR[2], gu1, BAR[3]))
    for part in getattr(flat, "geoms", [flat]):
        m.poly("soffit", list(part.exterior.coords)[:-1], EAVE, flip=True)
    tc = math.tan(CEIL_PITCH)
    for x0, x1 in ((gu0, gm), (gm, gu1)):
        z0 = EAVE + tc * min(x0 - gu0, gu1 - x0); z1 = EAVE + tc * min(x1 - gu0, gu1 - x1)
        m.quad("soffit", (x0, PORCH_V, z0), (x1, PORCH_V, z1), (x1, BAR[3], z1), (x0, BAR[3], z0))
    # open gable porch: two pillars beside the pool, a beam across them, clad gable band above the raked ceiling
    pc = PILLAR / 2
    for x in (gu0 + 0.2 + pc, gu1 - 0.2 - pc):
        m.box("pillar", (x - pc, PORCH_V - pc), (PILLAR, 0), (0, PILLAR), 0.0, EAVE)
        m.box("pillar", (x - pc - 0.05, PORCH_V - pc - 0.05), (PILLAR + 0.1, 0), (0, PILLAR + 0.1), 0.0, 0.25)   # plinth
    m.box("fascia", (gu0, PORCH_V - 0.1), (GABLE_W, 0), (0, 0.2), EAVE - 0.3, EAVE)
    m.tri("wall", (gu0, PORCH_V, EAVE), (gm, PORCH_V, apex), (gm, PORCH_V, capex))
    m.tri("wall", (gm, PORCH_V, capex), (gm, PORCH_V, apex), (gu1, PORCH_V, EAVE))
    for xe in (gu0 - OVER, gu1 + OVER):                                 # porch eave lining under the gable sides
        z = EAVE - OVER * tg
        m.quad("soffit", (xe, PORCH_V - PORCH_OVER, z), (xe, BAR[2] - OVER, z), (gu0 if xe < gm else gu1, BAR[2] - OVER, EAVE),
               (gu0 if xe < gm else gu1, PORCH_V - PORCH_OVER, EAVE))
    # ---- fit-out: kitchen in the east (north-east) back corner, open fireplace with chimney in the middle of the outer
    #      (north) wall, couch facing the fire under the raised ceiling, pool table at the west (south-west) end
    ib = BAR[3] - T                                                    # inner face of the outer wall
    ie = BAR[1] - T                                                    # inner face of the north-east end wall
    m.box("cabinet", (10.6, ib - 0.6), (ie - 10.6, 0), (0, 0.6), SLAB, SLAB + 0.86)          # L kitchen: back run
    m.box("bench", (10.58, ib - 0.62), (ie - 10.58, 0), (0, 0.62), SLAB + 0.86, SLAB + 0.9)
    m.box("cabinet", (ie - 0.6, 13.6), (0.6, 0), (0, ib - 0.6 - 13.6), SLAB, SLAB + 0.86)    # return along the end wall
    m.box("bench", (ie - 0.62, 13.58), (0.62, 0), (0, ib - 0.6 - 13.58), SLAB + 0.86, SLAB + 0.9)
    m.box("cabinet", (11.6, 14.6), (2.6, 0), (0, 0.9), SLAB, SLAB + 0.86)                  # island
    m.box("bench", (11.55, 14.55), (2.7, 0), (0, 1.0), SLAB + 0.86, SLAB + 0.9)
    # fireplace: stone breast inside, firebox and hearth, external chimney rising above the gable ridge
    fu0, fu1 = GABLE_U - 1.0, GABLE_U + 1.0
    m.box("stone", (fu0, ib - 0.45), (fu1 - fu0, 0), (0, 0.45), SLAB, EAVE)
    m.box("firebox", (GABLE_U - 0.55, ib - 0.47), (1.1, 0), (0, 0.05), SLAB + 0.35, SLAB + 1.2)
    m.box("fire", (GABLE_U - 0.4, ib - 0.44), (0.8, 0), (0, 0.04), SLAB + 0.38, SLAB + 0.7)
    m.box("stone", (fu0 - 0.1, ib - 1.05), (fu1 - fu0 + 0.2, 0), (0, 0.6), SLAB, SLAB + 0.25)     # hearth
    m.box("table", (fu0 - 0.1, ib - 0.52), (fu1 - fu0 + 0.2, 0), (0, 0.12), SLAB + 1.4, SLAB + 1.5)  # mantel
    m.box("stone", (fu0, BAR[3]), (fu1 - fu0, 0), (0, 0.7), 0.0, EAVE + 0.4)                    # external breast
    m.box("stone", (GABLE_U - 0.55, BAR[3] + 0.05), (1.1, 0), (0, 0.6), EAVE + 0.4, EAVE + tg * GABLE_W / 2 + 0.9)
    m.box("fascia", (GABLE_U - 0.62, BAR[3] - 0.02), (1.24, 0), (0, 0.74), EAVE + tg * GABLE_W / 2 + 0.9,
          EAVE + tg * GABLE_W / 2 + 1.0)                                                         # chimney cap
    # couch facing the fire, coffee table
    cu, cv = GABLE_U, 13.9
    m.box("couch", (cu - 1.25, cv - 0.45), (2.5, 0), (0, 0.9), SLAB, SLAB + 0.42)
    m.box("couch", (cu - 1.25, cv - 0.45), (2.5, 0), (0, 0.22), SLAB + 0.42, SLAB + 0.85)        # back (pool side)
    for x in (cu - 1.25, cu + 1.03):
        m.box("couch", (x, cv - 0.45), (0.22, 0), (0, 0.9), SLAB + 0.42, SLAB + 0.62)             # arms
    m.box("table", (cu - 0.6, cv + 1.0), (1.2, 0), (0, 0.6), SLAB + 0.38, SLAB + 0.42)
    m.box("table", (cu - 0.55, cv + 1.05), (1.1, 0), (0, 0.5), SLAB, SLAB + 0.38)
    # pool table (8 ft: 2.54 x 1.42 m) at the west end
    pu, pv = 3.4, 13.9
    m.box("table", (pu - 1.27, pv - 0.71), (2.54, 0), (0, 1.42), SLAB + 0.62, SLAB + 0.8)
    m.box("felt", (pu - 1.12, pv - 0.56), (2.24, 0), (0, 1.12), SLAB + 0.8, SLAB + 0.81)
    for a_ in (-1.0, 0.85):
        for b_ in (-0.5, 0.35):
            m.box("table", (pu + a_, pv + b_), (0.15, 0), (0, 0.15), SLAB, SLAB + 0.62)
    ridge = ze + tp * (BAR[3] - BAR[2] + 2 * OVER) / 2
    ridge = max(ridge, EAVE + tg * GABLE_W / 2)
    chimney_top = round(EAVE + tg * GABLE_W / 2 + 1.0, 2)
    info = {"footprint_m2": round(Lg.area, 1), "eave": EAVE, "pitch_deg": math.degrees(PITCH), "ridge": round(ridge, 2),
            "bar": f"{BAR[1] - BAR[0]:.1f} x {BAR[3] - BAR[2]:.1f} m", "ceiling_peak": round(EAVE + math.tan(CEIL_PITCH) * GABLE_W / 2, 2), "porch_depth": round(BAR[2] - PORCH_V, 2), "chimney_top": chimney_top}
    return m.k, Lg, info


def to_world(kinds, ground_z):
    """paver frame (u, v, z above ground) -> MGA easting, northing, AHD"""
    F = json.load(open(DATA / "paver_frame.json"))
    o, u, v = np.array(F["origin"]), np.array(F["u"]), np.array(F["v"])
    out = {}
    for k, pts in kinds.items():
        P = np.array(pts, float)
        E = o[0] + P[:, 0] * u[0] + P[:, 1] * v[0]
        N = o[1] + P[:, 0] * u[1] + P[:, 1] * v[1]
        out[k] = np.column_stack([E, N, P[:, 2] + ground_z])
    return out


def footprint_world():
    F = json.load(open(DATA / "paver_frame.json"))
    o, u, v = np.array(F["origin"]), np.array(F["u"]), np.array(F["v"])
    return Polygon([tuple(o + a * u + b * v) for a, b in L_POLY])


if __name__ == "__main__":
    k, Lg, info = build()
    print(info, {kk: len(vv) // 3 for kk, vv in k.items()})


def porch_world():
    """open gable porch (pillar line to the wall) and the two pillar squares, in MGA"""
    F = json.load(open(DATA / "paver_frame.json"))
    o, u, v = np.array(F["origin"]), np.array(F["u"]), np.array(F["v"])
    w = lambda a, b: tuple(o + a * u + b * v)
    gu0, gu1 = GABLE_U - GABLE_W / 2, GABLE_U + GABLE_W / 2
    porch = Polygon([w(gu0, PORCH_V), w(gu1, PORCH_V), w(gu1, BAR[2]), w(gu0, BAR[2])])
    pc = PILLAR / 2
    pillars = [Polygon([w(x - pc, PORCH_V - pc), w(x + pc, PORCH_V - pc), w(x + pc, PORCH_V + pc), w(x - pc, PORCH_V + pc)])
               for x in (gu0 + 0.2 + pc, gu1 - 0.2 - pc)]
    return porch, pillars
