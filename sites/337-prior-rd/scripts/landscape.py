"""Landscape layer for 337 Prior Road (model frame: x along the pool, y up, z away from the house; metres): an L-shaped
timber deck and pergola with vines and seating at the southern end (one arm along the house, one down the pool's
south-east end), a paved landing outside the new bifold doors, a country-style
white picket pool fence with a gate onto the deck, and cottage-garden beds (lavender, roses, low hedging, small
ornamental trees) outside the fence. Returns triangles per material kind.

Pool fence: pickets 70 mm with 90 mm gaps, 1.2 m high, rails on the pool side (intent of AS 1926.1; confirm details
with the certifier).
"""
import json, math, random
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


class Tris:
    def __init__(self):
        self.k = {}

    def tri(self, kind, a, b, c):
        self.k.setdefault(kind, []).extend([a, b, c])

    def quad(self, kind, a, b, c, d):
        self.tri(kind, a, b, c); self.tri(kind, a, c, d)

    def box(self, kind, x0, x1, y0, y1, z0, z1):
        P = [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
        for f in ((0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)):
            self.quad(kind, *[P[i] for i in f])

    def blob(self, kind, cx, cy, cz, rx, ry, rz, seg=7, ring=5, rnd=None):
        """low-poly ellipsoid (bush, canopy, vine cluster), slightly irregular"""
        pts = []
        for i in range(ring + 1):
            th = math.pi * i / ring
            row = []
            for j in range(seg):
                ph = 2 * math.pi * j / seg
                j_ = 1 + (rnd.uniform(-0.12, 0.12) if rnd and 0 < i < ring else 0)
                row.append((cx + rx * j_ * math.sin(th) * math.cos(ph), cy + ry * math.cos(th), cz + rz * j_ * math.sin(th) * math.sin(ph)))
            pts.append(row)
        for i in range(ring):
            for j in range(seg):
                a, b = pts[i][j], pts[i][(j + 1) % seg]
                c, d = pts[i + 1][(j + 1) % seg], pts[i + 1][j]
                self.quad(kind, a, b, c, d)


def build():
    L = json.load(open(DATA / "pool_layout.json"))
    G0 = L["ground"]
    TOP = G0 + 0.15
    M0, S0, PAV = L["main"], L["step"], L["pavers_outer"]
    cx = (M0[0] + M0[1]) / 2
    rnd = random.Random(7)
    t = Tris()

    # ---- L-shaped timber deck and pergola at the southern (south-south-east) end: one arm along the house, one arm down
    #      the pool's south-east end; vines on every post and over the rafters; seating in the corner
    H = 2.7
    armA = (11.6, PAV[1] + 4.0, 37.2, PAV[2])                          # along the house (x0, x1, z0, z1)
    armB = (PAV[1], PAV[1] + 4.0, PAV[2], PAV[3] - 2.0)                 # down the pool's south-east end
    for (x0, x1, z0, z1), along_x in ((armA, True), (armB, False)):
        t.box("joist", x0, x1, G0, TOP - 0.03, z0, z1)
        if along_x:
            z = z0
            while z < z1 - 0.01: t.box("deck", x0, x1, TOP - 0.03, TOP, z, min(z + 0.135, z1)); z += 0.145
        else:
            x = x0
            while x < x1 - 0.01: t.box("deck", x, min(x + 0.135, x1), TOP - 0.03, TOP, z0, z1); x += 0.145
    posts = set()
    for v in (armA[0] + 0.15, (armA[0] + armB[0]) / 2, armB[0] + 0.15, armA[1] - 0.15):
        for w_ in (armA[2] + 0.15, armA[3] - 0.15):
            posts.add((round(v, 3), round(w_, 3)))
    for w_ in ((armB[2] + armB[3]) / 2, armB[3] - 0.15):
        for v in (armB[0] + 0.15, armB[1] - 0.15):
            posts.add((round(v, 3), round(w_, 3)))
    posts.discard((round(armB[0] + 0.15, 3), round(armA[3] - 0.15, 3)))   # keep the corner open onto the pool area
    for px, pz in posts:
        t.box("timber", px - 0.075, px + 0.075, TOP, TOP + H, pz - 0.075, pz + 0.075)
    for pz in (armA[2] + 0.15, armA[3] - 0.15):                         # arm A beams (along x)
        t.box("timber", armA[0] - 0.3, armA[1] + 0.3, TOP + H - 0.25, TOP + H, pz - 0.05, pz + 0.05)
    for px in (armB[0] + 0.15, armB[1] - 0.15):                         # arm B beams (along z)
        t.box("timber", px - 0.05, px + 0.05, TOP + H - 0.25, TOP + H, armA[3] - 0.3, armB[3] + 0.3)
    x = armA[0] - 0.2
    while x <= armA[1] + 0.21:                                          # arm A rafters (along z)
        t.box("timber", x - 0.025, x + 0.025, TOP + H, TOP + H + 0.2, armA[2] - 0.3, armA[3] + 0.3); x += 0.6
    z = armA[3] + 0.4
    while z <= armB[3] + 0.21:                                          # arm B rafters (along x)
        t.box("timber", armB[0] - 0.3, armB[1] + 0.3, TOP + H, TOP + H + 0.2, z - 0.025, z + 0.025); z += 0.6
    for px, pz in posts:
        for k in range(6):
            t.blob("vine", px + rnd.uniform(-0.1, 0.1), TOP + 0.3 + k * 0.42, pz + rnd.uniform(-0.1, 0.1), 0.28, 0.3, 0.28, rnd=rnd)
    corner = (armB[0], armB[1], armA[2], armA[3])                       # where the two arms meet: fixed roof
    in_corner = lambda x, z: corner[0] - 0.4 < x < corner[1] + 0.4 and corner[2] - 0.4 < z < corner[3] + 0.4
    for arm in (armA, armB):
        for i in range(40):
            vx = rnd.uniform(arm[0], arm[1]); vz = rnd.uniform(arm[2], arm[3])
            near = min(math.hypot(vx - px, vz - pz) for px, pz in posts)
            if rnd.random() < 0.85 - 0.12 * near and not in_corner(vx, vz):
                t.blob("vine", vx, TOP + H + 0.28, vz, rnd.uniform(0.5, 0.9), 0.18, rnd.uniform(0.5, 0.9), rnd=rnd)
    # fixed roof over the corner: low-slope sheet-metal skillion on purlins, falling away from the house, gutter on the
    # low (pool-side) edge
    rx0, rx1, rz0, rz1 = corner[0] - 0.3, corner[1] + 0.3, corner[2] - 0.3, corner[3] + 0.3
    yh, yl = TOP + H + 0.42, TOP + H + 0.24                             # high side (house) and low side
    yat = lambda z: yh + (yl - yh) * (z - rz0) / (rz1 - rz0)
    t.quad("roofsheet", (rx0, yh, rz0), (rx1, yh, rz0), (rx1, yl, rz1), (rx0, yl, rz1))
    t.quad("roofsheet", (rx0, yh - 0.03, rz0), (rx0, yl - 0.03, rz1), (rx1, yl - 0.03, rz1), (rx1, yh - 0.03, rz0))
    for xe in (rx0, rx1):                                                # side flashings
        t.quad("flashing", (xe, yh - 0.1, rz0), (xe, yh + 0.01, rz0), (xe, yl + 0.01, rz1), (xe, yl - 0.1, rz1))
    t.quad("flashing", (rx0, yh - 0.12, rz0), (rx1, yh - 0.12, rz0), (rx1, yh + 0.01, rz0), (rx0, yh + 0.01, rz0))
    t.box("flashing", rx0, rx1, yl - 0.14, yl - 0.02, rz1, rz1 + 0.12)  # gutter
    z = rz0 + 0.4
    while z < rz1 - 0.2:                                                # purlins between rafters and sheet
        t.box("timber", rx0 + 0.1, rx1 - 0.1, TOP + H + 0.2, yat(z) - 0.03, z - 0.035, z + 0.035); z += 1.0
    # seating in the corner of the L: lounge along the house-side edge, return down arm B, coffee table, two armchairs
    cxA, sz0 = armB[0] + 0.3, armA[2] + 0.45
    t.box("lounge", cxA - 4.0, cxA + 3.2, TOP, TOP + 0.42, sz0, sz0 + 0.85)
    t.box("cushion", cxA - 4.0, cxA + 3.2, TOP + 0.42, TOP + 0.8, sz0, sz0 + 0.2)
    t.box("cushion", cxA - 3.95, cxA + 3.15, TOP + 0.42, TOP + 0.5, sz0 + 0.2, sz0 + 0.85)
    t.box("lounge", armB[1] - 1.3, armB[1] - 0.45, TOP, TOP + 0.42, sz0 + 0.85, sz0 + 3.0)
    t.box("cushion", armB[1] - 0.65, armB[1] - 0.45, TOP + 0.42, TOP + 0.8, sz0 + 0.85, sz0 + 3.0)
    tcx, tcz = armB[0] + 1.4, sz0 + 1.8
    t.box("timber", tcx - 0.7, tcx + 0.7, TOP + 0.38, TOP + 0.43, tcz - 0.4, tcz + 0.4)
    t.box("timber", tcx - 0.65, tcx + 0.65, TOP, TOP + 0.38, tcz - 0.35, tcz + 0.35)
    for ax in (tcx - 2.6, tcx - 1.6):
        t.box("lounge", ax - 0.38, ax + 0.38, TOP, TOP + 0.42, tcz + 0.2, tcz + 0.95)
        t.box("cushion", ax - 0.38, ax + 0.38, TOP + 0.42, TOP + 0.75, tcz + 0.75, tcz + 0.95)
    # paved landing outside the new bifold doors (house wall to the pool area)
    door = L.get("door", (8.63, 11.52))
    t.box("paving", door[0] - 0.4, min(door[1] + 0.4, armA[0]), G0, TOP, 33.45, PAV[2])
    dx0, dx1, dz0, dz1 = armA[0], armA[1], armA[2], armB[3]

    # ---- country-style white picket pool fence (1.2 m), gate onto the deck
    fx0, fx1, fz0, fz1 = L["fence"]
    gate = (13.5, 14.5)                                               # opens onto the pergola's house-side arm
    runs = [((fx0, fz0), (fx1, fz0)), ((fx1, fz0), (fx1, fz1)), ((fx1, fz1), (fx0, fz1)), ((fx0, fz1), (fx0, fz0))]
    for (xa, za), (xb, zb) in runs:
        Lr = math.hypot(xb - xa, zb - za); ux, uz = (xb - xa) / Lr, (zb - za) / Lr
        nx, nz = uz, -ux
        inward = 1 if ((cx - xa) * nx + ((M0[2] + M0[3]) / 2 - za) * nz) > 0 else -1     # pool side
        s = 0.0
        while s <= Lr:
            px, pz = xa + ux * s, za + uz * s
            in_gate = abs(za - zb) < 1e-6 and za == fz0 and gate[0] - 0.05 < px < gate[1] + 0.05
            if not in_gate:
                hx, hz = 0.035 if abs(ux) > 0.5 else 0.01, 0.01 if abs(ux) > 0.5 else 0.035
                t.box("picket", px - hx, px + hx, TOP + 0.08, TOP + 1.2, pz - hz, pz + hz)
            s += 0.16
        k = 0
        while k * 2.4 <= Lr + 0.01:                                   # posts with caps
            px, pz = xa + ux * min(k * 2.4, Lr), za + uz * min(k * 2.4, Lr)
            t.box("picket", px - 0.05, px + 0.05, G0, TOP + 1.3, pz - 0.05, pz + 0.05)
            t.box("picket", px - 0.07, px + 0.07, TOP + 1.3, TOP + 1.34, pz - 0.07, pz + 0.07)
            k += 1
        for ry in (TOP + 0.25, TOP + 1.05):                           # rails on the pool side
            ox, oz = nx * inward * 0.04, nz * inward * 0.04
            x0_, x1_ = sorted((xa + ox, xb + ox)); z0_, z1_ = sorted((za + oz, zb + oz))
            t.box("picket", x0_ - 0.02, x1_ + 0.02, ry, ry + 0.07, z0_ - 0.02, z1_ + 0.02)
    for gx in (gate[0], gate[1]):                                     # gate posts
        t.box("picket", gx - 0.05, gx + 0.05, G0, TOP + 1.3, fz0 - 0.05, fz0 + 0.05)
    x = gate[0] + 0.1
    while x < gate[1] - 0.05:                                         # gate pickets
        t.box("picket", x - 0.035, x + 0.035, TOP + 0.1, TOP + 1.18, fz0 - 0.03, fz0 - 0.01); x += 0.16

    # ---- cottage garden beds outside the fence (not the deck side): mulch, lavender, roses, low hedge, small trees
    W = 1.5                                                            # bed width, just outside the pavers
    beds = [(PAV[0] - W, PAV[0], PAV[2], PAV[3] + W),                  # north-west end
            (PAV[0], PAV[1] + 4.0, PAV[3], PAV[3] + W),                # far side, running past the pergola
            (PAV[1], PAV[1] + 4.0, PAV[3] - 2.0, PAV[3])]              # end of the pergola arm
    for x0, x1, z0, z1 in beds:
        t.box("mulch", x0, x1, G0, G0 + 0.06, z0, z1)
        along_x = (x1 - x0) > (z1 - z0)
        n = int(((x1 - x0) if along_x else (z1 - z0)) / 0.75)
        for i in range(n):
            f = (i + 0.5) / n
            for row, off in ((0, 0.3), (1, 0.7)):
                bx = x0 + (x1 - x0) * (f if along_x else off)
                bz = z0 + (z1 - z0) * (off if along_x else f)
                bx += rnd.uniform(-0.12, 0.12); bz += rnd.uniform(-0.12, 0.12)
                kind = ("hedge" if row == 0 else rnd.choice(["lavender", "lavender", "rose", "rose_bloom", "salvia"]))
                if kind == "hedge":
                    t.blob(kind, bx, G0 + 0.32, bz, 0.38, 0.32, 0.38, rnd=rnd)
                elif kind == "lavender":
                    t.blob(kind, bx, G0 + 0.3, bz, 0.35, 0.28, 0.35, rnd=rnd)
                elif kind == "salvia":
                    t.blob(kind, bx, G0 + 0.4, bz, 0.3, 0.38, 0.3, rnd=rnd)
                else:
                    t.blob("rose", bx, G0 + 0.45, bz, 0.4, 0.42, 0.4, rnd=rnd)
                    if kind == "rose_bloom":
                        for _ in range(5):
                            a = rnd.uniform(0, 2 * math.pi)
                            t.blob("bloom", bx + 0.32 * math.cos(a), G0 + rnd.uniform(0.5, 0.8), bz + 0.32 * math.sin(a), 0.07, 0.07, 0.07, seg=5, ring=3)
    for tx, tz in ((PAV[0] - 0.75, PAV[3] + 0.75), (PAV[1] + 3.2, PAV[3] + 0.75), (PAV[0] - 0.75, PAV[2] + 0.8)):
        t.box("trunk", tx - 0.07, tx + 0.07, G0, G0 + 2.0, tz - 0.07, tz + 0.07)
        t.blob("tree", tx, G0 + 2.9, tz, 1.3, 1.1, 1.3, seg=9, ring=6, rnd=rnd)
    # climbing roses / vines on the deck-side fence run either side of the gate
    for gx in (gate[0] - 1.2, fx0 + 1.2, cx):
        for k in range(4):
            t.blob("vine", gx + rnd.uniform(-0.25, 0.25), TOP + 0.3 + k * 0.3, fz0 - 0.12, 0.3, 0.25, 0.12, rnd=rnd)
    # ---- retractable folding-arm awnings on the pool-facing (west-south-west) wall: over the window, the bifold doors and
    #      the two east-wing windows. Cassette under the eaves, fabric pitched down 10 deg, front bar with a valance,
    #      two folding arms. "awning"/"awning_arm" are the extended parts (the viewer can retract them); "cassette" stays.
    AWN = [(4.36, 6.78, 21.05, 33.34, 2.4), (8.63, 11.52, 21.05, 33.34, 2.4),      # (x0, x1, window head y, wall face z, projection)
           (15.34, 17.75, 20.92, 34.44, 2.2), (18.85, 21.27, 20.92, 34.44, 2.2)]
    pitch = math.radians(10)                                            # ~2 m headroom at the front bar
    awnings = []
    for x0, x1, head, zf, proj in AWN:
        a0, a1 = x0 - 0.25, x1 + 0.25
        yt = head + 0.2
        t.box("cassette", a0 - 0.05, a1 + 0.05, yt - 0.06, yt + 0.14, zf, zf + 0.22)
        zb, yb = zf + 0.2 + proj * math.cos(pitch), yt - proj * math.sin(pitch)
        t.quad("awning", (a0, yt, zf + 0.2), (a1, yt, zf + 0.2), (a1, yb, zb), (a0, yb, zb))
        t.box("awning_arm", a0, a1, yb - 0.05, yb + 0.03, zb - 0.04, zb + 0.04)               # front bar
        t.quad("awning", (a0, yb, zb + 0.04), (a1, yb, zb + 0.04), (a1, yb - 0.18, zb + 0.04), (a0, yb - 0.18, zb + 0.04))   # valance
        for ax in (a0 + 0.15, a1 - 0.15):                                                     # folding arms (elbow down)
            ex, ey, ez = ax, yt - 0.35, zf + 0.2 + proj * 0.55
            for (p0, p1) in (((ax, yt - 0.12, zf + 0.22), (ex, ey, ez)), ((ex, ey, ez), (ax, yb - 0.02, zb - 0.05))):
                n = 6
                for k in range(n):
                    q0 = [p0[j] + (p1[j] - p0[j]) * k / n for j in range(3)]
                    q1 = [p0[j] + (p1[j] - p0[j]) * (k + 1) / n for j in range(3)]
                    lo = [min(q0[j], q1[j]) for j in range(3)]; hi = [max(q0[j], q1[j]) for j in range(3)]
                    t.box("awning_arm", lo[0] - 0.02, hi[0] + 0.02, lo[1] - 0.02, hi[1] + 0.02, lo[2] - 0.02, hi[2] + 0.02)
        awnings.append([round(a0, 2), round(a1, 2), round(zf, 2), round(zb + 0.04, 2), round(yb - 0.18 - G0, 2)])
    info = {"awnings": awnings, "deck": [round(dx0, 2), round(dx1, 2), dz0, round(dz1, 2)], "armA": [round(v, 2) for v in armA],
            "armB": [round(v, 2) for v in armB], "fixed_roof": [round(v, 2) for v in (rx0, rx1, rz0, rz1)], "landing": [door[0] - 0.4, min(door[1] + 0.4, armA[0]), 33.45, round(PAV[2], 2)], "pergola_height": H,
            "fence": [round(v, 2) for v in (fx0, fx1, fz0, fz1)], "beds": [[round(v, 2) for v in b] for b in beds]}
    return {k: np.array(v, float) for k, v in t.k.items()}, info


if __name__ == "__main__":
    k, info = build()
    print(info, {kk: len(v) // 3 for kk, v in k.items()})
