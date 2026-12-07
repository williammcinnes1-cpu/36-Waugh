"""Landscape layer for 337 Prior Road (model frame: x along the pool, y up, z away from the house; metres): a timber
deck and pergola with vines and seating between the pool and the house (the pool's eastern side), a country-style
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

    # ---- timber deck and pergola between the pool and the house (the pool's eastern side)
    dx0, dx1, dz0, dz1 = cx - 4.0, cx + 4.0, 37.2, PAV[2]
    t.box("joist", dx0, dx1, G0, TOP - 0.03, dz0, dz1)
    z = dz0
    while z < dz1 - 0.01:                                            # decking boards running along x
        t.box("deck", dx0, dx1, TOP - 0.03, TOP, z, min(z + 0.135, dz1)); z += 0.145
    H = 2.7
    posts_x = (dx0 + 0.15, cx, dx1 - 0.15)
    posts_z = (dz0 + 0.15, dz1 - 0.15)
    for px in posts_x:
        for pz in posts_z:
            t.box("timber", px - 0.075, px + 0.075, TOP, TOP + H, pz - 0.075, pz + 0.075)
    for pz in posts_z:                                               # beams
        t.box("timber", dx0 - 0.3, dx1 + 0.3, TOP + H - 0.25, TOP + H, pz - 0.05, pz + 0.05)
    x = dx0 - 0.2
    while x <= dx1 + 0.21:                                           # rafters
        t.box("timber", x - 0.025, x + 0.025, TOP + H, TOP + H + 0.2, dz0 - 0.3, dz1 + 0.3); x += 0.6
    # vines: up every post, and a loose canopy over the rafters (denser towards the posts)
    for px in posts_x:
        for pz in posts_z:
            for k in range(6):
                y = TOP + 0.3 + k * 0.42
                t.blob("vine", px + rnd.uniform(-0.1, 0.1), y, pz + rnd.uniform(-0.1, 0.1), 0.28, 0.3, 0.28, rnd=rnd)
    for i in range(60):
        vx = rnd.uniform(dx0, dx1); vz = rnd.uniform(dz0, dz1)
        near = min(math.hypot(vx - px, vz - pz) for px in posts_x for pz in posts_z)
        if rnd.random() < 0.85 - 0.12 * near:
            t.blob("vine", vx, TOP + H + 0.28, vz, rnd.uniform(0.5, 0.9), 0.18, rnd.uniform(0.5, 0.9), rnd=rnd)
    for i in range(14):                                              # trailing bits hanging from the beams
        vx = rnd.uniform(dx0, dx1); pz = rnd.choice(posts_z)
        t.blob("vine", vx, TOP + H - 0.35, pz + rnd.uniform(-0.1, 0.1), 0.22, 0.4, 0.15, rnd=rnd)
    # seating: L-shaped lounge on the house side, coffee table, two armchairs facing it
    sz0 = dz0 + 0.45
    t.box("lounge", cx - 2.6, cx + 1.6, TOP, TOP + 0.42, sz0, sz0 + 0.85)
    t.box("cushion", cx - 2.6, cx + 1.6, TOP + 0.42, TOP + 0.8, sz0, sz0 + 0.2)
    t.box("lounge", cx - 2.6, cx - 1.75, TOP, TOP + 0.42, sz0 + 0.85, sz0 + 2.4)
    t.box("cushion", cx - 2.6, cx - 2.4, TOP + 0.42, TOP + 0.8, sz0 + 0.85, sz0 + 2.4)
    t.box("cushion", cx - 2.55, cx + 1.55, TOP + 0.42, TOP + 0.5, sz0 + 0.2, sz0 + 0.85)
    t.box("timber", cx - 0.9, cx + 0.5, TOP + 0.38, TOP + 0.43, sz0 + 1.3, sz0 + 2.1)
    t.box("timber", cx - 0.85, cx + 0.45, TOP, TOP + 0.38, sz0 + 1.35, sz0 + 2.05)
    for ax in (cx - 0.9, cx + 0.5):
        t.box("lounge", ax - 0.38, ax + 0.38, TOP, TOP + 0.42, sz0 + 2.6, sz0 + 3.35)
        t.box("cushion", ax - 0.38, ax + 0.38, TOP + 0.42, TOP + 0.75, sz0 + 3.15, sz0 + 3.35)

    # ---- country-style white picket pool fence (1.2 m), gate onto the deck
    fx0, fx1, fz0, fz1 = L["fence"]
    gate = (cx - 0.5, cx + 0.5)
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
            (PAV[1], PAV[1] + W, PAV[2], PAV[3] + W),                  # south-east end
            (PAV[0], PAV[1], PAV[3], PAV[3] + W)]                      # far side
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
    for tx, tz in ((PAV[0] - 0.75, PAV[3] + 0.75), (PAV[1] + 0.75, PAV[3] + 0.75), (PAV[0] - 0.75, PAV[2] + 0.8), (PAV[1] + 0.75, PAV[2] + 0.8)):
        t.box("trunk", tx - 0.07, tx + 0.07, G0, G0 + 2.0, tz - 0.07, tz + 0.07)
        t.blob("tree", tx, G0 + 2.9, tz, 1.3, 1.1, 1.3, seg=9, ring=6, rnd=rnd)
    # climbing roses / vines on the deck-side fence run either side of the gate
    for gx in (gate[0] - 1.2, gate[1] + 1.2, fx0 + 1.2, fx1 - 1.2):
        for k in range(4):
            t.blob("vine", gx + rnd.uniform(-0.25, 0.25), TOP + 0.3 + k * 0.3, fz0 - 0.12, 0.3, 0.25, 0.12, rnd=rnd)
    info = {"deck": [round(dx0, 2), round(dx1, 2), dz0, round(dz1, 2)], "pergola_height": H,
            "fence": [round(v, 2) for v in (fx0, fx1, fz0, fz1)], "beds": [[round(v, 2) for v in b] for b in beds]}
    return {k: np.array(v, float) for k, v in t.k.items()}, info


if __name__ == "__main__":
    k, info = build()
    print(info, {kk: len(v) // 3 for kk, v in k.items()})
