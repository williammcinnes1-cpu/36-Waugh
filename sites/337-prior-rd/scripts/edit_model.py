"""Edit 337_Prior_Rd_Bilbul.STEP: two big pool-facing windows -> 3-panel bifold doors (openings cut to the floor),
placeholder rectangle -> pool (same 7.51 x 4.15 m) set in a paved terrace at floor level from the doors to 1.5 m past
the pool, glass pool fence with a gate. Writes a modified STEP and a triangle mesh with a kind per triangle."""
import json, sys
import numpy as np
import gmsh

MM = 1000.0
G0, FLOOR = 18.413, 18.796                    # model ground and floor (m)
OPENINGS = [(4.36, 6.78), (8.63, 11.52)]      # the two big windows in the south wall (x, m)
HEAD = 21.05
WALL_Z = (32.95, 33.75)                       # cut through the wall thickness
POOL = (5.22, 12.729, 39.105, 43.256)         # placeholder rectangle (x0, x1, z0, z1)
POOL_DEPTH = 1.6

gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
occ = gmsh.model.occ
occ.importShapes(sys.argv[1]); occ.synchronize()
B = lambda x0, x1, y0, y1, z0, z1: occ.addBox(x0 * MM, y0 * MM, z0 * MM, (x1 - x0) * MM, (y1 - y0) * MM, (z1 - z0) * MM)
kinds = {}
# 1. openings to the floor in the wall solid (volume 4)
cutters = [(3, B(a, b, FLOOR - 0.01, HEAD, *WALL_Z)) for a, b in OPENINGS]
out, _ = occ.cut([(3, 4)], cutters)
# 2. drop the placeholder sheet
occ.remove([(3, 6)], recursive=True)
# 3. bifold doors: 3 panels per opening, aluminium frames + glass, set in the wall line
zc = 33.29
for a, b in OPENINGS:
    w = (b - a) / 3
    for k in range(3):
        p0, p1 = a + k * w, a + (k + 1) * w
        f = 0.05
        for box in ((p0, p0 + f, FLOOR, HEAD), (p1 - f, p1, FLOOR, HEAD), (p0, p1, FLOOR, FLOOR + 0.09), (p0, p1, HEAD - f, HEAD)):
            kinds[B(box[0], box[1], box[2], box[3], zc - 0.03, zc + 0.03)] = "frame"
        kinds[B(p0 + f, p1 - f, FLOOR + 0.09, HEAD - f, zc - 0.005, zc + 0.005)] = "glass"
# 4. pool the same size as 10 Mancini Drive: 12.0 x 4.4 m main body + 4.4 x 2.4 m step-out (T), centred on the
#    placeholder, house-side edge kept, step-out away from the house; pavers 1.6 m wide round it (as at Mancini),
#    joined to a terrace at floor level from the bifold doors
cx = (POOL[0] + POOL[1]) / 2
M0 = (cx - 6.0, cx + 6.0, POOL[2], POOL[2] + 4.4)                 # main body (x0, x1, z0, z1)
S0 = (cx - 2.2, cx + 2.2, M0[3], M0[3] + 2.4)                     # step-out
TOP = FLOOR - 0.02
MARGIN = 1.6
t1 = B(4.15, 13.6, G0, TOP, 33.36, 35.8)
t2 = B(M0[0] - MARGIN, M0[1] + MARGIN, G0, TOP, 35.8, S0[3] + MARGIN)
terr, _ = occ.fuse([(3, t1)], [(3, t2)])
holes = [(3, B(M0[0], M0[1], TOP - POOL_DEPTH, TOP + 0.1, M0[2], M0[3])), (3, B(S0[0], S0[1], TOP - POOL_DEPTH, TOP + 0.1, S0[2], S0[3] + 0.0))]
terr, _ = occ.cut(terr, holes)
for d, t in terr: kinds[t] = "paving"
for r in (M0, S0):
    kinds[B(r[0], r[1], TOP - POOL_DEPTH, TOP - 0.15, r[2], r[3])] = "water"
cop_out, _ = occ.fuse([(3, B(M0[0] - 0.3, M0[1] + 0.3, TOP, TOP + 0.04, M0[2] - 0.3, M0[3] + 0.3))],
                      [(3, B(S0[0] - 0.3, S0[1] + 0.3, TOP, TOP + 0.04, S0[2], S0[3] + 0.3))])
cop_in, _ = occ.fuse([(3, B(M0[0], M0[1], TOP - 0.1, TOP + 0.1, M0[2], M0[3]))], [(3, B(S0[0], S0[1], TOP - 0.1, TOP + 0.1, S0[2] - 0.01, S0[3]))])
cop, _ = occ.cut(cop_out, cop_in)
for d, t in cop: kinds[t] = "coping"
# 5. glass pool fence 1.2 m high, 1.0 m off the pool, gate in the house-side run
fx0, fx1, fz0, fz1 = M0[0] - 1.0, M0[1] + 1.0, M0[2] - 1.0, S0[3] + 1.0
gx = cx - 0.5
runs = [((fx0, fz0), (gx, fz0)), ((gx + 1.0, fz0), (fx1, fz0)), ((fx1, fz0), (fx1, fz1)), ((fx1, fz1), (fx0, fz1)), ((fx0, fz1), (fx0, fz0))]
for (xa, za), (xb, zb) in runs:
    if abs(za - zb) < 1e-6:
        kinds[B(min(xa, xb), max(xa, xb), TOP + 0.04, TOP + 1.24, za - 0.006, za + 0.006)] = "fence"
    else:
        kinds[B(xa - 0.006, xa + 0.006, TOP + 0.04, TOP + 1.24, min(za, zb), max(za, zb))] = "fence"
kinds[B(gx + 0.02, gx + 0.98, TOP + 0.06, TOP + 1.24, fz0 - 0.006, fz0 + 0.006)] = "fence"     # gate
json.dump({"main": M0, "step": S0, "pavers_outer": [M0[0] - MARGIN, M0[1] + MARGIN, 35.8, S0[3] + MARGIN],
           "fence": [fx0, fx1, fz0, fz1], "openings": OPENINGS, "floor": FLOOR, "ground": G0}, open(sys.argv[3].replace(".npy", "_layout.json"), "w"))
occ.synchronize()
gmsh.write(sys.argv[2])                                                            # modified STEP
gmsh.option.setNumber("Mesh.MeshSizeMax", 600); gmsh.option.setNumber("Mesh.MeshSizeMin", 30)
gmsh.option.setNumber("Mesh.Algorithm", 6)
gmsh.model.mesh.generate(2)
tris, kind_of = [], []
for d, vt in gmsh.model.getEntities(3):
    k = kinds.get(vt, "orig")
    for _, s in gmsh.model.getBoundary([(3, vt)], oriented=False):
        et, _, nodes = gmsh.model.mesh.getElements(2, abs(s))
        for t_, nd in zip(et, nodes):
            if t_ != 2:
                continue
            nd = np.array(nd).reshape(-1, 3)
            for tri in nd:
                xyz = [gmsh.model.mesh.getNode(int(n))[0] for n in tri]
                tris.append(xyz); kind_of.append(k)
T = np.array(tris, np.float32) / MM
np.save(sys.argv[3], T)
json.dump(kind_of, open(sys.argv[3].replace(".npy", "_kinds.json"), "w"))
print("tris", len(T), {k: kind_of.count(k) for k in set(kind_of)})
gmsh.finalize()
