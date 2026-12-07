"""Add a pool to 337_Prior_Rd_Bilbul.STEP without changing the house: the placeholder rectangle is replaced by a pool the
same size as 10 Mancini Drive (T: 12.0 x 4.4 m + 4.4 x 2.4 m step-out), moved 4 m further from the house, step-out on
the house side, pavers 1.6 m wide round it, 0.15 m above the ground (fence and garden: scripts/landscape.py). Writes a STEP and a triangle
mesh with a kind per triangle."""
import json, sys
import numpy as np
import gmsh

MM = 1000.0
G0, FLOOR = 18.413, 18.796                    # model ground and floor (m)
POOL = (5.22, 12.729, 39.105, 43.256)         # placeholder rectangle (x0, x1, z0, z1)
POOL_DEPTH = 1.6

gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
occ = gmsh.model.occ
occ.importShapes(sys.argv[1]); occ.synchronize()
B = lambda x0, x1, y0, y1, z0, z1: occ.addBox(x0 * MM, y0 * MM, z0 * MM, (x1 - x0) * MM, (y1 - y0) * MM, (z1 - z0) * MM)
kinds = {}
# 1. the house is left as modelled except one change the client asked for: the second big window in the south wall
#    (x 8.63-11.52 m, facing the pool) becomes 3-panel bifold doors (opening cut to the floor)
DOOR = (8.63, 11.52); HEAD = 21.05; WALL_Z = (32.95, 33.75)
out, _ = occ.cut([(3, 4)], [(3, B(DOOR[0], DOOR[1], FLOOR - 0.01, HEAD, *WALL_Z))])
zc = 33.29
w = (DOOR[1] - DOOR[0]) / 3
for k in range(3):
    p0, p1 = DOOR[0] + k * w, DOOR[0] + (k + 1) * w
    f = 0.05
    for bx in ((p0, p0 + f, FLOOR, HEAD), (p1 - f, p1, FLOOR, HEAD), (p0, p1, FLOOR, FLOOR + 0.09), (p0, p1, HEAD - f, HEAD)):
        kinds[B(bx[0], bx[1], bx[2], bx[3], zc - 0.03, zc + 0.03)] = "frame"
    kinds[B(p0 + f, p1 - f, FLOOR + 0.09, HEAD - f, zc - 0.005, zc + 0.005)] = "glass"
# 2. drop the placeholder sheet
occ.remove([(3, 6)], recursive=True)
# 4. pool the same size as 10 Mancini Drive: 12.0 x 4.4 m main body + 4.4 x 2.4 m step-out (T), centred on the
#    placeholder, house-side edge kept, step-out away from the house; pavers 1.6 m wide round it (as at Mancini),
#    joined to a terrace at floor level from the bifold doors
cx = (POOL[0] + POOL[1]) / 2
SHIFT = 4.0                                                       # a further 4 m away from the house
S0 = (cx - 2.2, cx + 2.2, POOL[2] + SHIFT, POOL[2] + SHIFT + 2.4) # step-out on the house side
M0 = (cx - 6.0, cx + 6.0, S0[3], S0[3] + 4.4)                     # main body beyond it
TOP = G0 + 0.15                                                   # pavers just above the ground
MARGIN = 1.6
PAV = (M0[0] - MARGIN, M0[1] + MARGIN, S0[2] - MARGIN, M0[3] + MARGIN)
terr = [(3, B(PAV[0], PAV[1], G0, TOP, PAV[2], PAV[3]))]
holes = [(3, B(M0[0], M0[1], TOP - POOL_DEPTH, TOP + 0.1, M0[2], M0[3])), (3, B(S0[0], S0[1], TOP - POOL_DEPTH, TOP + 0.1, S0[2], S0[3] + 0.0))]
terr, _ = occ.cut(terr, holes)
for d, t in terr: kinds[t] = "paving"
for r in (M0, S0):
    kinds[B(r[0], r[1], TOP - POOL_DEPTH, TOP - 0.15, r[2], r[3])] = "water"
cop_out, _ = occ.fuse([(3, B(M0[0] - 0.3, M0[1] + 0.3, TOP, TOP + 0.04, M0[2] - 0.3, M0[3] + 0.3))],
                      [(3, B(S0[0] - 0.3, S0[1] + 0.3, TOP, TOP + 0.04, S0[2] - 0.3, S0[3]))])
cop_in, _ = occ.fuse([(3, B(M0[0], M0[1], TOP - 0.1, TOP + 0.1, M0[2], M0[3]))], [(3, B(S0[0], S0[1], TOP - 0.1, TOP + 0.1, S0[2], S0[3] + 0.01))])
cop, _ = occ.cut(cop_out, cop_in)
for d, t in cop: kinds[t] = "coping"
# 5. the pool fence and garden are built by scripts/landscape.py (country-style picket fence)
fx0, fx1, fz0, fz1 = M0[0] - 1.0, M0[1] + 1.0, S0[2] - 1.0, M0[3] + 1.0
json.dump({"door": DOOR, "main": M0, "step": S0, "pavers_outer": list(PAV),
           "fence": [fx0, fx1, fz0, fz1], "floor": FLOOR, "ground": G0}, open(sys.argv[3].replace(".npy", "_layout.json"), "w"))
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
