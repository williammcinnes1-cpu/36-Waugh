"""3D site viewer data for 337 Prior Road, Bilbul: terrain from the NSW 5 m DEM draped with the 2014 aerial (plain and
with bushfire prone land tinted), lot boundary with edge lengths, 0.25 m contours.

Writes viewer/aerial.jpg, viewer/aerial_bushfire.jpg, viewer/site.json (viewer/index.html is the page).
"""
import json, math, sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from shapely.geometry import shape, LineString
from shapely import transform

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Aerial, lot_mga, DATA, SITE, TO_LL, TO_MGA

OUT = SITE / "viewer"
BF_COL = {3: (255, 120, 40), 0: (255, 210, 60)}


def main():
    OUT.mkdir(exist_ok=True)
    A = Aerial()
    lot = lot_mga()
    E0, N0 = round(lot.centroid.x), round(lot.centroid.y)
    dem = rasterio.open(DATA / "dem_1m.tif")
    Z = dem.read(1)
    tr = dem.transform
    e_min, n_max, size = tr.c, tr.f, Z.shape[0]
    H0 = math.floor(float(Z.min()))

    step = 4                                                   # terrain grid spacing (m)
    zz = Z[::step, ::step]
    rows, cols = zz.shape
    xs = [round(e_min + (c * step + 0.5) - E0, 2) for c in range(cols)]
    ns = [round(n_max - (r * step + 0.5) - N0, 2) for r in range(rows)]
    heights = [round(float(v) - H0, 3) for v in zz.ravel()]

    # aerial texture over the DEM extent (north up), sampled from the stitched mosaic
    W = 1600
    g = (np.arange(W) + 0.5) / W * size
    EE, NN = np.meshgrid(e_min + g, n_max - g)
    lon, lat = TO_LL.transform(EE.ravel(), NN.ravel())
    Nz = 2 ** A.z
    u = ((np.array(lon) + 180) / 360 * Nz - A.X0) * 256
    v = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * Nz - A.Y0) * 256
    src = np.asarray(A.img).astype(np.float32)
    u0 = np.clip(np.floor(u).astype(int), 0, src.shape[1] - 2)
    v0 = np.clip(np.floor(v).astype(int), 0, src.shape[0] - 2)
    fu, fv = (u - u0)[:, None], (v - v0)[:, None]
    px = (src[v0, u0] * (1 - fu) * (1 - fv) + src[v0, u0 + 1] * fu * (1 - fv)
          + src[v0 + 1, u0] * (1 - fu) * fv + src[v0 + 1, u0 + 1] * fu * fv)
    tex = Image.fromarray(px.reshape(W, W, 3).clip(0, 255).astype(np.uint8))
    tex.save(OUT / "aerial.jpg", quality=82)
    # bushfire tinted copy
    to_tex = lambda e, n: ((e - e_min) / size * W, (n_max - n) / size * W)
    ov = Image.new("RGBA", tex.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for cat in (0, 3):
        for f in json.load(open(DATA / "bushfire.geojson"))["features"]:
            if f["properties"]["Category"] != cat:
                continue
            gm = transform(shape(f["geometry"]), lambda c: np.column_stack(TO_MGA.transform(c[:, 0], c[:, 1])))
            for part in getattr(gm, "geoms", [gm]):
                if part.geom_type == "Polygon":
                    d.polygon([to_tex(*q) for q in part.exterior.coords], fill=BF_COL[cat] + (95,), outline=BF_COL[cat] + (255,))
    Image.alpha_composite(tex.convert("RGBA"), ov).convert("RGB").save(OUT / "aerial_bushfire.jpg", quality=82)

    def zat(e, n):
        c = min(max(e - e_min, 0), size - 1.001); r = min(max(n_max - n, 0), size - 1.001)
        i, j = int(r), int(c); fy, fx = r - i, c - j
        return float(Z[i, j] * (1 - fx) * (1 - fy) + Z[i, j + 1] * fx * (1 - fy) + Z[i + 1, j] * (1 - fx) * fy + Z[i + 1, j + 1] * fx * fy)

    def drape(coords, stepm=3):
        out = []
        for (a, b), (c, d_) in zip(coords[:-1], coords[1:]):
            k = max(1, int(math.hypot(c - a, d_ - b) / stepm))
            for t in range(k):
                e, n = a + (c - a) * t / k, b + (d_ - b) * t / k
                out.append([round(e - E0, 2), round(zat(e, n) - H0, 3), round(n - N0, 2)])
        out.append(out[0])
        return out

    cs = list(lot.exterior.coords)
    edges = []
    for (a, b), (c, d_) in zip(cs[:-1], cs[1:]):
        L = math.hypot(c - a, d_ - b)
        if L > 15:
            e, n = (a + c) / 2, (b + d_) / 2
            edges.append({"label": f"{L:.1f} m", "p": [round(e - E0, 2), round(zat(e, n) - H0, 3), round(n - N0, 2)]})

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rr, cc = np.mgrid[0:size, 0:size]
    lv = np.arange(math.floor(Z.min() * 4) / 4, Z.max() + 0.25, 0.25)
    cset = plt.contour(e_min + cc + 0.5, n_max - rr - 0.5, Z, levels=lv)
    clip = lot.buffer(40)
    contours = []
    for lev, segs in zip(cset.levels, cset.allsegs):
        for seg in segs:
            if len(seg) < 2:
                continue
            ln = LineString(seg).intersection(clip)
            for part in getattr(ln, "geoms", [ln]):
                if part.is_empty or part.geom_type != "LineString":
                    continue
                contours.append({"z": round(float(lev), 2), "major": bool(abs(lev - round(lev)) < 1e-6),
                                 "pts": [[round(e - E0, 2), round(float(lev) - H0, 3), round(n - N0, 2)] for e, n in part.simplify(0.4).coords]})
    plt.close("all")
    addr = transform(shape(json.load(open(DATA / "address.geojson"))["features"][0]["geometry"]),
                     lambda c: np.column_stack(TO_MGA.transform(c[:, 0], c[:, 1])))
    # house model (337_Prior_Rd_Bilbul.STEP, meshed) placed with the fit to the aerial roof (data/model_to_mga.json)
    T = np.load(DATA / "house_tris.npy").astype(float)
    tf = json.load(open(DATA / "model_to_mga.json"))
    th = math.radians(tf["rotation_deg"])
    px_, py_ = T[..., 0] * (-1 if tf.get("mirror_x") else 1), -T[..., 2]
    e = px_ * math.cos(th) - py_ * math.sin(th) + tf["tx"]
    n = px_ * math.sin(th) + py_ * math.cos(th) + tf["ty"]
    from shapely.geometry import Point as _P
    hp = shape(json.load(open(DATA / "model_plan.json"))["house"])
    from shapely import affinity
    hm = affinity.translate(affinity.rotate(hp, tf["rotation_deg"], origin=(0, 0)), tf["tx"], tf["ty"])
    x0, y0, x1, y1 = hm.bounds
    ground = float(np.mean([zat(x, y) for x in np.arange(x0, x1, 1.0) for y in np.arange(y0, y1, 1.0) if hm.contains(_P(x, y))]))
    lay = DATA / "pool_layout.json"
    y_base = json.load(open(lay))["ground"] if lay.exists() else float(T[..., 1].min())   # model ground level (pool dips below)
    z = T[..., 1] - y_base + ground
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    ymax, ymin = T[:, :, 1].max(1), T[:, :, 1].min(1)
    kind = np.where(ymax < y_base + 0.55, 2, np.where((np.abs(nrm[:, 1]) > 0.25) & (ymin > y_base + 1.9), 1, 0))   # 0 wall, 1 roof, 2 slab
    names = np.array(["wall", "roof", "slab"])[kind].astype(object)
    names = np.where((names == "wall") & (np.abs(nrm[:, 1]) >= 0.5), "trim", np.where(names == "wall", "brick", names)).astype(object)   # red brick walls, white eaves
    kp = DATA / "house_tris_kinds.json"                          # edited model: pool, pavers, fence, bifold doors
    if kp.exists():
        lab = np.array(json.load(open(kp)), dtype=object)
        names = np.where(lab == "orig", names, lab)
    model = {}
    for name in sorted(set(names)):
        sel = names == name
        P3 = np.stack([e[sel] - E0, z[sel] - H0, n[sel] - N0], axis=-1).reshape(-1)
        model[name] = [round(float(v), 2) for v in P3]
    # landscape layer: timber deck + pergola with vines and seating, picket pool fence, cottage garden (scripts/landscape.py)
    import landscape
    LK, linfo = landscape.build()
    for name, arr in LK.items():
        Q = arr.reshape(-1, 3)
        qx, qp = Q[:, 0] * (-1 if tf.get("mirror_x") else 1), -Q[:, 2]
        qe = qx * math.cos(th) - qp * math.sin(th) + tf["tx"]
        qn = qx * math.sin(th) + qp * math.cos(th) + tf["ty"]
        qz = Q[:, 1] - y_base + ground
        model[name] = [round(float(v), 2) for v in np.stack([qe - E0, qz - H0, qn - N0], axis=-1).reshape(-1)]
        if name == "awning":                                            # stripes run out from the wall: u along the wall
            model["awning_uv"] = [round(float(v), 3) for v in np.stack([Q[:, 0] / 0.5, Q[:, 2] / 0.5], axis=-1).reshape(-1)]
    house_centre = [round(hm.centroid.x - E0, 2), round(ground - H0 + (y_base * 0) + 6.5, 2), round(hm.centroid.y - N0, 2)]
    site = {"model": model, "house_label": house_centre, "house_ground": round(ground, 2), "origin": {"E": E0, "N": N0, "H": H0, "crs": "GDA2020 / MGA zone 55 (EPSG:7855)"},
            "terrain": {"xs": xs, "ns": ns, "h": heights, "extent": [e_min - E0, e_min + size - E0, n_max - size - N0, n_max - N0]},
            "boundary": drape(cs), "edges": edges, "contours": contours,
            "address": [round(addr.x - E0, 2), round(zat(addr.x, addr.y) - H0, 3), round(addr.y - N0, 2)],
            "facts": json.load(open(DATA / "levels.json")), "area_m2": round(lot.area)}
    (OUT / "site.json").write_text(json.dumps(site, separators=(",", ":")))
    print("site.json", round((OUT / "site.json").stat().st_size / 1e6, 2), "MB;", len(contours), "contours")


if __name__ == "__main__":
    main()
