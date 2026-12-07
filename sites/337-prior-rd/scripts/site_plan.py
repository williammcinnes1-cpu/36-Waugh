"""Site plan for 337 Prior Road, Bilbul (Lot 6 DP1063416): aerial, cadastral boundary with edge lengths, bushfire prone
land, 0.25 m contours generated from the NSW 5 m DEM and spot heights.

Inputs (data/): tiles/, lot.geojson, address.geojson, bushfire.geojson, dem_1m.tif.  Output: site_plan.png, data/levels.json
"""
import json, math, sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import shape, Point
from shapely import transform, contains_xy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import Aerial, lot_mga, DATA, SITE, TO_MGA

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
F = lambda s, b=False: ImageFont.truetype(BOLD if b else FONT, s)
BF_COL = {3: (255, 120, 40), 0: (255, 210, 60)}       # vegetation category 3, vegetation buffer


def to_mga(g):
    return transform(g, lambda c: np.column_stack(TO_MGA.transform(c[:, 0], c[:, 1])))


def main():
    A = Aerial()
    lot = lot_mga()
    dem = rasterio.open(DATA / "dem_1m.tif")
    Z = dem.read(1)
    tr = dem.transform
    zat = lambda e, n: float(Z[int((tr.f - n) / -tr.e), int((e - tr.c) / tr.a)])
    rows, cols = np.mgrid[0:Z.shape[0], 0:Z.shape[1]]
    E = tr.c + (cols + 0.5) * tr.a
    N = tr.f + (rows + 0.5) * tr.e
    inside = contains_xy(lot, E, N)
    ze, ne, zz = E[inside], N[inside], Z[inside]
    G = np.column_stack([ze - ze.mean(), ne - ne.mean(), np.ones_like(ze)])
    (gx, gy, _), *_ = np.linalg.lstsq(G, zz, rcond=None)
    levels = {"lot_min": round(float(zz.min()), 2), "lot_max": round(float(zz.max()), 2), "lot_mean": round(float(zz.mean()), 2),
              "plane_slope_pct": round(100 * math.hypot(gx, gy), 2),
              "falls_towards_bearing_deg": round((math.degrees(math.atan2(-gx, -gy)) + 360) % 360)}
    json.dump(levels, open(DATA / "levels.json", "w"), indent=1)
    print(levels)
    bf = [(f["properties"]["Category"], to_mga(shape(f["geometry"])).intersection(lot.buffer(60)))
          for f in json.load(open(DATA / "bushfire.geojson"))["features"]]
    bf_on_lot = {c: round(g.intersection(lot).area / lot.area * 100) for c, g in bf}
    addr = to_mga(shape(json.load(open(DATA / "address.geojson"))["features"][0]["geometry"]))

    pts = [A.mga2px(*c) for c in lot.exterior.coords]
    pad = 110
    u0, v0 = min(p[0] for p in pts) - pad, min(p[1] for p in pts) - pad
    u1, v1 = max(p[0] for p in pts) + pad, max(p[1] for p in pts) + pad
    K = 1.6
    img = A.img.crop((int(u0), int(v0), int(u1), int(v1))).resize((int((u1 - u0) * K), int((v1 - v0) * K)), Image.LANCZOS)
    img = Image.blend(img, Image.new("RGB", img.size, (255, 255, 255)), 0.15).convert("RGBA")
    P = lambda e, n: ((A.mga2px(e, n)[0] - int(u0)) * K, (A.mga2px(e, n)[1] - int(v0)) * K)
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    # bushfire prone land (category 3 on top of the buffer)
    for cat in (0, 3):
        for c, g in bf:
            if c != cat:
                continue
            for part in getattr(g, "geoms", [g]):
                if part.geom_type == "Polygon" and not part.is_empty:
                    d.polygon([P(*q) for q in part.exterior.coords], fill=BF_COL[c] + (70,), outline=BF_COL[c] + (230,))
    # contours from the DEM
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lv = np.arange(math.floor(Z.min() * 4) / 4, Z.max() + 0.25, 0.25)
    cs = plt.contour(E, N, Z, levels=lv)
    clip = lot.buffer(40)
    for lev, segs in zip(cs.levels, cs.allsegs):
        major = abs(lev - round(lev)) < 1e-6
        for seg in segs:
            if len(seg) > 1 and any(clip.contains(Point(*q)) for q in seg[:: max(1, len(seg) // 20)]):
                d.line([P(*q) for q in seg], fill=(90, 200, 255, 235) if major else (170, 225, 255, 170), width=3 if major else 1)
                if major and len(seg) > 40:
                    q = seg[len(seg) // 2]
                    if lot.buffer(10).contains(Point(*q)):
                        d.text(P(*q), f"{lev:.0f}", font=F(15, True), fill=(120, 210, 255), anchor="mm", stroke_width=3, stroke_fill=(20, 20, 40))
    plt.close("all")
    # boundary with edge lengths, spot heights at corners, address point
    d.line([P(*c) for c in lot.exterior.coords], fill=(235, 30, 30, 255), width=5)
    cl = list(lot.exterior.coords)
    for (a, b), (c, e_) in zip(cl[:-1], cl[1:]):
        L = math.hypot(c - a, e_ - b)
        if L > 15:
            d.text(P((a + c) / 2, (b + e_) / 2), f"{L:.1f} m", font=F(16, True), fill="white", anchor="mm", stroke_width=3, stroke_fill=(150, 0, 0))
    for e, n in cl[:-1]:
        x, y = P(e, n)
        d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255))
        d.text((x + 8, y - 8), f"{zat(e, n):.2f}", font=F(14, True), fill="white", stroke_width=3, stroke_fill="black")
    # house and slabs from 337_Prior_Rd_Bilbul.STEP, fitted to the roof in the aerial
    from shapely import affinity
    tf = json.load(open(DATA / "model_to_mga.json")); MP = json.load(open(DATA / "model_plan.json"))
    put = lambda g: affinity.translate(affinity.rotate(shape(g), tf["rotation_deg"], origin=(0, 0)), tf["tx"], tf["ty"])
    for sg in MP["slabs"][:1]:                                           # covered slab (the other one was the pool placeholder)
        g = put(sg)
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "Polygon" and part.area > 1:
                d.polygon([P(*q) for q in part.exterior.coords], fill=(225, 222, 214, 220), outline=(90, 90, 90, 255))
    # pool (same size as 10 Mancini Drive), paved terrace and glass pool fence from the edited model
    from shapely.geometry import box as _box
    from shapely.ops import unary_union
    PL = json.load(open(DATA / "pool_layout.json"))
    Pb = lambda x0, x1, z0, z1: _box(x0, -z1, x1, -z0)                   # model (x, z) rectangle -> plan frame (x, -z)
    pav = put(Pb(*PL["pavers_outer"]).__geo_interface__)
    pool = put(unary_union([Pb(*PL["main"]), Pb(*PL["step"])]).__geo_interface__)
    fence = put(Pb(*PL["fence"]).__geo_interface__)
    d.polygon([P(*q) for q in pav.exterior.coords], fill=(232, 228, 218, 235), outline=(100, 100, 100, 255))
    import landscape
    _, LI = landscape.build()
    for b in LI["beds"]:
        g = put(Pb(*b).__geo_interface__)
        d.polygon([P(*q) for q in g.exterior.coords], fill=(110, 150, 80, 220), outline=(60, 90, 40, 255))
    land = put(Pb(*LI["landing"]).__geo_interface__)
    d.polygon([P(*q) for q in land.exterior.coords], fill=(232, 228, 218, 235), outline=(100, 100, 100, 255))
    for arm in ("armA", "armB"):
        deck = put(Pb(*LI[arm]).__geo_interface__)
        d.polygon([P(*q) for q in deck.exterior.coords], fill=(168, 122, 82, 235), outline=(90, 60, 30, 255))
    fr = put(Pb(*LI["fixed_roof"]).__geo_interface__)
    d.polygon([P(*q) for q in fr.exterior.coords], fill=(110, 113, 109, 235), outline=(50, 50, 50, 255))
    d.line([P(*q) for q in fence.exterior.coords], fill=(255, 255, 255, 255), width=3)
    d.polygon([P(*q) for q in pool.exterior.coords], fill=(40, 170, 230, 240), outline=(0, 90, 160, 255))
    qx, qy = P(pool.centroid.x, pool.centroid.y)
    d.text((qx - 120, qy + 10), "POOL 12.0 × 4.4 m\n+ 4.4 × 2.4 m step-out", font=F(12, True), fill="white", anchor="mm", align="center",
           stroke_width=3, stroke_fill=(0, 60, 110))
    hm = put(MP["house"])
    d.polygon([P(*q) for q in hm.exterior.coords], fill=(255, 255, 255, 60), outline=(255, 255, 255, 255))
    d.line([P(*q) for q in hm.exterior.coords], fill=(255, 255, 255, 255), width=3)
    hx, hy = P(hm.centroid.x, hm.centroid.y)
    d.text((hx, hy), f"HOUSE\n(STEP model, {hm.area:.0f} m² roof)", font=F(14, True), fill="white", anchor="mm", align="center",
           stroke_width=3, stroke_fill=(20, 20, 20))
    img = Image.alpha_composite(img, ov).convert("RGB")

    W = img.width + 470
    sheet = Image.new("RGB", (W, img.height + 70), (250, 250, 248))
    sheet.paste(img, (0, 0))
    s = ImageDraw.Draw(sheet)
    x0, y = img.width + 24, 24
    s.text((x0, y), "337 Prior Road", font=F(28, True), fill=(20, 20, 20)); y += 36
    s.text((x0, y), "Bilbul NSW 2680", font=F(18), fill=(60, 60, 60)); y += 40
    rows_ = [("Lot / plan", "Lot 6 DP1063416"), ("Lot area", f"≈{lot.area:,.0f} m² ({lot.area / 1e4:.2f} ha)"),
             ("Zoning", "RU1 Primary Production"), ("", "(Griffith LEP 2014)"), ("Min. lot size", "20 ha (LEP map)"),
             ("Bushfire prone", f"yes: Category 3 ≈{bf_on_lot.get(3, 0)}% of lot,"), ("", f"buffer ≈{bf_on_lot.get(0, 0)}% of lot"),
             ("Flood / landslide", "not mapped on the lot"), ("Heritage", "none mapped"),
             ("Ground levels", f"{levels['lot_min']:.1f}–{levels['lot_max']:.1f} m AHD"),
             ("Fall", f"≈{levels['plane_slope_pct']:.2f}% towards {levels['falls_towards_bearing_deg']}°"),
             ("Aerial", "NSW Imagery, Feb 2014, 10 cm")]
    for k, v in rows_:
        s.text((x0, y), k, font=F(15, True), fill=(40, 40, 40))
        s.text((x0 + 150, y), v, font=F(15), fill=(40, 40, 40)); y += 26
    y += 16
    for col, txt, w in (((235, 30, 30), "Lot boundary (cadastre)", 5), ((90, 200, 255), "1 m contour (m AHD)", 3),
                        ((170, 225, 255), "0.25 m contour", 1)):
        s.rectangle([x0, y + 6, x0 + 40, y + 14], fill=(110, 120, 100))
        s.line([(x0, y + 10), (x0 + 40, y + 10)], fill=col, width=w)
        s.text((x0 + 52, y), txt, font=F(15), fill=(40, 40, 40)); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(150, 150, 150), outline=(255, 255, 255), width=3); s.text((x0 + 52, y), "House (STEP model, fitted to aerial)", font=F(15), fill=(40, 40, 40)); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(225, 222, 214), outline=(90, 90, 90)); s.text((x0 + 52, y), "Slabs / covered areas (STEP)", font=F(15), fill=(40, 40, 40)); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(168, 122, 82), outline=(90, 60, 30)); s.text((x0 + 52, y), "L-shaped timber deck + pergola (vines, seating)"); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(110, 113, 109), outline=(50, 50, 50)); s.text((x0 + 52, y), "Fixed roof over the corner seating", font=F(15), fill=(40, 40, 40)); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(110, 150, 80), outline=(60, 90, 40)); s.text((x0 + 52, y), "Cottage garden beds", font=F(15), fill=(40, 40, 40)); y += 26
    s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=(40, 170, 230), outline=(232, 228, 218), width=4); s.text((x0 + 52, y), "Pool (as 10 Mancini Dr), pavers, picket fence", font=F(15), fill=(40, 40, 40)); y += 26
    for c, txt in ((3, "Bushfire prone: vegetation category 3"), (0, "Bushfire prone: vegetation buffer")):
        s.rectangle([x0, y + 2, x0 + 40, y + 18], fill=BF_COL[c], outline=(120, 80, 0)); s.text((x0 + 52, y), txt, font=F(15), fill=(40, 40, 40)); y += 26
    y += 12
    for n_ in ["Levels: NSW 5 m DEM (from stereo imagery),", "indicative only (±~1 m). Contours are",
               "generated from it; no official contours", "exist for this lot. Get a detail and level", "survey before design."]:
        s.text((x0, y), n_, font=F(13), fill=(80, 80, 80)); y += 19
    ax, ay = img.width - 60, 70
    s.polygon([(ax, ay - 40), (ax - 14, ay + 8), (ax, ay), (ax + 14, ay + 8)], fill="white", outline="black")
    s.text((ax, ay + 24), "N", font=F(20, True), fill="white", anchor="mm", stroke_width=3, stroke_fill="black")
    m_per_px = math.dist(A.px2mga(1000, 1000), A.px2mga(1100, 1000)) / 100 / K
    bar = 50 / m_per_px
    s.rectangle([30, img.height - 46, 30 + bar, img.height - 36], fill="white", outline="black")
    s.text((40 + bar, img.height - 52), "50 m", font=F(16, True), fill="white", stroke_width=3, stroke_fill="black")
    s.text((20, img.height + 14), "Aerial imagery, cadastre and elevation © State of New South Wales (Spatial Services), CC BY 4.0. "
                                  "GDA2020 / MGA zone 55. Indicative only — not a survey.", font=F(15), fill=(90, 90, 90))
    s.text((20, img.height + 38), "Zoning, lot size and bushfire prone land: NSW Planning Portal spatial layers (mapprod3.environment.nsw.gov.au).",
           font=F(15), fill=(90, 90, 90))
    out = SITE / "site_plan.png"
    sheet.save(out)
    print("wrote", out, sheet.size, bf_on_lot)


if __name__ == "__main__":
    main()
