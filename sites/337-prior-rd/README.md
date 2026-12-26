# 337 Prior Road, Bilbul NSW 2680

Site lookup from NSW public spatial services (curl/Python). Data © State of New South Wales (Spatial Services), CC BY 4.0.
GDA2020 / MGA zone 55, metres, m AHD.

| Item | Value | Source |
|---|---|---|
| Address point | 146.1489124, −34.3036783 (GURAS "337 PRIOR ROAD BILBUL", single match) | NSW_Geocoded_Addressing_Theme/MapServer/1 |
| Lot / plan | **Lot 6 DP1063416** | SIX Maps NSW_Cadastre/MapServer/9 |
| Lot area | ≈32,431 m² (3.24 ha), computed in MGA55 | derived |
| Boundary | 170.4 m, 164.6 m, 195.3 m, and 32.2 + 22.1 + 39.9 + 103.7 m (stepped east side) | derived |
| Zoning | RU1 Primary Production, Griffith LEP 2014 | mapprod3 EPI_Primary_Planning_Layers/2 |
| Minimum lot size | 20 ha (lot is below it) | EPI_Primary_Planning_Layers/4 |
| Heritage, height of building | none mapped | EPI_Primary_Planning_Layers/0, 5 |
| Bushfire prone | yes: vegetation buffer ≈28 % of the lot (north-west and south-west sides), vegetation category 3 ≈1 % | ePlanning/Planning_Portal_Hazard/229 |
| Flood, landslide | none mapped | Planning_Portal_Hazard/230, 232 |
| Ground levels | 128.7–129.4 m AHD; essentially level (≈0.17 % fall) | NSW 5 m DEM |
| Aerial | NSW Imagery, Griffith ADS40, Feb 2014, 10 cm | NSW_Imagery, NSW_Imagery_Dates |

No official contours exist for the lot (empty result from NSW_Elevation_and_Depth_Theme/MapServer/2); the 0.25 m
contours are generated from the 5 m DEM, which comes from stereo imagery and is indicative only. Get a detail and
level survey before design. Some mapprod3 queries returned 502 errors and were retried.

## Files
- `site_plan.png`; `viewer/` (3D viewer, published privately at https://claude.ai/artifact/GC1C1uaWX3ujaL6z9kXdCS).
- `scripts/fetch.py`, `scripts/site_plan.py`, `scripts/build_viewer.py`, `scripts/common.py`.

## House from 337_Prior_Rd_Bilbul.STEP
SolidWorks STEP (AP214, mm, Y up, 138 solids) meshed with gmsh (`data/house_tris.npy`, metres, model frame). The model's
roof footprint (≈450 m²) was fitted to the roof in the 2014 aerial (≈455 m² traced): rotation 301.75°, no mirroring,
overlap (IoU) 0.88 (`data/model_to_mga.json`). The model sits on the mean DEM level under the house. Two slabs outside
the roofline come from the model: a ≈49 m² covered area in the north-east corner between the wings and a 7.5 × 4.2 m
slab on the west side by the driveway (`data/model_plan.json`).

## Pool and pool area (client brief; house unchanged)
`scripts/edit_model.py` adds the pool to the STEP in OpenCASCADE (via gmsh) and writes `model/337_Prior_Rd_Bilbul_pool.step`.
The house is left as modelled except the second big window in the south wall facing the pool (≈2.89 m), which the
client asked to become 3-panel bifold doors; the placeholder rectangle is removed. Pool the same size as 10 Mancini Drive (12.0 × 4.4 m plus a 4.4 × 2.4 m step-out,
1.6 m deep), placed 4 m further from the house than the placeholder, step-out on the house side; pavers 1.6 m wide
round it (≈152 m² including the pool), 0.15 m above ground. Pavers are 5.5 m from the house,
34 m from the nearest boundary and 7 m clear of the bushfire buffer.

## Landscape (client brief) — `scripts/landscape.py`, viewer and plan only (not in the STEP)
- House shown in red brick (walls) with white eaves; its shape is unchanged.
- L-shaped timber deck and pergola at the southern end (≈71 m²): one arm along the house (≈9 × 4.3 m), one down the
  pool's south-east end (4 × 8 m); 150 mm posts, beams and rafters at 2.7 m, vines on every post and over the rafters,
  an outdoor lounge with a return, coffee table and two armchairs in the corner. The corner (≈4.6 × 4.9 m incl.
  overhang) has a fixed low-slope sheet-metal skillion roof on purlins, falling away from the house to a gutter;
  vines stay on the posts there. 2.2 m clear of the house eaves.
- Paved landing from the new bifold doors to the pool area.
- Country-style white timber picket pool fence, 1.2 m: 70 mm pickets with 90 mm gaps, rails on the pool side, posts
  every 2.4 m, gate onto the pergola's house-side arm (intent of AS 1926.1; the certifier confirms gaps, gate latch and non-climbable zones).
- Cottage garden beds 1.5 m wide outside the pavers (north-west end, far side, end of the pergola arm) (low hedging, lavender, roses, salvia) and
  four small ornamental trees at the corners; climbing roses on the deck-side fence.

## Retractable awnings (client brief) — `scripts/landscape.py`
Folding-arm awnings on the pool-facing (west-south-west) wall, which takes the afternoon sun: over the 2.4 m window
and the new bifold doors (2.4 m projection) and over the two east-wing windows (2.2 m, clear of the pergola).
Cassette under the eaves, striped cream/green fabric pitched down 10°, front bar and valance about 2.1 m above the
landing, two folding arms each. The viewer has a switch to show them retracted (fabric and arms hidden).
