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

## Pool, pool area and bifold doors (client brief)
`scripts/edit_model.py` edits the STEP in OpenCASCADE (via gmsh) and writes `model/337_Prior_Rd_Bilbul_pool_bifolds.step`:
- the two big windows in the south wall facing the pool (≈2.42 m and ≈2.89 m wide) are cut down to the floor and fitted
  with 3-panel bifold doors (aluminium frames, glass) to the existing head height;
- the placeholder rectangle is replaced by a pool the same size as 10 Mancini Drive (12.0 × 4.4 m plus a 4.4 × 2.4 m
  step-out, 1.6 m deep), centred on the placeholder, house-side edge kept, step-out away from the house;
- pavers 1.6 m wide round the pool (as at Mancini), joined to a terrace from the new doors, all flush with the floor
  (≈0.36 m above ground); ≈138 m² of paving; glass pool fence 1.2 m high, 1.0 m off the water, with a gate on the
  house side (pool barrier required in NSW — check the AS 1926.1 details with the certifier).
The pool area is 38 m from the boundary and 11 m clear of the bushfire buffer.
