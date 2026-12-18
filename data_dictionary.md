# Data Dictionary — Döşemealtı Land Valuation (`regression_dataset.csv`)

- **Study Area:** Döşemealtı, Antalya, Türkiye
- **Projected CRS:** WGS 84 / UTM Zone 36N (`EPSG:32636`)
- **Sentinel-2 RGB Reference Image Date:** `2026-11-26`
- **Total Parcels:** `300`

| Column | Unit / Type | Source & Method | Date | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| `ilan_no` | ID (string) | Sahibinden.com (manual collection; excluded from public repo) | 2026-10 to 2026-12 | Parcel |
| `ilan_tarihi` | Date (YYYY-MM-DD) | Sahibinden.com (manual collection) | 2026-10 to 2026-12 | Parcel |
| `url` | URL (string) | Sahibinden.com (kept in private report appendix only) | 2026-10 to 2026-12 | Parcel |
| `mahalle` | Category (string) | Sahibinden.com / TKGM | 2026-10 to 2026-12 | Neighborhood |
| `imar_durumu` | Category (string) | Sahibinden.com / Municipality zoning | 2026-10 to 2026-12 | Parcel |
| `alan_m2` | m² (float) | Sahibinden.com / TKGM | 2026-10 to 2026-12 | Parcel |
| `fiyat_tl` | TRY / TL (float) | Sahibinden.com asking price | 2026-10 to 2026-12 | Parcel |
| `unit_tl_m2` | TL/m² (float, Target) | Derived: fiyat_tl / alan_m2 | 2026-10 to 2026-12 | Parcel |
| `kaks_emsal` | Ratio (float) | Sahibinden.com (floor area ratio / Emsal) | 2026-10 to 2026-12 | Parcel |
| `gabari_m` | Meters (float) | Sahibinden.com (max building height) | 2026-10 to 2026-12 | Parcel |
| `tapu_durumu` | Category (string) | Sahibinden.com (title deed type) | 2026-10 to 2026-12 | Parcel |
| `kimden` | Category (string) | Sahibinden.com (owner vs agency; no personal info) | 2026-10 to 2026-12 | Parcel |
| `latitude` | Degrees WGS84 (EPSG:4326) | TKGM Parsel Sorgu / Map digitization | 2026-12 | Point |
| `longitude` | Degrees WGS84 (EPSG:4326) | TKGM Parsel Sorgu / Map digitization | 2026-12 | Point |
| `toplayan` | See dataset | Project pipeline | 2026-12 | Parcel |
| `veri_kontrol` | See dataset | Project pipeline | 2026-12 | Parcel |
| `x` | Meters UTM 36N (EPSG:32636) | Projected Easting from WGS84 | 2026-12 | Point |
| `y` | Meters UTM 36N (EPSG:32636) | Projected Northing from WGS84 | 2026-12 | Point |
| `ndvi` | Index [-1, 1] | GEE Sentinel-2 SR Harmonized (250 m focal mean) | 2026-09-01 to 2026-12-13 | 10 m -> 30 m |
| `ndbi` | Index [-1, 1] | GEE Sentinel-2 SR Harmonized (250 m focal mean) | 2026-09-01 to 2026-12-13 | 20 m -> 30 m |
| `mndwi` | Index [-1, 1] | GEE Sentinel-2 SR Harmonized (250 m focal mean) | 2026-09-01 to 2026-12-13 | 20 m -> 30 m |
| `night_light` | nW/cm²/sr | GEE NOAA VIIRS DNB Monthly V1 (12-mo median, 250 m focal mean) | 2025-10-01 to 2026-10-01 | ~463 m -> 30 m |
| `elevation` | Meters ASL | GEE USGS SRTMGL1_003 | 2000 (static DEM) | 30 m |
| `slope` | Degrees | Derived from USGS SRTMGL1_003 via ee.Terrain.slope | 2000 (static DEM) | 30 m |
| `built_share` | Proportion [0, 1] | GEE ESA WorldCover v200 class 50 (250 m focal mean) | 2021 | 10 m -> 30 m |
| `tree_share` | Proportion [0, 1] | GEE ESA WorldCover v200 class 10 (250 m focal mean) | 2021 | 10 m -> 30 m |
| `crop_share` | Proportion [0, 1] | GEE ESA WorldCover v200 class 40 (250 m focal mean) | 2021 | 10 m -> 30 m |
| `built_change` | Delta prob [-1, 1] | GEE Google Dynamic World V1 built-up change (2026 - 2020, 250 m focal mean) | 2020-05..10 vs 2026-05..10 | 10 m -> 30 m |
| `dist_road_m` | Meters | OpenStreetMap (motorway/trunk/primary/secondary) | 2026-12-16 | Vector -> 30 m |
| `dist_bus_stop_m` | Meters | OpenStreetMap (highway=bus_stop) | 2026-12-16 | Vector -> 30 m |
| `dist_school_m` | Meters | OpenStreetMap (amenity=school) | 2026-12-16 | Vector -> 30 m |
| `dist_hospital_m` | Meters | OpenStreetMap (amenity=hospital|clinic) | 2026-12-16 | Vector -> 30 m |
| `dist_park_m` | Meters | OpenStreetMap (leisure=park) | 2026-12-16 | Vector -> 30 m |
| `dist_water_m` | Meters | OpenStreetMap (river/stream/canal/water) | 2026-12-16 | Vector -> 30 m |
| `dist_d650_m` | Meters | OpenStreetMap (D650 Highway corridor) | 2026-12-16 | Vector -> 30 m |
| `dist_centre_m` | Meters | Euclidean distance to Antalya City Centre (36.8875, 30.7056) | 2026-12-16 | Exact UTM |
