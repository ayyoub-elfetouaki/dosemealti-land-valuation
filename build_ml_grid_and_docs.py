"""
Phase 1 Completion Script — BSM419 Döşemealtı Land Valuation
Generates:
  1. osm_distances_30m.tif      (8-band local OSM distance stack for offline Web GIS)
  2. ml_land_value_30m.tif      (30 m ML predicted TL/m² raster)
  3. ml_price_index_30m.tif     (30 m Land Price Index, study area median = 100)
  4. grid_metadata.json         (reference parcel settings & grid statistics)
  5. Map5_ML_Grid_and_Index.png (300 DPI report figure)
  6. value_points.shp           (rubric-required Shapefile copy of value_points)
  7. data_dictionary.md         (rubric-required feature/column documentation)
"""

import json
import os
import re
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import joblib
import rasterio
from rasterio.features import rasterize
from rasterio.transform import Affine
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Point
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_DIR = r"C:\Users\legion\OneDrive\Desktop\GISproject"
SUB_DIR = os.path.join(PROJECT_DIR, "Dosemealti_GIS")

GEE_BANDS = [
    "ndvi", "ndbi", "mndwi", "night_light", "elevation", "slope",
    "built_share", "tree_share", "crop_share", "built_change",
]
OSM_LAYERS = ["road", "bus_stop", "school", "hospital", "park", "water", "d650"]
TR_MAP = str.maketrans("ğĞüÜşŞıİöÖçÇ", "gGuUsSiIoOcC")


def sanitize_col(name: str) -> str:
    cleaned = name.translate(TR_MAP)
    return re.sub(r"[^A-Za-z0-9_]+", "_", cleaned).strip("_")


def find_file(filename: str, required: bool = True):
    for folder in (PROJECT_DIR, SUB_DIR):
        candidate = os.path.join(folder, filename)
        if os.path.exists(candidate):
            return candidate
    if required:
        raise FileNotFoundError(
            f"Could not find '{filename}' in {PROJECT_DIR} or {SUB_DIR}."
        )
    return None


def compute_osm_distance_stack(height, width, transform, crs):
    """Rasterize local OSM GeoJSONs on a 5 km padded 30 m grid and compute exact Euclidean distances."""
    px_x = abs(transform.a)
    px_y = abs(transform.e)
    pad_px = int(np.ceil(5000.0 / min(px_x, px_y)))
    pad_transform = transform * Affine.translation(-pad_px, -pad_px)
    pad_shape = (height + 2 * pad_px, width + 2 * pad_px)

    dist_arrays = {}
    for name in OSM_LAYERS:
        path = find_file(f"osm_{name}.geojson", required=True)
        gdf = gpd.read_file(path)
        if gdf.crs is None:
            gdf = gdf.set_crs(4326)
        gdf_utm = gdf.to_crs(crs)
        geoms = [(geom, 1) for geom in gdf_utm.geometry if geom is not None and not geom.is_empty]

        mask = rasterize(
            geoms,
            out_shape=pad_shape,
            transform=pad_transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        if mask.any():
            d_pad = distance_transform_edt(mask == 0, sampling=(px_y, px_x))
            dist = d_pad[pad_px : pad_px + height, pad_px : pad_px + width].astype(np.float32)
        else:
            # Fallback if all features lie outside the 5 km padded window
            rows, cols = np.indices((height, width))
            xs, ys = rasterio.transform.xy(transform, rows, cols, offset="center")
            union_geom = gdf_utm.geometry.unary_union
            dist = np.array(
                [Point(x, y).distance(union_geom) for x, y in zip(np.ravel(xs), np.ravel(ys))],
                dtype=np.float32,
            ).reshape(height, width)

        dist_arrays[f"dist_{name}_m"] = np.round(dist, 1)
        print(f"  [OSM] dist_{name}_m: median={np.median(dist):,.0f} m | max={np.max(dist):,.0f} m")

    # Distance to Antalya city centre (Kaleici / Saat Kulesi, matching osm_features.py)
    centre_pt = gpd.GeoSeries([Point(30.7056, 36.8875)], crs=4326).to_crs(crs).iloc[0]
    cols_1d = np.arange(width) + 0.5
    rows_1d = np.arange(height) + 0.5
    xs_1d = transform.c + cols_1d * transform.a
    ys_1d = transform.f + rows_1d * transform.e
    xx, yy = np.meshgrid(xs_1d, ys_1d)
    dist_centre = np.hypot(xx - centre_pt.x, yy - centre_pt.y).astype(np.float32)
    dist_arrays["dist_centre_m"] = np.round(dist_centre, 1)
    print(f"  [OSM] dist_centre_m: median={np.median(dist_centre):,.0f} m")

    return dist_arrays


def build_reference_parcel(df: pd.DataFrame, model_features: list, zoned_zero_as_minus1: bool):
    """Build a standard reference residential parcel profile from regression_dataset.csv."""
    ref_imar = "Konut" if "Konut" in df["imar_durumu"].values else df["imar_durumu"].mode().iloc[0]
    sub = df[df["imar_durumu"] == ref_imar].copy()
    ref_tapu = sub["tapu_durumu"].mode().iloc[0] if not sub["tapu_durumu"].dropna().empty else df["tapu_durumu"].mode().iloc[0]

    ref_alan = float(sub["alan_m2"].median())
    kaks_vals = pd.to_numeric(sub["kaks_emsal"], errors="coerce")
    gabari_vals = pd.to_numeric(sub["gabari_m"], errors="coerce")
    if ref_imar not in ("Tarla", "Bağ-Bahçe"):
        kaks_vals = kaks_vals.replace(0, np.nan)
        gabari_vals = gabari_vals.replace(0, np.nan)

    fallback = -1.0 if zoned_zero_as_minus1 else float(df["kaks_emsal"].median())
    ref_kaks = float(kaks_vals.median()) if kaks_vals.notna().any() else fallback
    ref_gabari = float(gabari_vals.median()) if gabari_vals.notna().any() else fallback

    static_vals = {
        "alan_m2": ref_alan,
        "kaks_emsal": ref_kaks,
        "gabari_m": ref_gabari,
    }
    imar_col = sanitize_col(f"imar_durumu_{ref_imar}")
    tapu_col = sanitize_col(f"tapu_durumu_{ref_tapu}")

    for feat in model_features:
        if feat.startswith("imar_durumu_"):
            static_vals[feat] = 1.0 if feat == imar_col else 0.0
        elif feat.startswith("tapu_durumu_"):
            static_vals[feat] = 1.0 if feat == tapu_col else 0.0

    meta = {
        "imar_durumu": ref_imar,
        "tapu_durumu": ref_tapu,
        "alan_m2": round(ref_alan, 1),
        "kaks_emsal": round(ref_kaks, 2),
        "gabari_m": round(ref_gabari, 2),
    }
    return static_vals, meta


def write_data_dictionary(df: pd.DataFrame, out_path: str):
    """Generate rubric-compliant data_dictionary.md documenting every column."""
    specs = {
        "ilan_no": ("ID (string)", "Sahibinden.com (manual collection; excluded from public repo)", "2026-10 to 2026-12", "Parcel"),
        "ilan_tarihi": ("Date (YYYY-MM-DD)", "Sahibinden.com (manual collection)", "2026-10 to 2026-12", "Parcel"),
        "url": ("URL (string)", "Sahibinden.com (kept in private report appendix only)", "2026-10 to 2026-12", "Parcel"),
        "mahalle": ("Category (string)", "Sahibinden.com / TKGM", "2026-10 to 2026-12", "Neighborhood"),
        "imar_durumu": ("Category (string)", "Sahibinden.com / Municipality zoning", "2026-10 to 2026-12", "Parcel"),
        "alan_m2": ("m² (float)", "Sahibinden.com / TKGM", "2026-10 to 2026-12", "Parcel"),
        "fiyat_tl": ("TRY / TL (float)", "Sahibinden.com asking price", "2026-10 to 2026-12", "Parcel"),
        "unit_tl_m2": ("TL/m² (float, Target)", "Derived: fiyat_tl / alan_m2", "2026-10 to 2026-12", "Parcel"),
        "kaks_emsal": ("Ratio (float)", "Sahibinden.com (floor area ratio / Emsal)", "2026-10 to 2026-12", "Parcel"),
        "gabari_m": ("Meters (float)", "Sahibinden.com (max building height)", "2026-10 to 2026-12", "Parcel"),
        "tapu_durumu": ("Category (string)", "Sahibinden.com (title deed type)", "2026-10 to 2026-12", "Parcel"),
        "kimden": ("Category (string)", "Sahibinden.com (owner vs agency; no personal info)", "2026-10 to 2026-12", "Parcel"),
        "latitude": ("Degrees WGS84 (EPSG:4326)", "TKGM Parsel Sorgu / Map digitization", "2026-12", "Point"),
        "longitude": ("Degrees WGS84 (EPSG:4326)", "TKGM Parsel Sorgu / Map digitization", "2026-12", "Point"),
        "x": ("Meters UTM 36N (EPSG:32636)", "Projected Easting from WGS84", "2026-12", "Point"),
        "y": ("Meters UTM 36N (EPSG:32636)", "Projected Northing from WGS84", "2026-12", "Point"),
        "ndvi": ("Index [-1, 1]", "GEE Sentinel-2 SR Harmonized (250 m focal mean)", "2026-09-01 to 2026-12-13", "10 m -> 30 m"),
        "ndbi": ("Index [-1, 1]", "GEE Sentinel-2 SR Harmonized (250 m focal mean)", "2026-09-01 to 2026-12-13", "20 m -> 30 m"),
        "mndwi": ("Index [-1, 1]", "GEE Sentinel-2 SR Harmonized (250 m focal mean)", "2026-09-01 to 2026-12-13", "20 m -> 30 m"),
        "night_light": ("nW/cm²/sr", "GEE NOAA VIIRS DNB Monthly V1 (12-mo median, 250 m focal mean)", "2025-10-01 to 2026-10-01", "~463 m -> 30 m"),
        "elevation": ("Meters ASL", "GEE USGS SRTMGL1_003", "2000 (static DEM)", "30 m"),
        "slope": ("Degrees", "Derived from USGS SRTMGL1_003 via ee.Terrain.slope", "2000 (static DEM)", "30 m"),
        "built_share": ("Proportion [0, 1]", "GEE ESA WorldCover v200 class 50 (250 m focal mean)", "2021", "10 m -> 30 m"),
        "tree_share": ("Proportion [0, 1]", "GEE ESA WorldCover v200 class 10 (250 m focal mean)", "2021", "10 m -> 30 m"),
        "crop_share": ("Proportion [0, 1]", "GEE ESA WorldCover v200 class 40 (250 m focal mean)", "2021", "10 m -> 30 m"),
        "built_change": ("Delta prob [-1, 1]", "GEE Google Dynamic World V1 built-up change (2026 - 2020, 250 m focal mean)", "2020-05..10 vs 2026-05..10", "10 m -> 30 m"),
        "dist_road_m": ("Meters", "OpenStreetMap (motorway/trunk/primary/secondary)", "2026-12-16", "Vector -> 30 m"),
        "dist_bus_stop_m": ("Meters", "OpenStreetMap (highway=bus_stop)", "2026-12-16", "Vector -> 30 m"),
        "dist_school_m": ("Meters", "OpenStreetMap (amenity=school)", "2026-12-16", "Vector -> 30 m"),
        "dist_hospital_m": ("Meters", "OpenStreetMap (amenity=hospital|clinic)", "2026-12-16", "Vector -> 30 m"),
        "dist_park_m": ("Meters", "OpenStreetMap (leisure=park)", "2026-12-16", "Vector -> 30 m"),
        "dist_water_m": ("Meters", "OpenStreetMap (river/stream/canal/water)", "2026-12-16", "Vector -> 30 m"),
        "dist_d650_m": ("Meters", "OpenStreetMap (D650 Highway corridor)", "2026-12-16", "Vector -> 30 m"),
        "dist_centre_m": ("Meters", "Euclidean distance to Antalya City Centre (36.8875, 30.7056)", "2026-12-16", "Exact UTM"),
    }

    lines = [
        "# Data Dictionary — Döşemealtı Land Valuation (`regression_dataset.csv`)",
        "",
        "- **Study Area:** Döşemealtı, Antalya, Türkiye",
        "- **Projected CRS:** WGS 84 / UTM Zone 36N (`EPSG:32636`)",
        "- **Sentinel-2 RGB Reference Image Date:** `2026-11-26`",
        f"- **Total Parcels:** `{len(df)}`",
        "",
        "| Column | Unit / Type | Source & Method | Date | Resolution |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for col in df.columns:
        unit, src, dt, res = specs.get(col, ("See dataset", "Project pipeline", "2026-12", "Parcel"))
        lines.append(f"| `{col}` | {unit} | {src} | {dt} | {res} |")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved {out_path}")


def main():
    print("=" * 60)
    print("PHASE 1 COMPLETION: 30 m ML GRID, PRICE INDEX & DOCS")
    print("=" * 60)

    # 1. Load model & regression dataset
    bundle = joblib.load(find_file("best_model.joblib"))
    model = bundle["model"]
    if hasattr(model, "n_jobs"):
        model.n_jobs = -1
    model_features = bundle["features"]
    log_target = bundle.get("log_target", True)
    zoned_zero_as_minus1 = bundle.get("zoned_zero_as_minus1", True)
    print(f"Loaded model: {bundle['name']} | {len(model_features)} features")

    reg_path = find_file("regression_dataset.csv")
    df = pd.read_csv(reg_path, dtype={"ilan_no": str})

    # 2. Export value_points.shp (rubric requires both .gpkg and .shp)
    vp_gpkg = find_file("value_points.gpkg", required=False)
    if vp_gpkg:
        vp_gdf = gpd.read_file(vp_gpkg)
    else:
        vp_gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["x"], df["y"]), crs=32636)
    shp_out = os.path.join(PROJECT_DIR, "value_points.shp")
    vp_gdf.to_file(shp_out, encoding="utf-8")
    print(f"Saved {shp_out} ({len(vp_gdf)} features)")

    # 3. Generate data_dictionary.md
    write_data_dictionary(df, os.path.join(PROJECT_DIR, "data_dictionary.md"))

    # 4. Load 30 m GEE feature stack
    stack_path = find_file("feature_stack.tif")
    with rasterio.open(stack_path) as src:
        gee_data = src.read().astype(np.float32)  # (10, H, W)
        profile = src.profile.copy()
        height, width = src.height, src.width
        transform = src.transform
        crs = src.crs
        bounds = src.bounds
    assert gee_data.shape[0] == len(GEE_BANDS), (
        f"Expected {len(GEE_BANDS)} bands in feature_stack.tif, found {gee_data.shape[0]}"
    )
    print(f"Loaded feature_stack.tif: shape=({height}, {width}) | CRS={crs} | res={abs(transform.a):.1f} m")

    # 5. Build study area polygon mask (falls back to valid raster pixels if polygon missing)
    boundary_path = find_file("study_boundary_poly.gpkg", required=False)
    if boundary_path:
        b_gdf = gpd.read_file(boundary_path).to_crs(crs)
        poly_mask = rasterize(
            [(g, 1) for g in b_gdf.geometry if g is not None and not g.is_empty],
            out_shape=(height, width),
            transform=transform,
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        ).astype(bool)
    else:
        poly_mask = np.ones((height, width), dtype=bool)

    valid_gee = np.all(np.isfinite(gee_data), axis=0)
    valid_mask = poly_mask & valid_gee
    n_valid = int(valid_mask.sum())
    print(f"Valid 30 m cells inside study area: {n_valid:,} / {height * width:,}")

    # 6. Precompute 8-band 30 m OSM distance raster stack
    print("\nComputing 30 m OSM distance layers...")
    osm_dict = compute_osm_distance_stack(height, width, transform, crs)
    osm_band_names = list(osm_dict.keys())
    osm_stack = np.stack([osm_dict[k] for k in osm_band_names], axis=0).astype(np.float32)

    osm_out = os.path.join(PROJECT_DIR, "osm_distances_30m.tif")
    osm_prof = profile.copy()
    osm_prof.update(count=len(osm_band_names), dtype="float32", nodata=-9999.0, compress="lzw")
    with rasterio.open(osm_out, "w", **osm_prof) as dst:
        dst.write(osm_stack)
        dst.descriptions = tuple(osm_band_names)
    print(f"Saved {osm_out}")

    # 7. Assemble spatial feature matrix for valid pixels & predict in chunks
    static_vals, ref_meta = build_reference_parcel(df, model_features, zoned_zero_as_minus1)
    print(f"\nReference parcel for wall-to-wall map: {ref_meta}")

    spatial_lookup = {name: gee_data[i][valid_mask] for i, name in enumerate(GEE_BANDS)}
    for k, arr in osm_dict.items():
        spatial_lookup[k] = arr[valid_mask]

    X_grid = np.empty((n_valid, len(model_features)), dtype=np.float32)
    for col_idx, feat in enumerate(model_features):
        if feat in spatial_lookup:
            X_grid[:, col_idx] = spatial_lookup[feat]
        elif feat in static_vals:
            X_grid[:, col_idx] = static_vals[feat]
        else:
            X_grid[:, col_idx] = 0.0
            print(f"  [WARN] Feature '{feat}' not in spatial/static maps; defaulted to 0.0")

    print(f"Predicting {n_valid:,} cells with {bundle['name']}...")
    chunk_size = 50_000
    preds_valid = np.empty(n_valid, dtype=np.float32)
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        p = model.predict(pd.DataFrame(X_grid[start:end], columns=model_features))
        preds_valid[start:end] = np.exp(p) if log_target else p

    pred_grid = np.full((height, width), -9999.0, dtype=np.float32)
    pred_grid[valid_mask] = np.round(preds_valid, 2)

    median_tl = float(np.median(preds_valid))
    index_valid = (preds_valid / median_tl) * 100.0
    index_grid = np.full((height, width), -9999.0, dtype=np.float32)
    index_grid[valid_mask] = np.round(index_valid, 2)

    # 8. Save GeoTIFFs
    out_prof = profile.copy()
    out_prof.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")

    val_tif = os.path.join(PROJECT_DIR, "ml_land_value_30m.tif")
    with rasterio.open(val_tif, "w", **out_prof) as dst:
        dst.write(pred_grid, 1)
        dst.set_band_description(1, "predicted_tl_m2")

    idx_tif = os.path.join(PROJECT_DIR, "ml_price_index_30m.tif")
    with rasterio.open(idx_tif, "w", **out_prof) as dst:
        dst.write(index_grid, 1)
        dst.set_band_description(1, "land_price_index_median100")

    summary = {
        "model_name": bundle["name"],
        "reference_parcel": ref_meta,
        "pixel_size_m": float(abs(transform.a)),
        "valid_cells": n_valid,
        "pred_min_tl_m2": round(float(np.min(preds_valid)), 2),
        "pred_p05_tl_m2": round(float(np.percentile(preds_valid, 5)), 2),
        "pred_median_tl_m2": round(median_tl, 2),
        "pred_mean_tl_m2": round(float(np.mean(preds_valid)), 2),
        "pred_p95_tl_m2": round(float(np.percentile(preds_valid, 95)), 2),
        "pred_max_tl_m2": round(float(np.max(preds_valid)), 2),
        "index_min": round(float(np.min(index_valid)), 2),
        "index_max": round(float(np.max(index_valid)), 2),
    }
    meta_out = os.path.join(PROJECT_DIR, "grid_metadata.json")
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nSaved {val_tif}")
    print(f"Saved {idx_tif}")
    print(f"Saved {meta_out}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    # 9. Render clean 300 DPI report figure (Predicted TL/m² + Price Index side-by-side)
    extent = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    val_plot = np.where(valid_mask, pred_grid, np.nan)
    idx_plot = np.where(valid_mask, index_grid, np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7), constrained_layout=True)

    im1 = axes[0].imshow(
        val_plot,
        extent=extent,
        cmap="YlOrRd",
        vmin=np.percentile(preds_valid, 2),
        vmax=np.percentile(preds_valid, 98),
    )
    axes[0].set_title(f"30 m {bundle['name']} Predicted Land Value (TL/m²)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Easting (m, EPSG:32636)")
    axes[0].set_ylabel("Northing (m, EPSG:32636)")
    cbar1 = fig.colorbar(im1, ax=axes[0], shrink=0.82)
    cbar1.set_label("Predicted Value (TL/m²)")

    im2 = axes[1].imshow(
        idx_plot,
        extent=extent,
        cmap="RdYlBu_r",
        vmin=40,
        vmax=200,
    )
    axes[1].set_title(f"Land Price Index (Study Area Median = 100 = {median_tl:,.0f} TL/m²)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Easting (m, EPSG:32636)")
    axes[1].set_yticks([])
    cbar2 = fig.colorbar(im2, ax=axes[1], shrink=0.82)
    cbar2.set_label("Price Index (Median = 100)")

    fig.suptitle(
        f"Döşemealtı, Antalya — Wall-to-Wall 30 m ML Valuation Surface "
        f"(Reference: {ref_meta['alan_m2']:.0f} m² {ref_meta['imar_durumu']}, {ref_meta['tapu_durumu']})",
        fontsize=13,
        fontweight="bold",
    )
    fig_out = os.path.join(PROJECT_DIR, "Map5_ML_Grid_and_Index.png")
    plt.savefig(fig_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {fig_out}")
    print("\nPhase 1 COMPLETE! Ready for Phase 2 (Web GIS App).")


if __name__ == "__main__":
    main()
