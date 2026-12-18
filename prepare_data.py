"""
Step 1 & Step 3 glue script for the Dosemealti Land Value GIS/ML pipeline.

Fixes scientific-notation ID mismatches from Google Earth Engine CSV exports
(e.g. '1.289386384E9' -> '1289386384') and catches row-drop join bugs before
osm_features.py runs.
"""

from pathlib import Path
import re
import pandas as pd
import geopandas as gpd


RAW_CANDIDATES = [
    'Dosemealti_300.csv',
    'BSM419_Dosemealti_Satilik_Arsa_Veri_Toplama.csv',
]
GEE_CSV = Path('gee_features.csv')


def normalize_id(series: pd.Series) -> pd.Series:
    """Standardize ilan_no strings, safely parsing integers, '.0' floats, and GEE scientific notation."""
    out = []
    for val in series:
        s = str(val).strip()
        if not s or s.lower() == 'nan':
            out.append('')
            continue
        try:
            f = float(s)
            if f.is_integer():
                out.append(str(int(round(f))))
            else:
                # Preserve non-integer floats (e.g. accidental coord in ilan_no) consistently for join
                out.append(f"{f:.7f}".rstrip('0').rstrip('.'))
        except ValueError:
            out.append(s)
    return pd.Series(out, index=series.index, dtype=str)


def find_raw_csv() -> Path:
    for name in RAW_CANDIDATES:
        p = Path(name)
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Master CSV not found. Place one of {RAW_CANDIDATES} in the working directory."
    )


def fix_corrupted_ids_from_url(df: pd.DataFrame) -> pd.DataFrame:
    """If any row's ilan_no is not a 10-digit ID (e.g. Row 233 had '37.1691878'), recover from URL."""
    if 'url' not in df.columns:
        return df
    bad_mask = ~df['ilan_no'].astype(str).str.match(r'^\d{8,12}$')
    if bad_mask.any():
        for idx in df[bad_mask].index:
            m = re.search(r'-(\d{9,11})/detay', str(df.loc[idx, 'url']))
            if m:
                old_id = df.loc[idx, 'ilan_no']
                df.loc[idx, 'ilan_no'] = m.group(1)
                print(f"Fixed corrupted ilan_no '{old_id}' -> '{m.group(1)}' from URL.")
    return df


def main():
    raw_path = find_raw_csv()
    print(f"Reading master CSV: {raw_path}")
    df = pd.read_csv(raw_path, dtype={'ilan_no': str})

    # Drop completely empty trailing rows and normalize IDs
    df = df[df['ilan_no'].notna()].copy()
    df['ilan_no'] = normalize_id(df['ilan_no'])

    # Keep only validated rows if veri_kontrol exists
    if 'veri_kontrol' in df.columns:
        bad = df[df['veri_kontrol'].astype(str).str.strip() != 'GEÇERLİ']
        if len(bad):
            print(f"WARNING: Dropping {len(bad)} non-GEÇERLİ rows.")
            df = df[df['veri_kontrol'].astype(str).str.strip() == 'GEÇERLİ'].copy()

    # Ensure numeric types
    num_cols = ['alan_m2', 'fiyat_tl', 'unit_tl_m2', 'kaks_emsal', 'gabari_m', 'latitude', 'longitude']
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df['unit_tl_m2'] = (df['fiyat_tl'] / df['alan_m2']).round(2)

    assert df['ilan_no'].is_unique, "Duplicate ilan_no detected!"
    assert df[['latitude', 'longitude', 'unit_tl_m2']].notna().all().all(), "Missing coords or prices!"

    # Project WGS84 (EPSG:4326) -> UTM Zone 36N (EPSG:32636)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(df['longitude'], df['latitude']),
        crs=4326,
    ).to_crs(32636)
    df['x'] = gdf.geometry.x.round(2)
    df['y'] = gdf.geometry.y.round(2)

    # For clean GEE uploads (when gee_features.csv does not exist yet), fix any bad ilan_no first
    if not GEE_CSV.exists():
        df_out = fix_corrupted_ids_from_url(df.copy())
        df_out.to_csv('value_points.csv', index=False, encoding='utf-8')
        print(f"Saved value_points.csv ({len(df_out)} rows, EPSG:4326 + UTM36N x/y).")
        print(
            "Next step:\n"
            "  1) Upload `value_points.csv` to Google Earth Engine Assets.\n"
            "  2) Run `gee_features.js` and download `gee_features.csv` here.\n"
            "  3) Re-run `python prepare_data.py` to generate `value_points_gee.csv`."
        )
        return

    # Post-GEE merge: join on normalized ilan_no (handles GEE scientific notation like '1.289386384E9')
    gee = pd.read_csv(GEE_CSV, dtype={'ilan_no': str})
    gee['ilan_no'] = normalize_id(gee['ilan_no'])
    drop_meta = [c for c in ['system:index', '.geo'] if c in gee.columns]
    gee = gee.drop(columns=drop_meta)

    merged = df.merge(gee, on='ilan_no', how='inner', validate='one_to_one')

    # If the user already fixed Row 233's ilan_no in the CSV but GEE still has '37.1691878' (or vice versa),
    # try recovering Row 233 automatically after fixing URL IDs on both sides if needed
    if len(merged) < len(df):
        df_fixed = fix_corrupted_ids_from_url(df.copy())
        gee_fixed = gee.copy()
        gee_fixed.loc[gee_fixed['ilan_no'] == '37.1691878', 'ilan_no'] = '1317976507'
        merged_alt = df_fixed.merge(gee_fixed, on='ilan_no', how='inner', validate='one_to_one')
        if len(merged_alt) > len(merged):
            merged = merged_alt

    if len(merged) != len(df):
        raise RuntimeError(
            f"Merge matched only {len(merged)}/{len(df)} rows!\n"
            f"  Sample master ilan_no: {df['ilan_no'].head(5).tolist()}\n"
            f"  Sample GEE ilan_no:    {gee['ilan_no'].head(5).tolist()}"
        )

    # Clean up Row 233's ilan_no after joining so final dataset has valid 10-digit IDs
    merged = fix_corrupted_ids_from_url(merged)

    gee_cols = [c for c in gee.columns if c != 'ilan_no']
    na_counts = merged[gee_cols].isna().sum()
    na_counts = na_counts[na_counts > 0]
    if len(na_counts):
        print("WARNING: Null GEE feature values found:\n", na_counts.to_string())

    merged.to_csv('value_points_gee.csv', index=False, encoding='utf-8')
    print(f"SUCCESS: Saved value_points_gee.csv ({merged.shape[0]} rows x {merged.shape[1]} cols).")
    print(
        f"Coordinate span: lat {merged['latitude'].min():.4f}..{merged['latitude'].max():.4f}, "
        f"lon {merged['longitude'].min():.4f}..{merged['longitude'].max():.4f}"
    )
    print("Next step: run `python osm_features.py`")


if __name__ == '__main__':
    main()
