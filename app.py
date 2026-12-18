"""
BSM419 / CME434 Coğrafi Bilgi Sistemleri — Karabük Üniversitesi
Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi (Döşemealtı, Antalya)
Grup Üyeleri: Ayyoub Elfetouaki (2210205553), Yassine El Hamydy (2210205585)
Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab

Self-contained offline backend: zero runtime API calls (no GEE / Google Maps API).
"""

import base64
import datetime
import io
import json
import os
import re
import numpy as np
import pandas as pd
import joblib
import folium
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium
import streamlit as st
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.base import clone
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold

# ---------------------------------------------------------------------------
# PAGE CONFIG & MANDATORY PROJECT METADATA
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Döşemealtı CBS & ML Arsa Değerleme KDS",
    page_icon="🗺️",
    layout="wide",
)

PROJECT_TITLE = "Karar Destek için CBS ve Makine Öğrenmesi Tabanlı Arsa Değerleme Sistemi — Döşemealtı, Antalya"
COURSE_INFO = "BSM419 / CME434 Coğrafi Bilgi Sistemleri | Bilgisayar Mühendisliği Bölümü, Karabük Üniversitesi"
STUDENTS_TEXT = "Ayyoub Elfetouaki (2210205553)  •  Yassine El Hamydy (2210205585)"
ADVISOR_TEXT = "Danışman: Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
TR_MAP = str.maketrans("ğĞüÜşŞıİöÖçÇ", "gGuUsSiIoOcC")

IMAR_OPTIONS = ["Konut", "Villa", "Tarla", "Ticari", "Karma", "Sanayi", "Bağ-Bahçe"]
TAPU_OPTIONS = ["Müstakil Tapulu", "Hisseli Tapulu"]


def sanitize_col(name: str) -> str:
    cleaned = str(name).translate(TR_MAP)
    return re.sub(r"[^A-Za-z0-9_]+", "_", cleaned).strip("_")


# ---------------------------------------------------------------------------
# PURE-NUMPY WGS84 <-> UTM ZONE 36N (EPSG:32636) — ZERO GDAL/PYPROJ NEEDED
# ---------------------------------------------------------------------------
def latlon_to_utm36n(lat, lon):
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    k0 = 0.9996
    lon0 = np.radians(33.0)

    lat_r = np.radians(lat)
    lon_r = np.radians(lon)
    sin_lat = np.sin(lat_r)
    cos_lat = np.cos(lat_r)
    tan_lat = np.tan(lat_r)

    N = a / np.sqrt(1.0 - e2 * sin_lat**2)
    T = tan_lat**2
    C = ep2 * cos_lat**2
    A = cos_lat * (lon_r - lon0)

    M = a * (
        (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0) * lat_r
        - (3.0 * e2 / 8.0 + 3.0 * e2**2 / 32.0 + 45.0 * e2**3 / 1024.0) * np.sin(2.0 * lat_r)
        + (15.0 * e2**2 / 256.0 + 45.0 * e2**3 / 1024.0) * np.sin(4.0 * lat_r)
        - (35.0 * e2**3 / 3072.0) * np.sin(6.0 * lat_r)
    )

    x = 500000.0 + k0 * N * (
        A
        + (1.0 - T + C) * A**3 / 6.0
        + (5.0 - 18.0 * T + T**2 + 72.0 * C - 58.0 * ep2) * A**5 / 120.0
    )
    y = k0 * (
        M
        + N * tan_lat * (
            A**2 / 2.0
            + (5.0 - T + 9.0 * C + 4.0 * C**2) * A**4 / 24.0
            + (61.0 - 58.0 * T + T**2 + 600.0 * C - 330.0 * ep2) * A**6 / 720.0
        )
    )
    return x, y


def utm36n_to_latlon(x, y):
    a = 6378137.0
    f = 1.0 / 298.257223563
    e2 = f * (2.0 - f)
    ep2 = e2 / (1.0 - e2)
    e1 = (1.0 - np.sqrt(1.0 - e2)) / (1.0 + np.sqrt(1.0 - e2))
    k0 = 0.9996
    lon0 = np.radians(33.0)

    x_adj = x - 500000.0
    M = y / k0
    mu = M / (a * (1.0 - e2 / 4.0 - 3.0 * e2**2 / 64.0 - 5.0 * e2**3 / 256.0))

    phi1 = (
        mu
        + (3.0 * e1 / 2.0 - 27.0 * e1**3 / 32.0) * np.sin(2.0 * mu)
        + (21.0 * e1**2 / 16.0 - 55.0 * e1**4 / 32.0) * np.sin(4.0 * mu)
        + (151.0 * e1**3 / 96.0) * np.sin(6.0 * mu)
        + (1097.0 * e1**4 / 512.0) * np.sin(8.0 * mu)
    )

    sin_p = np.sin(phi1)
    cos_p = np.cos(phi1)
    tan_p = np.tan(phi1)

    N1 = a / np.sqrt(1.0 - e2 * sin_p**2)
    T1 = tan_p**2
    C1 = ep2 * cos_p**2
    R1 = a * (1.0 - e2) / (1.0 - e2 * sin_p**2) ** 1.5
    D = x_adj / (N1 * k0)

    lat_r = phi1 - (N1 * tan_p / R1) * (
        D**2 / 2.0
        - (5.0 + 3.0 * T1 + 10.0 * C1 - 4.0 * C1**2 - 9.0 * ep2) * D**4 / 24.0
        + (61.0 + 90.0 * T1 + 298.0 * C1 + 45.0 * T1**2 - 252.0 * ep2 - 3.0 * C1**2) * D**6 / 720.0
    )
    lon_r = lon0 + (
        D
        - (1.0 + 2.0 * T1 + C1) * D**3 / 6.0
        + (5.0 - 2.0 * C1 + 28.0 * T1 - 3.0 * C1**2 + 8.0 * ep2 + 24.0 * T1**2) * D**5 / 120.0
    ) / cos_p

    return np.degrees(lat_r), np.degrees(lon_r)


# ---------------------------------------------------------------------------
# LOAD LOCAL SELF-CONTAINED BACKEND ARTIFACTS
# ---------------------------------------------------------------------------
@st.cache_resource
def load_backend():
    bundle = joblib.load(os.path.join(DATA_DIR, "best_model.joblib"))
    df = pd.read_csv(os.path.join(DATA_DIR, "regression_dataset_public.csv"))
    comp = pd.read_csv(os.path.join(DATA_DIR, "model_comparison.csv"))
    with open(os.path.join(DATA_DIR, "grid_metadata.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(DATA_DIR, "study_boundary_wgs84.geojson"), encoding="utf-8") as f:
        boundary_geojson = json.load(f)

    npz = np.load(os.path.join(DATA_DIR, "web_backend_grid.npz"), allow_pickle=False)
    grid = {
        "spatial_stack": npz["spatial_stack"].astype(np.float32),
        "band_names": [str(b) for b in npz["band_names"].tolist()],
        "valid_mask": npz["valid_mask"].astype(bool),
        "pred_tl_m2": npz["pred_tl_m2"].astype(np.float32),
        "price_index": npz["price_index"].astype(np.float32),
        "transform": npz["transform"].astype(np.float64),  # [a, b, c, d, e, f]
        "median_tl_m2": float(npz["median_tl_m2"][0]),
    }

    # Compute exact WGS84 bounding box of the UTM grid for Folium ImageOverlay
    H, W = grid["valid_mask"].shape
    a, _, c, _, e, f_val = grid["transform"]
    corners_x = np.array([c, c + W * a, c, c + W * a])
    corners_y = np.array([f_val, f_val, f_val + H * e, f_val + H * e])
    c_lats, c_lons = utm36n_to_latlon(corners_x, corners_y)
    grid["wgs84_bounds"] = [
        [float(c_lats.min()), float(c_lons.min())],
        [float(c_lats.max()), float(c_lons.max())],
    ]
    return bundle, df, comp, meta, boundary_geojson, grid


# ---------------------------------------------------------------------------
# LOCAL FEATURE EXTRACTION, MODEL PREDICTION & RETRAINING
# ---------------------------------------------------------------------------
def build_feature_matrix(df_in: pd.DataFrame, model_features: list, zoned_zero_as_minus1: bool = True) -> pd.DataFrame:
    d = df_in.copy()
    ag_mask = d["imar_durumu"].isin(["Tarla", "Bağ-Bahçe"])
    for col in ["kaks_emsal", "gabari_m"]:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")
            d.loc[(~ag_mask) & (d[col] == 0), col] = np.nan

    drop_cols = [
        "parcel_id", "ilan_no", "ilan_tarihi", "url", "mahalle", "fiyat_tl",
        "unit_tl_m2", "kimden", "toplayan", "veri_kontrol",
        "latitude", "longitude", "x", "y",
        "pred_tl_m2", "price_index", "diff_pct", "value_class",
    ]
    X_raw = d.drop(columns=drop_cols, errors="ignore")
    X = pd.get_dummies(X_raw, columns=["imar_durumu", "tapu_durumu"], dtype=int)
    X.columns = [sanitize_col(col) for col in X.columns]
    X = X.reindex(columns=model_features, fill_value=0)
    fill_val = -1.0 if zoned_zero_as_minus1 else 0.0
    return X.fillna(fill_val)


def sample_spatial_features(lat: float, lon: float, grid: dict):
    """Look up all 18 local GEE + OSM spatial features from web_backend_grid.npz."""
    x, y = latlon_to_utm36n(lat, lon)
    a, _, c, _, e, f_val = grid["transform"]
    col = int(np.floor((x - c) / a))
    row = int(np.floor((y - f_val) / e))
    H, W = grid["valid_mask"].shape

    if not (0 <= row < H and 0 <= col < W):
        return None, (x, y), "Seçilen nokta Döşemealtı çalışma alanı sınırlarının dışında."
    if not grid["valid_mask"][row, col]:
        return None, (x, y), "Seçilen nokta çalışma alanı tampon poligonunun dışında (geçerli piksel yok)."

    feats = {
        band: float(grid["spatial_stack"][i, row, col])
        for i, band in enumerate(grid["band_names"])
    }
    return feats, (float(x), float(y)), None


def predict_single_point(
    lat: float,
    lon: float,
    imar: str,
    tapu: str,
    alan_m2: float,
    kaks_emsal: float,
    gabari_m: float,
    model,
    model_features: list,
    grid: dict,
    median_tl: float,
    zoned_zero_as_minus1: bool = True,
    spatial_overrides: dict = None,
):
    feats, (x, y), err = sample_spatial_features(lat, lon, grid)
    if err:
        return None, None, None, None, err

    if spatial_overrides:
        feats.update(spatial_overrides)

    row_dict = {
        "imar_durumu": imar,
        "tapu_durumu": tapu,
        "alan_m2": float(alan_m2),
        "kaks_emsal": float(kaks_emsal),
        "gabari_m": float(gabari_m),
        **feats,
    }
    X_row = build_feature_matrix(pd.DataFrame([row_dict]), model_features, zoned_zero_as_minus1)
    pred_tl = float(np.exp(model.predict(X_row)[0]))
    price_idx = (pred_tl / median_tl) * 100.0
    return pred_tl, price_idx, feats, (x, y), None


def score_dataset(df: pd.DataFrame, model, model_features: list, median_tl: float, threshold_pct: float = 15.0):
    out = df.copy()
    X = build_feature_matrix(out, model_features, zoned_zero_as_minus1=True)
    preds = np.exp(model.predict(X))
    out["pred_tl_m2"] = np.round(preds, 2)
    out["price_index"] = np.round((preds / median_tl) * 100.0, 1)
    out["diff_pct"] = np.round((out["unit_tl_m2"] / out["pred_tl_m2"] - 1.0) * 100.0, 1)

    def classify(pct):
        if pct < -threshold_pct:
            return "Ucuz (Cheap)"
        if pct > threshold_pct:
            return "Pahalı (Expensive)"
        return "Makul (Fair)"

    out["value_class"] = out["diff_pct"].apply(classify)
    return out


def evaluate_spatial_cv(df: pd.DataFrame, base_model, model_features: list):
    """5-fold 3 km spatial block CV matching train_models.py."""
    X = build_feature_matrix(df, model_features, zoned_zero_as_minus1=True)
    y_log = np.log(df["unit_tl_m2"].values.astype(float))
    y_tl = df["unit_tl_m2"].values.astype(float)
    blocks = (df["x"] // 3000).astype(int).astype(str) + "_" + (df["y"] // 3000).astype(int).astype(str)

    n_splits = min(5, max(2, blocks.nunique()))
    gkf = GroupKFold(n_splits=n_splits)
    oof_log = np.zeros(len(y_log))
    for tr, te in gkf.split(X, y_log, blocks):
        m = clone(base_model)
        if hasattr(m, "n_jobs"):
            m.n_jobs = -1
        m.fit(X.iloc[tr], y_log[tr])
        oof_log[te] = m.predict(X.iloc[te])

    oof_tl = np.exp(oof_log)
    metrics = {
        "R2": round(float(r2_score(y_tl, oof_tl)), 3),
        "RMSE_TL_m2": round(float(mean_squared_error(y_tl, oof_tl) ** 0.5), 1),
        "MAE_TL_m2": round(float(mean_absolute_error(y_tl, oof_tl)), 1),
        "R2_log": round(float(r2_score(y_log, oof_log)), 3),
        "n_parcels": int(len(df)),
    }

    final_model = clone(base_model)
    if hasattr(final_model, "n_jobs"):
        final_model.n_jobs = -1
    final_model.fit(X, y_log)
    return final_model, metrics


def predict_grid_surface(
    model,
    model_features: list,
    grid: dict,
    ref_parcel: dict,
    step: int = 2,
    infra_override: tuple = None,
):
    """
    Predicts wall-to-wall TL/m² and Price Index on the local backend grid.
    step=2 runs on 120 m sub-grid (~52k cells) in ~1.5-3s on Streamlit Cloud.
    infra_override: optional (band_name, new_x_utm, new_y_utm) for infrastructure scenarios.
    """
    sub_mask = grid["valid_mask"][::step, ::step]
    H, W = sub_mask.shape
    a, b, c, d_t, e, f_val = grid["transform"]
    a_s, e_s = a * step, e * step

    band_idx = {name: i for i, name in enumerate(grid["band_names"])}
    n_valid = int(sub_mask.sum())
    X_mat = np.zeros((n_valid, len(model_features)), dtype=np.float32)

    # Precompute distance to new infrastructure if requested
    infra_dist_valid = None
    infra_band = None
    if infra_override is not None:
        infra_band, ix, iy = infra_override
        rows_idx, cols_idx = np.where(sub_mask)
        xs = c + (cols_idx + 0.5) * a_s
        ys = f_val + (rows_idx + 0.5) * e_s
        infra_dist_valid = np.hypot(xs - ix, ys - iy).astype(np.float32)

    # Build static reference parcel columns
    ref_imar = ref_parcel["imar_durumu"]
    ref_tapu = ref_parcel["tapu_durumu"]
    imar_col = sanitize_col(f"imar_durumu_{ref_imar}")
    tapu_col = sanitize_col(f"tapu_durumu_{ref_tapu}")
    kaks_val = float(ref_parcel["kaks_emsal"])
    gabari_val = float(ref_parcel["gabari_m"])
    if ref_imar not in ("Tarla", "Bağ-Bahçe"):
        kaks_val = -1.0 if kaks_val == 0 else kaks_val
        gabari_val = -1.0 if gabari_val == 0 else gabari_val

    for col_i, feat in enumerate(model_features):
        if feat in band_idx:
            arr = grid["spatial_stack"][band_idx[feat], ::step, ::step][sub_mask]
            if infra_band == feat and infra_dist_valid is not None:
                arr = np.minimum(arr, infra_dist_valid)
            X_mat[:, col_i] = arr
        elif feat == "alan_m2":
            X_mat[:, col_i] = float(ref_parcel["alan_m2"])
        elif feat == "kaks_emsal":
            X_mat[:, col_i] = kaks_val
        elif feat == "gabari_m":
            X_mat[:, col_i] = gabari_val
        elif feat == imar_col or feat == tapu_col:
            X_mat[:, col_i] = 1.0
        else:
            X_mat[:, col_i] = 0.0

    preds = np.exp(model.predict(pd.DataFrame(X_mat, columns=model_features))).astype(np.float32)
    med = float(np.median(preds))

    pred_2d = np.full((H, W), np.nan, dtype=np.float32)
    pred_2d[sub_mask] = preds
    idx_2d = np.full((H, W), np.nan, dtype=np.float32)
    idx_2d[sub_mask] = (preds / med) * 100.0

    sub_transform = np.array([a_s, b, c, d_t, e_s, f_val], dtype=np.float64)
    return pred_2d, idx_2d, med, sub_transform


# ---------------------------------------------------------------------------
# RASTER -> ACCURATE WGS84 PNG OVERLAY FOR FOLIUM
# ---------------------------------------------------------------------------
def raster_to_wgs84_png_uri(
    utm_array: np.ndarray,
    utm_transform: np.ndarray,
    wgs84_bounds: list,
    cmap_name: str,
    vmin: float,
    vmax: float,
    alpha: float = 0.72,
    out_size: tuple = (280, 240),
):
    """Warps a UTM36N array onto a regular WGS84 grid in pure NumPy and encodes an RGBA PNG data URI."""
    south, west = wgs84_bounds[0]
    north, east = wgs84_bounds[1]
    out_h, out_w = out_size

    lats = np.linspace(north, south, out_h)
    lons = np.linspace(west, east, out_w)
    lon_g, lat_g = np.meshgrid(lons, lats)

    ux, uy = latlon_to_utm36n(lat_g, lon_g)
    a, _, c, _, e, f_val = utm_transform
    cols = np.floor((ux - c) / a).astype(np.int32)
    rows = np.floor((uy - f_val) / e).astype(np.int32)

    H, W = utm_array.shape
    in_bounds = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    sampled = np.full((out_h, out_w), np.nan, dtype=np.float32)
    sampled[in_bounds] = utm_array[rows[in_bounds], cols[in_bounds]]

    valid = np.isfinite(sampled) & (sampled > -9000)
    norm = np.clip((np.where(valid, sampled, vmin) - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    cmap = matplotlib.colormaps[cmap_name]
    rgba = (cmap(norm) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(valid, int(alpha * 255), 0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def add_colorbar_legend(m: folium.Map, title: str, cmap_name: str, vmin: float, vmax: float, fmt: str = "{:,.0f}"):
    cmap = matplotlib.colormaps[cmap_name]
    stops = [matplotlib.colors.to_hex(cmap(p)) for p in np.linspace(0, 1, 7)]
    grad = ", ".join(stops)
    mid = (vmin + vmax) / 2.0
    html = f"""
    <div style="
        position: fixed; bottom: 26px; left: 26px; z-index: 9999;
        background: rgba(255,255,255,0.93); padding: 10px 14px;
        border: 1px solid #bbb; border-radius: 6px; font-size: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.2); min-width: 230px; color: #111;
    ">
      <div style="font-weight: 700; margin-bottom: 6px;">{title}</div>
      <div style="height: 12px; background: linear-gradient(to right, {grad}); border-radius: 3px; border: 1px solid #999;"></div>
      <div style="display:flex; justify-content:space-between; margin-top:4px; font-size:11px;">
        <span>{fmt.format(vmin)}</span>
        <span>{fmt.format(mid)}</span>
        <span>{fmt.format(vmax)}</span>
      </div>
    </div>
    """
    m.get_root().html.add_child(folium.Element(html))


def make_base_map(center: list, zoom: int, basemap_mode: str, boundary_geojson: dict) -> folium.Map:
    if basemap_mode == "Çevrimdışı (Harici Altlık Yok)":
        m = folium.Map(location=center, zoom_start=zoom, tiles=None, control_scale=True)
        m.get_root().html.add_child(
            folium.Element("<style>.leaflet-container { background: #eef2f5 !important; }</style>")
        )
    elif basemap_mode == "Esri Light Gray (Çevrimiçi)":
        m = folium.Map(location=center, zoom_start=zoom, tiles="Esri.WorldGrayCanvas", control_scale=True)
    else:
        m = folium.Map(location=center, zoom_start=zoom, tiles="OpenStreetMap", control_scale=True)

    folium.GeoJson(
        boundary_geojson,
        name="Çalışma Alanı Sınırı (Döşemealtı)",
        style_function=lambda _: {"fillColor": "#dfe6ec", "fillOpacity": 0.12, "color": "#1f2937", "weight": 2},
    ).add_to(m)
    return m 


def df_to_geojson_str(df_in: pd.DataFrame) -> str:
    features = []
    for _, row in df_in.iterrows():
        props = {
            k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v))
            for k, v in row.items()
            if k not in ("latitude", "longitude")
        }
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(row["longitude"]), float(row["latitude"])]},
                "properties": props,
            }
        )
    return json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# MANDATORY HEADER & DISCLAIMER (SHOWN ON EVERY PAGE)
# ---------------------------------------------------------------------------
def render_mandatory_header(model_version: str, model_date: str, n_parcels: int):
    st.markdown(
        f"""
        <div style="background: linear-gradient(90deg, #0f172a 0%, #1e3a5f 100%);
                    color: white; padding: 14px 18px; border-radius: 10px; margin-bottom: 10px;">
            <div style="font-size: 20px; font-weight: 700; margin-bottom: 4px;">🗺️ {PROJECT_TITLE}</div>
            <div style="font-size: 13px; opacity: 0.92;">{COURSE_INFO}</div>
            <div style="font-size: 13px; margin-top: 6px;">
                <b>Grup Üyeleri:</b> {STUDENTS_TEXT} &nbsp;|&nbsp; <b>{ADVISOR_TEXT}</b>
                &nbsp;|&nbsp; <b>Aktif Model:</b> {model_version} ({model_date}, n={n_parcels})
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "⚠️ **Önemli Yasal Uyarı (Disclaimer):** Bu web CBS uygulamasındaki tahminler ve fiyat endeksleri "
        "yalnızca akademik ve karar destek amaçlı yol gösterici tahminlerdir; lisanslı bir gayrimenkul "
        "değerleme uzmanının resmî ekspertiz raporu yerine geçmez. *(Indicative estimates only — not an official licensed appraisal.)*"
    )


# ---------------------------------------------------------------------------
# INITIALIZE SESSION STATE
# ---------------------------------------------------------------------------
bundle, base_df, model_comp, grid_meta, boundary_geojson, backend_grid = load_backend()

if "active_model" not in st.session_state:
    st.session_state.active_model = bundle["model"]
    st.session_state.model_features = bundle["features"]
    st.session_state.model_name = bundle["name"]
    st.session_state.model_version = "v1.0 (Baseline)"
    st.session_state.model_date = "2026-12-16"
    st.session_state.active_df = base_df.copy()
    st.session_state.active_pred_grid = backend_grid["pred_tl_m2"]
    st.session_state.active_idx_grid = backend_grid["price_index"]
    st.session_state.active_grid_transform = backend_grid["transform"]
    st.session_state.active_median = backend_grid["median_tl_m2"]
    rf_row = model_comp[model_comp["model"] == bundle["name"]].iloc[0]
    st.session_state.baseline_metrics = {
        "R2": float(rf_row["R2"]),
        "RMSE_TL_m2": float(rf_row["RMSE_TL_m2"]),
        "MAE_TL_m2": float(rf_row["MAE_TL_m2"]),
        "R2_log": float(rf_row["R2_log"]),
        "n_parcels": int(len(base_df)),
    }
    st.session_state.current_metrics = st.session_state.baseline_metrics.copy()
    st.session_state.retrain_history = []

# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION & GLOBAL CONTROLS
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🧭 Gezinme\n**{ADVISOR_TEXT}**")
    page = st.radio(
        "Sayfa Seçin",
        [
            "1. Etkileşimli Harita & Fiyat Endeksi",
            "2. Makul Fiyat Kontrolü (Alıcı)",
            "3. İlan Arama & En İyi Fırsatlar",
            "4. Senaryo Simülatörü (Emsal / Metro / Park)",
            "5. Yeni Veri Yükle & Modeli Güncelle",
            "6. Model Performansı & Sistem Bilgisi",
        ],
    )
    st.divider()
    basemap_mode = st.selectbox(
        "Altlık Harita (Basemap)",
        [
            "Esri Light Gray (Çevrimiçi)",
            "OpenStreetMap",
            "Çevrimdışı (Harici Altlık Yok)",
        ],
        help="Çevrimiçi altlık isteğe bağlıdır; çevrimdışı modda tüm yerel katmanlar ve tahminler çalışmaya devam eder.",
    )
    fair_tol = st.slider("Makul Fiyat Toleransı (±%)", 5, 30, 15, step=5)
    st.divider()
    st.caption(
        f"**Yerel Arka Uç:** Aktif (0 Harici API)\n\n"
        f"**Model:** {st.session_state.model_name} ({st.session_state.model_version})\n\n"
        f"**Çalışma Alanı Medyanı (Endeks=100):** {st.session_state.active_median:,.0f} TL/m²"
    )

# Always render mandatory header + disclaimer on EVERY page
render_mandatory_header(
    st.session_state.model_version,
    st.session_state.model_date,
    len(st.session_state.active_df),
)

scored_df = score_dataset(
    st.session_state.active_df,
    st.session_state.active_model,
    st.session_state.model_features,
    st.session_state.active_median,
    threshold_pct=float(fair_tol),
)

map_center = [
    float(scored_df["latitude"].mean()),
    float(scored_df["longitude"].mean()),
]


# ===========================================================================
# PAGE 1: INTERACTIVE MAP, CLICK-TO-VALUE & LAND PRICE INDEX
# ===========================================================================
if page.startswith("1."):
    st.subheader("🗺️ Etkileşimli Arsa Değerleme & Arazi Fiyat Endeksi Haritası")

    c1, c2, c3, c4 = st.columns([1.3, 1.3, 1.3, 1.1])
    with c1:
        layer_choice = st.selectbox(
            "Raster Katmanı",
            [
                "Arazi Fiyat Endeksi (Medyan = 100)",
                "Tahmin Edilen Birim Değer (TL/m²)",
                "Raster Kapalı (Yalnızca Noktalar)",
            ],
        )
    with c2:
        sel_imar = st.multiselect("İmar Durumu Filtresi", sorted(scored_df["imar_durumu"].unique()), default=sorted(scored_df["imar_durumu"].unique()))
    with c3:
        sel_vclass = st.multiselect(
            "Değer Sınıfı Filtresi",
            ["Ucuz (Cheap)", "Makul (Fair)", "Pahalı (Expensive)"],
            default=["Ucuz (Cheap)", "Makul (Fair)", "Pahalı (Expensive)"],
        )
    with c4:
        raster_opacity = st.slider("Harita Saydamlığı", 0.2, 1.0, 0.72, 0.05)

    filt_df = scored_df[
        scored_df["imar_durumu"].isin(sel_imar) & scored_df["value_class"].isin(sel_vclass)
    ].copy()

    # Build map
    m = make_base_map(map_center, 11, basemap_mode, boundary_geojson)

    if layer_choice == "Arazi Fiyat Endeksi (Medyan = 100)":
        uri = raster_to_wgs84_png_uri(
            st.session_state.active_idx_grid,
            st.session_state.active_grid_transform,
            backend_grid["wgs84_bounds"],
            cmap_name="RdYlBu_r",
            vmin=40.0,
            vmax=200.0,
            alpha=raster_opacity,
        )
        folium.raster_layers.ImageOverlay(
            image=uri,
            bounds=backend_grid["wgs84_bounds"],
            name="Arazi Fiyat Endeksi (Medyan=100)",
            interactive=False,
        ).add_to(m)
        add_colorbar_legend(
            m,
            f"Arazi Fiyat Endeksi (Medyan = 100 = {st.session_state.active_median:,.0f} TL/m²)",
            "RdYlBu_r",
            40.0,
            200.0,
            "{:.0f}",
        )
    elif layer_choice == "Tahmin Edilen Birim Değer (TL/m²)":
        valid_vals = st.session_state.active_pred_grid[
            np.isfinite(st.session_state.active_pred_grid) & (st.session_state.active_pred_grid > 0)
        ]
        p2, p98 = float(np.percentile(valid_vals, 2)), float(np.percentile(valid_vals, 98))
        uri = raster_to_wgs84_png_uri(
            st.session_state.active_pred_grid,
            st.session_state.active_grid_transform,
            backend_grid["wgs84_bounds"],
            cmap_name="YlOrRd",
            vmin=p2,
            vmax=p98,
            alpha=raster_opacity,
        )
        folium.raster_layers.ImageOverlay(
            image=uri,
            bounds=backend_grid["wgs84_bounds"],
            name="ML Tahmini (TL/m²)",
            interactive=False,
        ).add_to(m)
        add_colorbar_legend(m, "Tahmin Edilen Değer (TL/m²)", "YlOrRd", p2, p98, "{:,.0f} TL")

    color_map = {"Ucuz (Cheap)": "#16a34a", "Makul (Fair)": "#f59e0b", "Pahalı (Expensive)": "#dc2626"}
    pts_fg = folium.FeatureGroup(name=f"İlan Noktaları ({len(filt_df)})")
    for _, r in filt_df.iterrows():
        col = color_map.get(r["value_class"], "#2563eb")
        popup_html = (
            f"<b>{r['parcel_id']} — {r.get('mahalle', '')}</b><br>"
            f"İmar: {r['imar_durumu']} | Tapu: {r['tapu_durumu']}<br>"
            f"Alan: {r['alan_m2']:,.0f} m² | Emsal: {r['kaks_emsal']}<br>"
            f"İstenen: <b>{r['unit_tl_m2']:,.0f} TL/m²</b><br>"
            f"ML Tahmini: <b>{r['pred_tl_m2']:,.0f} TL/m²</b><br>"
            f"Fiyat Endeksi: <b>{r['price_index']:.1f}</b><br>"
            f"Durum: <b>{r['value_class']}</b> ({r['diff_pct']:+.1f}%)"
        )
        folium.CircleMarker(
            location=[float(r["latitude"]), float(r["longitude"])],
            radius=5,
            color="#111827",
            weight=0.8,
            fill=True,
            fill_color=col,
            fill_opacity=0.88,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{r['parcel_id']} | {r['imar_durumu']} | {r['unit_tl_m2']:,.0f} TL/m² ({r['value_class']})",
        ).add_to(pts_fg)
    pts_fg.add_to(m)
    folium.LayerControl(collapsed=True).add_to(m)

    col_map, col_panel = st.columns([2.2, 1.1])
    with col_map:
        st.caption("Haritada herhangi bir konuma tıklayarak yerel arka uçtan anlık değer tahmini alın veya bir ilan noktasına tıklayın.")
        map_out = st_folium(
            m,
            height=540,
            use_container_width=True,
            returned_objects=["last_clicked", "last_object_clicked"],
            key="main_valuation_map",
        )

    with col_panel:
        st.markdown("#### 📍 Konum / Parsel Sorgulama")
        lookup_mode = st.radio("Seçim Yöntemi", ["Haritaya Tıkla", "İlan Listesinden Seç"], horizontal=True)

        if lookup_mode == "İlan Listesinden Seç":
            chosen_id = st.selectbox("Parsel ID", filt_df["parcel_id"].tolist() if len(filt_df) else scored_df["parcel_id"].tolist())
            row = scored_df[scored_df["parcel_id"] == chosen_id].iloc[0]
            st.metric("ML Tahmin Edilen Değer", f"{row['pred_tl_m2']:,.0f} TL/m²", f"Endeks: {row['price_index']:.1f}")
            st.metric("İlan İstenen Fiyat", f"{row['unit_tl_m2']:,.0f} TL/m²", f"{row['diff_pct']:+.1f}% → {row['value_class']}")
            st.write(
                {
                    "Mahalle": row.get("mahalle", "-"),
                    "İmar / Tapu": f"{row['imar_durumu']} / {row['tapu_durumu']}",
                    "Alan (m²)": f"{row['alan_m2']:,.0f}",
                    "Toplam Fiyat (TL)": f"{row['fiyat_tl']:,.0f}",
                    "Emsal / Gabari": f"{row['kaks_emsal']} / {row['gabari_m']} m",
                    "Antalya Merkeze Uzaklık": f"{row['dist_centre_m']/1000:.2f} km",
                    "D650 / Ana Yol": f"{row['dist_d650_m']:,.0f} m / {row['dist_road_m']:,.0f} m",
                }
            )
        else:
            clicked = map_out.get("last_clicked") if map_out else None
            q_lat = clicked["lat"] if clicked else map_center[0]
            q_lon = clicked["lng"] if clicked else map_center[1]
            st.write(f"**Seçilen Koordinat:** `{q_lat:.5f}, {q_lon:.5f}`")
            q_imar = st.selectbox("İmar Durumu", IMAR_OPTIONS, index=0, key="p1_imar")
            q_tapu = st.selectbox("Tapu Durumu", TAPU_OPTIONS, index=0, key="p1_tapu")
            q_alan = st.number_input("Parsel Alanı (m²)", min_value=50.0, max_value=100000.0, value=470.0, step=50.0, key="p1_alan")
            q_kaks = st.number_input("Kaks / Emsal (Belirsiz ise 0)", min_value=0.0, max_value=5.0, value=0.60, step=0.10, key="p1_kaks")
            q_gabari = st.number_input("Gabari (m, Belirsiz ise 0)", min_value=0.0, max_value=60.0, value=9.5, step=0.5, key="p1_gab")

            pred_tl, p_idx, local_feats, utm_xy, err = predict_single_point(
                q_lat, q_lon, q_imar, q_tapu, q_alan, q_kaks, q_gabari,
                st.session_state.active_model, st.session_state.model_features,
                backend_grid, st.session_state.active_median,
            )
            if err:
                st.warning(err)
            else:
                st.metric("Tahmin Edilen Birim Değer", f"{pred_tl:,.0f} TL/m²", f"Fiyat Endeksi: {p_idx:.1f}")
                st.metric("Tahmini Toplam Arsa Değeri", f"{pred_tl * q_alan:,.0f} TL")
                with st.expander("Yerel Arka Uçtan Çıkarılan Mekânsal Öznitelikler"):
                    st.json(
                        {
                            "UTM_36N_X_Y": [round(utm_xy[0], 1), round(utm_xy[1], 1)],
                            "ndvi": round(local_feats["ndvi"], 3),
                            "ndbi": round(local_feats["ndbi"], 3),
                            "night_light": round(local_feats["night_light"], 2),
                            "elevation_m": round(local_feats["elevation"], 1),
                            "slope_deg": round(local_feats["slope"], 2),
                            "built_share": round(local_feats["built_share"], 3),
                            "dist_road_m": round(local_feats["dist_road_m"], 0),
                            "dist_bus_stop_m": round(local_feats["dist_bus_stop_m"], 0),
                            "dist_park_m": round(local_feats["dist_park_m"], 0),
                            "dist_d650_m": round(local_feats["dist_d650_m"], 0),
                            "dist_centre_m": round(local_feats["dist_centre_m"], 0),
                        }
                    )

    st.divider()
    st.markdown("#### 🏘️ Mahalle Bazlı Arazi Fiyat Endeksi Özeti & İndirme")
    if "mahalle" in filt_df.columns and len(filt_df) > 0:
        mah_summary = (
            filt_df.groupby("mahalle", as_index=False)
            .agg(
                ilan_sayisi=("parcel_id", "count"),
                medyan_istenen_tl_m2=("unit_tl_m2", "median"),
                medyan_tahmin_tl_m2=("pred_tl_m2", "median"),
                ort_fiyat_endeksi=("price_index", "mean"),
            )
            .sort_values("ort_fiyat_endeksi", ascending=False)
            .round(1)
        )
        st.dataframe(mah_summary, use_container_width=True, hide_index=True)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇️ Filtrelenmiş Değerleme Sonuçlarını İndir (CSV)",
            data=filt_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="dosemealti_degerleme_sonuclari.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            "⬇️ Filtrelenmiş Değerleme Sonuçlarını İndir (GeoJSON)",
            data=df_to_geojson_str(filt_df).encode("utf-8"),
            file_name="dosemealti_degerleme_sonuclari.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )


# ===========================================================================
# PAGE 2: FAIR PRICE CHECKER (ALICILAR İÇİN MAKUL FİYAT KONTROLÜ)
# ===========================================================================
elif page.startswith("2."):
    st.subheader("⚖️ Alıcılar İçin Makul Fiyat Kontrolü (Fair Price Check)")
    st.write(
        f"Bir ilanı seçin veya haritada konum tıklayıp arsa bilgilerini ve istenen fiyatı girin. "
        f"Sistem, yerel ML modeliyle karşılaştırarak **Ucuz (< -{fair_tol}%)**, **Makul (±{fair_tol}%)** veya **Pahalı (> +{fair_tol}%)** olarak etiketler."
    )

    mode_fp = st.radio("Giriş Modu", ["Yeni İlan / Konum Gir", "Mevcut İlandan Yükle"], horizontal=True)
    preset = None
    if mode_fp == "Mevcut İlandan Yükle":
        pid = st.selectbox("Mevcut Parsel Seçin", scored_df["parcel_id"].tolist())
        preset = scored_df[scored_df["parcel_id"] == pid].iloc[0]

    left_col, right_col = st.columns([1.2, 1.0])
    with left_col:
        default_lat = float(preset["latitude"]) if preset is not None else 37.0220
        default_lon = float(preset["longitude"]) if preset is not None else 30.6060
        m_fp = make_base_map([default_lat, default_lon], 12, basemap_mode, boundary_geojson)
        folium.Marker([default_lat, default_lon], tooltip="Seçili Konum", icon=folium.Icon(color="blue")).add_to(m_fp)
        fp_click = st_folium(
            m_fp, height=430, use_container_width=True, returned_objects=["last_clicked"], key="fair_price_map"
        )
        if fp_click and fp_click.get("last_clicked") and mode_fp == "Yeni İlan / Konum Gir":
            sel_lat = fp_click["last_clicked"]["lat"]
            sel_lon = fp_click["last_clicked"]["lng"]
        else:
            sel_lat, sel_lon = default_lat, default_lon

    with right_col:
        lat_in = st.number_input("Enlem (Latitude)", value=float(sel_lat), format="%.6f")
        lon_in = st.number_input("Boylam (Longitude)", value=float(sel_lon), format="%.6f")
        imar_idx = IMAR_OPTIONS.index(preset["imar_durumu"]) if (preset is not None and preset["imar_durumu"] in IMAR_OPTIONS) else 0
        tapu_idx = TAPU_OPTIONS.index(preset["tapu_durumu"]) if (preset is not None and preset["tapu_durumu"] in TAPU_OPTIONS) else 0
        imar_in = st.selectbox("İmar Durumu", IMAR_OPTIONS, index=imar_idx)
        tapu_in = st.selectbox("Tapu Durumu", TAPU_OPTIONS, index=tapu_idx)
        alan_in = st.number_input("Alan (m²)", min_value=50.0, max_value=200000.0, value=float(preset["alan_m2"]) if preset is not None else 500.0, step=50.0)
        kaks_in = st.number_input("Kaks / Emsal", min_value=0.0, max_value=5.0, value=float(preset["kaks_emsal"]) if (preset is not None and pd.notna(preset["kaks_emsal"])) else 0.6, step=0.1)
        gab_in = st.number_input("Gabari (m)", min_value=0.0, max_value=60.0, value=float(preset["gabari_m"]) if (preset is not None and pd.notna(preset["gabari_m"])) else 9.5, step=0.5)
        ask_total = st.number_input(
            "İstenen Toplam Fiyat (TL)",
            min_value=50000.0,
            max_value=500000000.0,
            value=float(preset["fiyat_tl"]) if preset is not None else 6000000.0,
            step=100000.0,
        )

    pred_tl, p_idx, feats, utm_xy, err = predict_single_point(
        lat_in, lon_in, imar_in, tapu_in, alan_in, kaks_in, gab_in,
        st.session_state.active_model, st.session_state.model_features,
        backend_grid, st.session_state.active_median,
    )
    if err:
        st.error(err)
    else:
        ask_unit = ask_total / alan_in
        pred_total = pred_tl * alan_in
        diff_pct = (ask_unit / pred_tl - 1.0) * 100.0

        if diff_pct < -fair_tol:
            verdict = "UCUZ / FIRSAT (CHEAP)"
            st.success(f"### ✅ Değerlendirme: {verdict} ({diff_pct:+.1f}%)")
        elif diff_pct > fair_tol:
            verdict = "PAHALI (EXPENSIVE)"
            st.error(f"### 🚨 Değerlendirme: {verdict} ({diff_pct:+.1f}%)")
        else:
            verdict = "MAKUL FİYAT (FAIR)"
            st.warning(f"### ⚖️ Değerlendirme: {verdict} ({diff_pct:+.1f}%)")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("İstenen Birim Fiyat", f"{ask_unit:,.0f} TL/m²")
        k2.metric("ML Tahmin Edilen Değer", f"{pred_tl:,.0f} TL/m²", f"Endeks: {p_idx:.1f}")
        k3.metric("Tahmini Makul Aralık (±%)", f"{pred_tl*(1-fair_tol/100):,.0f} – {pred_tl*(1+fair_tol/100):,.0f} TL/m²")
        k4.metric("Toplam Fiyat Farkı", f"{ask_total - pred_total:+,.0f} TL", f"{diff_pct:+.1f}%")

        result_report = pd.DataFrame(
            [
                {
                    "latitude": lat_in,
                    "longitude": lon_in,
                    "imar_durumu": imar_in,
                    "tapu_durumu": tapu_in,
                    "alan_m2": alan_in,
                    "asking_total_tl": ask_total,
                    "asking_tl_m2": round(ask_unit, 2),
                    "predicted_tl_m2": round(pred_tl, 2),
                    "predicted_total_tl": round(pred_total, 2),
                    "price_index": round(p_idx, 1),
                    "diff_pct": round(diff_pct, 2),
                    "verdict": verdict,
                    "model_version": st.session_state.model_version,
                }
            ]
        )
        st.download_button(
            "⬇️ Makul Fiyat Kontrol Raporunu İndir (CSV)",
            data=result_report.to_csv(index=False).encode("utf-8-sig"),
            file_name="makul_fiyat_kontrol_raporu.csv",
            mime="text/csv",
        )


# ===========================================================================
# PAGE 3: SEARCH & BEST-VALUE OPTIONS
# ===========================================================================
elif page.startswith("3."):
    st.subheader("🔍 Bütçe, Alan ve İmar Durumuna Göre İlan Arama & En Uygun Değerli Seçenekler")

    min_p, max_p = float(scored_df["fiyat_tl"].min()), float(scored_df["fiyat_tl"].max())
    min_a, max_a = float(scored_df["alan_m2"].min()), float(scored_df["alan_m2"].max())

    f1, f2, f3, f4 = st.columns(4)
    with f1:
        budget_range = st.slider("Bütçe Aralığı (Milyon TL)", 0.0, float(np.ceil(max_p / 1e6)), (0.0, float(np.ceil(max_p / 1e6))), step=0.5)
    with f2:
        area_range = st.slider("Alan Aralığı (m²)", 0, int(np.ceil(max_a)), (int(min_a), int(np.ceil(max_a))), step=100)
    with f3:
        s_imar = st.multiselect("İmar Durumu", sorted(scored_df["imar_durumu"].unique()), default=sorted(scored_df["imar_durumu"].unique()), key="s_imar")
    with f4:
        s_vclass = st.multiselect("Değer Sınıfı", ["Ucuz (Cheap)", "Makul (Fair)", "Pahalı (Expensive)"], default=["Ucuz (Cheap)", "Makul (Fair)", "Pahalı (Expensive)"], key="s_vc")

    res = scored_df[
        (scored_df["fiyat_tl"] >= budget_range[0] * 1e6)
        & (scored_df["fiyat_tl"] <= budget_range[1] * 1e6)
        & (scored_df["alan_m2"] >= area_range[0])
        & (scored_df["alan_m2"] <= area_range[1])
        & (scored_df["imar_durumu"].isin(s_imar))
        & (scored_df["value_class"].isin(s_vclass))
    ].sort_values("diff_pct", ascending=True)

    st.write(f"**Eşleşen İlan Sayısı:** `{len(res)}` (En uygun değerli — model tahminine göre en yüksek iskontolu — seçenekler en üstte sıralanmıştır.)")

    if len(res) > 0:
        top_n = res.head(10)
        m_search = make_base_map([float(res["latitude"].mean()), float(res["longitude"].mean())], 11, basemap_mode, boundary_geojson)
        color_map = {"Ucuz (Cheap)": "#16a34a", "Makul (Fair)": "#f59e0b", "Pahalı (Expensive)": "#dc2626"}
        top_ids = set(top_n["parcel_id"])

        for _, r in res.iterrows():
            is_top = r["parcel_id"] in top_ids
            folium.CircleMarker(
                location=[float(r["latitude"]), float(r["longitude"])],
                radius=8 if is_top else 4.5,
                color="#000000" if is_top else "#374151",
                weight=2 if is_top else 0.7,
                fill=True,
                fill_color="#16a34a" if is_top else color_map.get(r["value_class"], "#2563eb"),
                fill_opacity=0.95 if is_top else 0.75,
                tooltip=f"{'⭐ EN UYGUN: ' if is_top else ''}{r['parcel_id']} | {r.get('mahalle','')} | {r['fiyat_tl']/1e6:.2f}M TL | Fark: {r['diff_pct']:+.1f}%",
                popup=(
                    f"<b>{r['parcel_id']} ({r.get('mahalle','')})</b><br>"
                    f"İmar: {r['imar_durumu']} | Alan: {r['alan_m2']:,.0f} m²<br>"
                    f"Fiyat: {r['fiyat_tl']:,.0f} TL ({r['unit_tl_m2']:,.0f} TL/m²)<br>"
                    f"ML Tahmini: {r['pred_tl_m2']:,.0f} TL/m² ({r['diff_pct']:+.1f}%)"
                ),
            ).add_to(m_search)

        st_folium(m_search, height=440, use_container_width=True, returned_objects=[], key="search_map")

        disp_cols = [
            "parcel_id", "mahalle", "imar_durumu", "tapu_durumu", "alan_m2",
            "fiyat_tl", "unit_tl_m2", "pred_tl_m2", "price_index", "diff_pct", "value_class",
        ]
        disp_cols = [c for c in disp_cols if c in res.columns]
        st.dataframe(res[disp_cols], use_container_width=True, hide_index=True)

        d1, d2 = st.columns(2)
        d1.download_button(
            "⬇️ Arama Sonuçlarını İndir (CSV)",
            data=res[disp_cols + ["latitude", "longitude"]].to_csv(index=False).encode("utf-8-sig"),
            file_name="dosemealti_en_uygun_ilanlar.csv",
            mime="text/csv",
            use_container_width=True,
        )
        d2.download_button(
            "⬇️ Arama Sonuçlarını İndir (GeoJSON)",
            data=df_to_geojson_str(res[disp_cols + ["latitude", "longitude"]]).encode("utf-8"),
            file_name="dosemealti_en_uygun_ilanlar.geojson",
            mime="application/geo+json",
            use_container_width=True,
        )
    else:
        st.warning("Bu filtrelere uyan ilan bulunamadı. Bütçe veya alan aralığını genişletin.")


# ===========================================================================
# PAGE 4: SCENARIO SIMULATOR (EMSAL / NEW METRO / NEW PARK)
# ===========================================================================
elif page.startswith("4."):
    st.subheader("🧪 Planlama & Altyapı Senaryo Simülatörü")
    st.write(
        "İmar/Emsal değişikliklerinin veya yeni bir **Metro/Toplu Taşıma İstasyonu**, **Park**, **Okul** ya da **Hastane** "
        "yatırımının tahmin edilen arsa değerleri üzerindeki etkisini hem parsel hem de ilçe genelinde simüle edin."
    )

    tab_p, tab_s = st.tabs(["🏗️ Parsel İmar / Emsal Senaryosu", "🚇 İlçe Geneli Yeni Metro / Park Altyapı Senaryosu"])

    with tab_p:
        pid_sc = st.selectbox("Baz Alınacak Parsel", scored_df["parcel_id"].tolist(), key="sc_pid")
        base_row = scored_df[scored_df["parcel_id"] == pid_sc].iloc[0]

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            new_imar = st.selectbox("Yeni İmar Durumu", IMAR_OPTIONS, index=IMAR_OPTIONS.index(base_row["imar_durumu"]) if base_row["imar_durumu"] in IMAR_OPTIONS else 0)
        with sc2:
            base_kaks = float(base_row["kaks_emsal"]) if pd.notna(base_row["kaks_emsal"]) else 0.0
            new_kaks = st.number_input("Yeni Kaks / Emsal", min_value=0.0, max_value=5.0, value=max(base_kaks, 0.0), step=0.1)
        with sc3:
            base_gab = float(base_row["gabari_m"]) if pd.notna(base_row["gabari_m"]) else 0.0
            new_gab = st.number_input("Yeni Gabari (m)", min_value=0.0, max_value=60.0, value=max(base_gab, 0.0), step=0.5)
        with sc4:
            dist_factor_bus = st.slider("Yeni Metro/Durak Mesafesi (m)", 50, int(max(5000, base_row["dist_bus_stop_m"])), int(min(base_row["dist_bus_stop_m"], 5000)), step=50)
            dist_factor_park = st.slider("Yeni Park Mesafesi (m)", 50, int(max(5000, base_row["dist_park_m"])), int(min(base_row["dist_park_m"], 5000)), step=50)

        # Build modified row
        mod_row = base_row.copy()
        mod_row["imar_durumu"] = new_imar
        mod_row["kaks_emsal"] = new_kaks
        mod_row["gabari_m"] = new_gab
        mod_row["dist_bus_stop_m"] = min(float(base_row["dist_bus_stop_m"]), float(dist_factor_bus))
        mod_row["dist_park_m"] = min(float(base_row["dist_park_m"]), float(dist_factor_park))

        X_base = build_feature_matrix(pd.DataFrame([base_row]), st.session_state.model_features)
        X_mod = build_feature_matrix(pd.DataFrame([mod_row]), st.session_state.model_features)
        p_before = float(np.exp(st.session_state.active_model.predict(X_base)[0]))
        p_after = float(np.exp(st.session_state.active_model.predict(X_mod)[0]))
        delta_tl = p_after - p_before
        delta_pct = (p_after / p_before - 1.0) * 100.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Senaryo Öncesi Tahmin", f"{p_before:,.0f} TL/m²")
        m2.metric("Senaryo Sonrası Tahmin", f"{p_after:,.0f} TL/m²", f"{delta_tl:+,.0f} TL/m² ({delta_pct:+.2f}%)")
        m3.metric("Toplam Parsel Değer Değişimi", f"{delta_tl * float(base_row['alan_m2']):+,.0f} TL")

    with tab_s:
        st.write("Haritaya tıklayarak yeni bir altyapı noktası yerleştirin veya koordinat girin, ardından **Senaryoyu Çalıştır** butonuna basın.")
        inf_col1, inf_col2 = st.columns([1.2, 1.0])

        with inf_col1:
            infra_type = st.selectbox(
                "Eklenecek Altyapı Türü",
                [
                    ("Yeni Metro / Toplu Taşıma İstasyonu", "dist_bus_stop_m"),
                    ("Yeni Büyük Şehir Parkı", "dist_park_m"),
                    ("Yeni Okul Kampüsü", "dist_school_m"),
                    ("Yeni Hastane / Sağlık Merkezi", "dist_hospital_m"),
                    ("Emsal Artışı (İlçe Geneli Referans Parsel)", "emsal_only"),
                ],
                format_func=lambda x: x[0],
            )
            m_sc = make_base_map([37.04, 30.59], 11, basemap_mode, boundary_geojson)
            sc_click = st_folium(m_sc, height=380, use_container_width=True, returned_objects=["last_clicked"], key="infra_click_map")

        with inf_col2:
            c_lat = sc_click["last_clicked"]["lat"] if (sc_click and sc_click.get("last_clicked")) else 37.0500
            c_lon = sc_click["last_clicked"]["lng"] if (sc_click and sc_click.get("last_clicked")) else 30.5850
            in_lat = st.number_input("Yeni Altyapı Enlem (Lat)", value=float(c_lat), format="%.5f")
            in_lon = st.number_input("Yeni Altyapı Boylam (Lon)", value=float(c_lon), format="%.5f")
            sc_emsal = st.slider("Referans Parsel Emsal (KAKS)", 0.2, 2.5, float(grid_meta["reference_parcel"]["kaks_emsal"]), 0.1)
            run_sc = st.button("🚀 Mekânsal Senaryoyu Çalıştır", type="primary", use_container_width=True)

        if run_sc:
            with st.spinner("Senaryo yerel arka uçta hesaplanıyor..."):
                base_ref = grid_meta["reference_parcel"].copy()
                sc_ref = base_ref.copy()
                sc_ref["kaks_emsal"] = sc_emsal

                # Baseline surface on 180 m sub-grid (step=3) for fast interactive spatial delta
                pred_b, _, _, tf_sub = predict_grid_surface(
                    st.session_state.active_model, st.session_state.model_features, backend_grid, base_ref, step=3
                )
                infra_override = None
                if infra_type[1] != "emsal_only":
                    ix, iy = latlon_to_utm36n(in_lat, in_lon)
                    infra_override = (infra_type[1], float(ix), float(iy))

                pred_a, _, _, _ = predict_grid_surface(
                    st.session_state.active_model, st.session_state.model_features, backend_grid, sc_ref, step=3, infra_override=infra_override
                )

                delta_grid = pred_a - pred_b
                valid_d = delta_grid[np.isfinite(delta_grid)]
                max_gain = float(np.max(valid_d))
                mean_gain = float(np.mean(valid_d))
                affected_pct = float(np.mean(np.abs(valid_d) > 50.0) * 100.0)

                s1, s2, s3 = st.columns(3)
                s1.metric("Ortalama Değer Değişimi", f"{mean_gain:+,.0f} TL/m²")
                s2.metric("Maksimum Değer Artışı", f"{max_gain:+,.0f} TL/m²")
                s3.metric("Etkilenen Alan (>50 TL/m²)", f"%{affected_pct:.1f}")

                vmax_abs = max(float(np.percentile(np.abs(valid_d), 99)), 200.0)
                uri_delta = raster_to_wgs84_png_uri(
                    delta_grid, tf_sub, backend_grid["wgs84_bounds"], cmap_name="RdBu_r", vmin=-vmax_abs, vmax=vmax_abs, alpha=0.78
                )
                m_res = make_base_map([in_lat, in_lon], 11, basemap_mode, boundary_geojson)
                folium.raster_layers.ImageOverlay(image=uri_delta, bounds=backend_grid["wgs84_bounds"], name="Senaryo Farkı (TL/m²)").add_to(m_res)
                if infra_type[1] != "emsal_only":
                    folium.Marker([in_lat, in_lon], tooltip=infra_type[0], icon=folium.Icon(color="purple", icon="star")).add_to(m_res)
                add_colorbar_legend(m_res, f"Değer Değişimi Δ (TL/m²) — {infra_type[0]}", "RdBu_r", -vmax_abs, vmax_abs, "{:+,.0f}")
                st_folium(m_res, height=450, use_container_width=True, returned_objects=[], key="scenario_result_map")


# ===========================================================================
# PAGE 5: UPLOAD NEW DATA (CSV/GEOJSON) & RETRAIN MODEL LIVE
# ===========================================================================
elif page.startswith("5."):
    st.subheader("📤 Yeni Veri Yükleme, Doğrulama ve Modeli Yeniden Eğitme")
    st.write(
        "Şablona uygun **CSV** veya **GeoJSON** dosyası yükleyin. Yalnızca parsel konumu ve ilan bilgileri girilse bile "
        "tüm GEE uzaktan algılama ve OSM erişilebilirlik öznitelikleri **yerel arka uçtan otomatik hesaplanır** (sıfır harici API)."
    )

    # Downloadable templates
    template_df = pd.DataFrame(
        [
            {
                "parcel_id": "NEW_001",
                "ilan_tarihi": str(datetime.date.today()),
                "mahalle": "Yeşilbayır",
                "imar_durumu": "Konut",
                "tapu_durumu": "Müstakil Tapulu",
                "alan_m2": 500.0,
                "fiyat_tl": 7500000.0,
                "kaks_emsal": 0.6,
                "gabari_m": 9.5,
                "latitude": 37.0185,
                "longitude": 30.6085,
            },
            {
                "parcel_id": "NEW_002",
                "ilan_tarihi": str(datetime.date.today()),
                "mahalle": "Yeniköy",
                "imar_durumu": "Villa",
                "tapu_durumu": "Müstakil Tapulu",
                "alan_m2": 650.0,
                "fiyat_tl": 10400000.0,
                "kaks_emsal": 0.4,
                "gabari_m": 6.5,
                "latitude": 37.0320,
                "longitude": 30.5970,
            },
        ]
    )
    t1, t2 = st.columns(2)
    t1.download_button(
        "📄 Örnek Şablonu İndir (CSV)",
        data=template_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="dosemealti_yeni_veri_sablonu.csv",
        mime="text/csv",
        use_container_width=True,
    )
    t2.download_button(
        "📄 Örnek Şablonu İndir (GeoJSON)",
        data=df_to_geojson_str(template_df).encode("utf-8"),
        file_name="dosemealti_yeni_veri_sablonu.geojson",
        mime="application/geo+json",
        use_container_width=True,
    )

    uploaded = st.file_uploader("Yeni İlan Verisi Yükle (.csv veya .geojson)", type=["csv", "geojson", "json"])

    if uploaded is not None:
        errors = []
        new_df = None
        try:
            if uploaded.name.lower().endswith(".csv"):
                new_df = pd.read_csv(uploaded)
            else:
                gj = json.load(uploaded)
                if gj.get("type") != "FeatureCollection" or not isinstance(gj.get("features"), list):
                    errors.append("GeoJSON dosyası geçerli bir 'FeatureCollection' yapısında değil.")
                else:
                    recs = []
                    for i, feat in enumerate(gj["features"]):
                        geom = feat.get("geometry") or {}
                        props = dict(feat.get("properties") or {})
                        if geom.get("type") != "Point" or len(geom.get("coordinates", [])) < 2:
                            errors.append(f"Satır {i+1}: Yalnızca nokta (Point) geometrisi desteklenir.")
                            continue
                        props.setdefault("longitude", geom["coordinates"][0])
                        props.setdefault("latitude", geom["coordinates"][1])
                        recs.append(props)
                    new_df = pd.DataFrame(recs)
        except Exception as exc:
            errors.append(f"Dosya okuma hatası: {exc}")

        if new_df is not None and len(errors) == 0:
            required_cols = {"latitude", "longitude", "imar_durumu", "alan_m2"}
            missing = required_cols - set(new_df.columns)
            if missing:
                errors.append(f"Eksik zorunlu sütunlar: {sorted(missing)}")
            if "unit_tl_m2" not in new_df.columns and "fiyat_tl" not in new_df.columns:
                errors.append("Fiyat bilgisi eksik: 'fiyat_tl' veya 'unit_tl_m2' sütunlarından en az biri bulunmalıdır.")

        enriched_rows = []
        if new_df is not None and len(errors) == 0:
            for idx, r in new_df.iterrows():
                row_num = idx + 1
                try:
                    lat_v = float(r["latitude"])
                    lon_v = float(r["longitude"])
                    alan_v = float(r["alan_m2"])
                except (ValueError, TypeError):
                    errors.append(f"Satır {row_num}: 'latitude', 'longitude' ve 'alan_m2' sayısal olmalıdır.")
                    continue

                if not (-90 <= lat_v <= 90 and -180 <= lon_v <= 180):
                    errors.append(f"Satır {row_num}: Geçersiz koordinat ({lat_v}, {lon_v}).")
                    continue
                if alan_v <= 0:
                    errors.append(f"Satır {row_num}: 'alan_m2' pozitif olmalıdır.")
                    continue

                if "unit_tl_m2" in new_df.columns and pd.notna(r.get("unit_tl_m2")):
                    unit_v = float(r["unit_tl_m2"])
                    fiyat_v = float(r["fiyat_tl"]) if ("fiyat_tl" in new_df.columns and pd.notna(r.get("fiyat_tl"))) else unit_v * alan_v
                else:
                    try:
                        fiyat_v = float(r["fiyat_tl"])
                        unit_v = fiyat_v / alan_v
                    except (ValueError, TypeError):
                        errors.append(f"Satır {row_num}: Geçerli 'fiyat_tl' bulunamadı.")
                        continue

                if unit_v <= 0:
                    errors.append(f"Satır {row_num}: Birim fiyat pozitif olmalıdır.")
                    continue

                feats, (ux, uy), loc_err = sample_spatial_features(lat_v, lon_v, backend_grid)
                if loc_err:
                    errors.append(f"Satır {row_num} ({lat_v:.5f}, {lon_v:.5f}): {loc_err}")
                    continue

                rec = {
                    "parcel_id": str(r.get("parcel_id", f"NEW_{row_num:03d}")),
                    "ilan_tarihi": str(r.get("ilan_tarihi", datetime.date.today())),
                    "mahalle": str(r.get("mahalle", "Bilinmiyor")),
                    "imar_durumu": str(r["imar_durumu"]),
                    "tapu_durumu": str(r.get("tapu_durumu", "Müstakil Tapulu")),
                    "alan_m2": alan_v,
                    "fiyat_tl": fiyat_v,
                    "unit_tl_m2": round(unit_v, 2),
                    "kaks_emsal": float(r["kaks_emsal"]) if ("kaks_emsal" in new_df.columns and pd.notna(r.get("kaks_emsal"))) else 0.0,
                    "gabari_m": float(r["gabari_m"]) if ("gabari_m" in new_df.columns and pd.notna(r.get("gabari_m"))) else 0.0,
                    "kimden": str(r.get("kimden", "Kullanıcı Yüklemesi")),
                    "latitude": lat_v,
                    "longitude": lon_v,
                    "x": round(ux, 2),
                    "y": round(uy, 2),
                }
                # Allow uploaded spatial features if present, otherwise use locally extracted values
                for b_name, b_val in feats.items():
                    if b_name in new_df.columns and pd.notna(r.get(b_name)):
                        rec[b_name] = float(r[b_name])
                    else:
                        rec[b_name] = round(b_val, 5)
                enriched_rows.append(rec)

        if errors:
            st.error("Doğrulama Hataları Tespit Edildi:")
            for e_msg in errors[:15]:
                st.write(f"- {e_msg}")
        elif enriched_rows:
            valid_new_df = pd.DataFrame(enriched_rows)
            st.success(f"✅ Doğrulama başarılı! `{len(valid_new_df)}` yeni parsel yerel özniteliklerle zenginleştirildi.")
            st.dataframe(valid_new_df[["parcel_id", "mahalle", "imar_durumu", "alan_m2", "unit_tl_m2", "ndvi", "dist_road_m", "dist_centre_m"]], use_container_width=True, hide_index=True)

            if st.button("🔄 Modeli Yeni Verilerle Yeniden Eğit ve Haritaları Güncelle", type="primary"):
                with st.spinner("3 km mekânsal blok çapraz doğrulama ile model yeniden eğitiliyor ve haritalar güncelleniyor..."):
                    prev_metrics = st.session_state.current_metrics.copy()
                    prev_ver = st.session_state.model_version
                    combined_df = pd.concat([st.session_state.active_df, valid_new_df], ignore_index=True)

                    new_model, new_metrics = evaluate_spatial_cv(
                        combined_df, st.session_state.active_model, st.session_state.model_features
                    )
                    new_pred_grid, new_idx_grid, new_med, new_tf = predict_grid_surface(
                        new_model, st.session_state.model_features, backend_grid, grid_meta["reference_parcel"], step=2
                    )

                    ver_num = len(st.session_state.retrain_history) + 1
                    new_ver = f"v1.{ver_num}"
                    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

                    st.session_state.active_model = new_model
                    st.session_state.active_df = combined_df
                    st.session_state.active_pred_grid = new_pred_grid
                    st.session_state.active_idx_grid = new_idx_grid
                    st.session_state.active_grid_transform = new_tf
                    st.session_state.active_median = new_med
                    st.session_state.model_version = new_ver
                    st.session_state.model_date = now_str
                    st.session_state.current_metrics = new_metrics
                    st.session_state.retrain_history.append(
                        {
                            "version": new_ver,
                            "date": now_str,
                            "added_rows": len(valid_new_df),
                            "before": prev_metrics,
                            "after": new_metrics,
                            "prev_version": prev_ver,
                        }
                    )
                st.success(f"🎉 Model **{new_ver}** ({now_str}) başarıyla eğitildi! Tüm haritalar ve fiyat endeksi güncellendi.")

    if st.session_state.retrain_history:
        last = st.session_state.retrain_history[-1]
        st.markdown(f"#### 📈 Güncelleme Öncesi ve Sonrası Model Doğruluğu ({last['prev_version']} → {last['version']} | {last['date']})")
        comp_tbl = pd.DataFrame(
            [
                {"Durum": f"Önce ({last['prev_version']})", **last["before"]},
                {"Durum": f"Sonra ({last['version']})", **last["after"]},
            ]
        )
        st.dataframe(comp_tbl, use_container_width=True, hide_index=True)

        if st.button("↩️ Başlangıç Modeline (v1.0) Sıfırla"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()


# ===========================================================================
# PAGE 6: MODEL PERFORMANCE & SYSTEM ARCHITECTURE
# ===========================================================================
else:
    st.subheader("📊 Makine Öğrenmesi Model Karşılaştırması & Sistem Mimarisi")

    st.markdown("#### 1. 3 km Mekânsal Blok Çapraz Doğrulama Sonuçları")
    st.dataframe(model_comp, use_container_width=True, hide_index=True)

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.markdown("#### 2. Aktif Model Öznitelik Önem Sıralaması (Top 12)")
        if hasattr(st.session_state.active_model, "feature_importances_"):
            imp = pd.Series(
                st.session_state.active_model.feature_importances_,
                index=st.session_state.model_features,
            ).sort_values(ascending=True).tail(12)
            fig, ax = plt.subplots(figsize=(6.5, 4.2))
            imp.plot(kind="barh", ax=ax, color="#1d4ed8")
            ax.set_xlabel("Önem Skoru (Gini Importance)")
            ax.set_title(f"{st.session_state.model_name} ({st.session_state.model_version})")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with c_right:
        st.markdown("#### 3. Bağımsız Arka Uç & Veri Özeti")
        st.json(
            {
                "Proje": PROJECT_TITLE,
                "Danisman": ADVISOR_TEXT,
                "Ogrenciler": ["Ayyoub Elfetouaki (2210205553)", "Yassine El Hamydy (2210205585)"],
                "Aktif_Model": st.session_state.model_name,
                "Model_Surumu": st.session_state.model_version,
                "Guncelleme_Tarihi": st.session_state.model_date,
                "Toplam_Parsel": len(st.session_state.active_df),
                "Calisma_Alani_Medyan_TL_m2": round(st.session_state.active_median, 2),
                "Harici_API_Cagrisi": "Yok (Tamamen Yerel Arka Uç — web_backend_grid.npz)",
                "CRS": "EPSG:32636 (WGS 84 / UTM Zone 36N)",
            }
        )
