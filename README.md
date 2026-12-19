# Döşemealtı Land Valuation Decision Support System (BSM419 / CME434)

A GIS- and Machine Learning-based land valuation web application for **Döşemealtı, Antalya, Türkiye**, developed for the **BSM419 / CME434 Geographic Information Systems** course at **Karabük University**.

- **Course:** BSM419 / CME434 Coğrafi Bilgi Sistemleri (Department of Computer Engineering, Karabük University)
- **Advisor:** Dr. Öğr. Üyesi Sohaib K. M. Abujayyab
- **Team Members:**
  - Ayyoub Elfetouaki — `2210205553`
  - Yassine El Hamydy — `2110205585`
- **Projected CRS:** WGS 84 / UTM Zone 36N (`EPSG:32636`)
- **Dataset:** 300 sanitized land parcels (`regression_dataset_public.csv`) with 10 Google Earth Engine remote sensing bands and 8 OpenStreetMap proximity layers
- **Website:** `https://dosemealti-land-valuation.streamlit.app/`
- **Zenodo:** [![DOI](https://zenodo.org/badge/github/1502105863.svg)](https://doi.org/10.5281/zenodo.25402052)
---

## 1. System Architecture

This project runs on a **100% local, zero-API backend**:
- All remote sensing bands (Sentinel-2 SR indices, VIIRS nighttime lights, SRTM DEM/slope, ESA WorldCover, Dynamic World built-up change) and OpenStreetMap distances are precomputed onto a **30 m grid** and packaged into a lightweight pure-NumPy archive (`data/web_backend_grid.npz`, 12.16 MB).
- No Google Earth Engine, Google Maps, or GDAL/Rasterio runtime dependencies are required on the web server—making the app fast, reproducible, and compatible with both Windows 11 and **Streamlit Community Cloud**.
- Raw listing identifiers (`ilan_no`, `url`, collector metadata) are stripped from the public repository and replaced with anonymized IDs (`P001`–`P300`).

---

## 2. Model Performance (3 km Spatial Block Cross-Validation)

Models were evaluated using nested **5-fold spatial block CV** (3 km × 3 km UTM blocks) on `log(unit_tl_m2)`:

| Model | $R^2$ | RMSE ($\text{TL/m}^2$) | MAE ($\text{TL/m}^2$) | $R^2_{\log}$ | Median APE (%) | Within ±15% (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Selected)** | **0.723** | **4,264.09** | **2,474.23** | **0.831** | **21.70** | **38.00** |
| XGBoost | 0.676 | 4,612.52 | 2,795.80 | 0.817 | 23.07 | 33.67 |
| LightGBM | 0.673 | 4,638.06 | 2,763.36 | 0.813 | 23.84 | 30.67 |
| Ridge (Baseline) | 0.650 | 4,794.39 | 2,906.21 | 0.803 | 25.42 | 30.67 |

---

## 3. Repository Structure

```text
dosemealti-land-valuation/
├── app.py                        # Streamlit + Folium Web GIS Decision Support System
├── requirements.txt              # Pure-Python dependencies (zero rasterio/GDAL)
├── README.md                     # Project documentation
├── data_dictionary.md            # Feature units, sources, dates, and resolutions
├── gee_features.js               # Google Earth Engine extraction script
├── prepare_data.py               # Data cleaning and coordinate projection
├── osm_features.py               # Resilient Overpass OSM proximity extractor
├── morans_lisa.py                # Spatial autocorrelation (Moran's I / LISA)
├── train_models.py               # Nested 3 km spatial CV training & SHAP explainability
├── build_ml_grid_and_docs.py     # 30 m prediction surface, Price Index & web grid builder
├── data/                         # Sanitized local backend artifacts
│   ├── best_model.joblib
│   ├── grid_metadata.json
│   ├── model_comparison.csv
│   ├── regression_dataset_public.csv
│   ├── study_boundary_wgs84.geojson
│   └── web_backend_grid.npz
└── figures/                      # Report maps & explainability plots
```

---

## 4. Web GIS Features (`app.py`)

1. **Interactive Map & Land Price Index:** Click-to-value lookup, neighborhood summary, and Land Price Index ($\text{Study Area Median} = 100 = 5,205\text{ TL/m}^2$).
2. **Fair Price Checker:** Evaluates asking prices against model predictions with configurable tolerance (default ±15%: *Ucuz / Makul / Pahalı*).
3. **Search & Best-Value Finder:** Filters by budget, area, zoning (`imar_durumu`), and value class, ranking the highest-discount parcels first.
4. **Scenario Simulator:** Simulates parcel-level zoning/FAR (*emsal*) changes and district-wide new metro/park/school/hospital infrastructure impacts.
5. **Upload & Live Retraining:** Validates uploaded CSV/GeoJSON files, enriches coordinates from the local backend grid, retrains with spatial CV, and displays before/after accuracy metrics.
6. **Offline Basemap Mode:** Full functionality with external map tiles disabled.

---

## 5. Run Locally

```bash
git clone https://github.com/ayyoub-elfetouaki/dosemealti-land-valuation.git
cd dosemealti-land-valuation
python -m venv .venv
.venv\Scripts\activate      # Windows (use `source .venv/bin/activate` on macOS/Linux)
pip install -r requirements.txt
streamlit run app.py
```

---

## 6. Disclaimer

*All land value estimates and price indices produced by this application are indicative outputs for academic and decision-support purposes only. They do not constitute an official licensed real estate appraisal.*
