"""
Global Moran's I and Local Indicators of Spatial Association (LISA)
for Dosemealti land prices (and optionally ML model residuals).

Input:  value_points.gpkg (and optionally oof_predictions.csv after train_models.py)
Output: lisa_map.png, value_points_lisa.gpkg
"""

from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from libpysal.weights import KNN
from esda.moran import Moran, Moran_Local

g = gpd.read_file('value_points.gpkg')
w = KNN.from_dataframe(g, k=8)
w.transform = 'r'

np.random.seed(42)
print("=== Global Moran's I (k=8 KNN, 999 permutations) ===")
for name, y in [('unit_tl_m2', g['unit_tl_m2']), ('log(unit_tl_m2)', np.log(g['unit_tl_m2']))]:
    m = Moran(y, w, permutations=999)
    print(f"  {name:18s}: I = {m.I:.3f} | p = {m.p_sim:.3f} | z = {m.z_sim:.2f}")

# Local Moran's I (LISA) on log unit price
lisa = Moran_Local(np.log(g['unit_tl_m2']), w, permutations=999, seed=42)
labels = {1: 'High-High', 2: 'Low-High', 3: 'Low-Low', 4: 'High-Low'}
g['lisa'] = [labels[q] if p < 0.05 else 'Not significant' for q, p in zip(lisa.q, lisa.p_sim)]
g['lisa_I'] = np.round(lisa.Is, 4)
g['lisa_p'] = np.round(lisa.p_sim, 4)

print("\n=== LISA Cluster Counts (p < 0.05) ===")
print(g['lisa'].value_counts().to_string())

# Save GeoPackage for QGIS overlay over OpenStreetMap
g.to_file('value_points_lisa.gpkg', driver='GPKG')
print("\nSaved value_points_lisa.gpkg for QGIS styling.")

# Plot LISA map
colors = {
    'Not significant': '#cccccc',
    'High-High':       '#d7191c',
    'Low-Low':         '#2c7bb6',
    'Low-High':        '#abd9e9',
    'High-Low':        '#fdae61',
}
fig, ax = plt.subplots(figsize=(8, 9))
for k, c in colors.items():
    s = g[g['lisa'] == k]
    if len(s):
        s.plot(ax=ax, color=c, markersize=24, edgecolor='#333333', linewidth=0.3, label=f'{k} ({len(s)})')

ax.legend(frameon=True)
ax.set_title('LISA Clusters — log(TL/m²), k=8, p<0.05')
ax.set_aspect('equal')
ax.set_xlabel('Easting (m, UTM 36N)')
ax.set_ylabel('Northing (m)')
plt.tight_layout()
plt.savefig('lisa_map.png', dpi=200)
print("Saved lisa_map.png")

# Bonus check: if train_models.py has already run, test Moran's I on model residuals
oof_path = Path('oof_predictions.csv')
if oof_path.exists():
    oof = pd.read_csv(oof_path, dtype={'ilan_no': str})
    g['ilan_no'] = g['ilan_no'].astype(str).str.replace(r'\.0$', '', regex=True)
    oof['ilan_no'] = oof['ilan_no'].astype(str).str.replace(r'\.0$', '', regex=True)
    gm = g.merge(oof[['ilan_no', 'log_residual', 'residual_tl_m2']], on='ilan_no', how='inner')
    if len(gm) == len(g):
        m_res = Moran(gm['log_residual'], w, permutations=999)
        print(f"\n=== Model Residual Moran's I (log residual) ===")
        print(f"  log_residual      : I = {m_res.I:.3f} | p = {m_res.p_sim:.3f} | z = {m_res.z_sim:.2f}")
