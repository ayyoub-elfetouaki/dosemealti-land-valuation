"""
Resilient OpenStreetMap proximity extractor for Colab / local Python.
- Sanity-checks value_points_gee.csv row count before querying Overpass
- Rotates across active Overpass mirrors automatically on 429/502/503/504/timeout
- Rejects silent Overpass HTTP 200 truncation ("remark")
- Caches each completed layer to osm_{name}.geojson so re-runs resume instantly
- Never crashes on optional layers (e.g., d650)
"""

import os
import time
import requests
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString, Polygon

FORCE_REFRESH = False  # Set True to re-download existing osm_*.geojson files

MIRRORS = [
    'https://overpass-api.de/api/interpreter',
    'https://maps.mail.ru/osm/tools/overpass/api/interpreter',
    'https://overpass.private.coffee/api/interpreter',
    'https://lz4.overpass-api.de/api/interpreter',
]

d = pd.read_csv('value_points_gee.csv', dtype={'ilan_no': str})
assert len(d) >= 50, (
    f"value_points_gee.csv only has {len(d)} row(s)! "
    "Re-run the updated prepare_data.py first so all 300 points merge properly."
)

pts = gpd.GeoDataFrame(d, geometry=gpd.points_from_xy(d.x, d.y), crs=32636)

pad = 0.03
bbox = f'{d.latitude.min()-pad:.5f},{d.longitude.min()-pad:.5f},{d.latitude.max()+pad:.5f},{d.longitude.max()+pad:.5f}'
print(f"Loaded {len(d)} points | Using bbox (south,west,north,east): {bbox}")

CORE_LAYERS = {
    'road':     ['way["highway"~"^(motorway|trunk|primary|secondary)$"]'],
    'bus_stop': ['node["highway"="bus_stop"]'],
    'school':   ['nwr["amenity"="school"]'],
    'hospital': ['nwr["amenity"~"^(hospital|clinic)$"]'],
    'park':     ['nwr["leisure"="park"]'],
    'water':    ['way["waterway"~"^(river|stream|canal)$"]',
                 'way["natural"="water"]',
                 'relation["natural"="water"]'],
}

OPTIONAL_LAYERS = {
    'd650': ['way["highway"]["ref"~"D.?650"]'],
}

POLYGON_LAYERS = {'school', 'hospital', 'park', 'water'}


def download(filters, name):
    q = '[out:json][timeout:120];(' + ''.join(f'{f}({bbox});' for f in filters) + ');out geom;'
    last_err = None
    for round_idx in range(3):
        for url in MIRRORS:
            host = url.split('/')[2]
            try:
                r = requests.post(
                    url,
                    data={'data': q},
                    headers={'User-Agent': 'bsm419-dosemealti-gis-project'},
                    timeout=140,
                )
                if r.ok:
                    data = r.json()
                    remark = str(data.get('remark', ''))
                    if 'error' in remark.lower() or 'timed out' in remark.lower():
                        print(f"  [{name}] {host} returned partial/timeout remark: {remark}")
                        last_err = RuntimeError(remark)
                        continue
                    return data.get('elements', [])
                print(f"  [{name}] {host} HTTP {r.status_code}, trying next mirror...")
                last_err = requests.HTTPError(f"HTTP {r.status_code} from {host}")
            except Exception as e:
                print(f"  [{name}] {host} error ({type(e).__name__}), trying next mirror...")
                last_err = e
            time.sleep(3)
        if round_idx < 2:
            print(f"  [{name}] All mirrors busy, waiting 25s before retry round {round_idx + 2}...")
            time.sleep(25)
    raise RuntimeError(f"All Overpass mirrors failed for '{name}': {last_err}")


def shapes(e, allow_polygon=False):
    if e['type'] == 'node':
        return [Point(e['lon'], e['lat'])]
    parts = [e] if e['type'] == 'way' else e.get('members', [])
    out = []
    for p in parts:
        c = [(n['lon'], n['lat']) for n in p.get('geometry', []) if n]
        if len(c) < 2:
            continue
        if allow_polygon and len(c) >= 4 and c[0] == c[-1]:
            poly = Polygon(c)
            if poly.is_valid and not poly.is_empty:
                out.append(poly)
                continue
        out.append(LineString(c))
    return out


def process_layer(name, filters, required=True):
    cache_file = f'osm_{name}.geojson'
    if os.path.exists(cache_file) and not FORCE_REFRESH:
        layer_wgs84 = gpd.read_file(cache_file)
        if layer_wgs84.crs is None:
            layer_wgs84 = layer_wgs84.set_crs(4326)
        elif layer_wgs84.crs.to_epsg() != 4326:
            layer_wgs84 = layer_wgs84.to_crs(4326)
        source_tag = 'cached'
    else:
        try:
            elements = download(filters, name)
        except Exception as e:
            if required:
                raise
            print(f"  SKIP optional layer '{name}' ({e})")
            return
        geoms = [g for e in elements for g in shapes(e, allow_polygon=(name in POLYGON_LAYERS))]
        if not geoms:
            if required:
                raise RuntimeError(f'No OSM data returned for required layer: {name}')
            print(f"  SKIP optional layer '{name}' (0 features returned)")
            return
        layer_wgs84 = gpd.GeoDataFrame(geometry=geoms, crs=4326)
        layer_wgs84.to_file(cache_file, driver='GeoJSON')
        source_tag = 'fresh'
        time.sleep(4)

    layer_utm = layer_wgs84.to_crs(32636)
    near = layer_utm.sindex.nearest(pts.geometry, return_all=False, return_distance=True)
    pts[f'dist_{name}_m'] = near[1].round(1)
    print(f"  {name:10s}: {len(layer_wgs84):5d} features ({source_tag}) | median dist = {pts[f'dist_{name}_m'].median():,.0f} m")


for name, filters in CORE_LAYERS.items():
    process_layer(name, filters, required=True)

for name, filters in OPTIONAL_LAYERS.items():
    process_layer(name, filters, required=False)

# Distance to Antalya city centre (Kaleici / Saat Kulesi area)
centre = gpd.GeoSeries([Point(30.7056, 36.8875)], crs=4326).to_crs(32636).iloc[0]
pts['dist_centre_m'] = pts.distance(centre).round(1)

pts.drop(columns='geometry').to_csv('regression_dataset.csv', index=False, encoding='utf-8')
pts.to_file('value_points.gpkg', driver='GPKG')

print("\nSaved regression_dataset.csv & value_points.gpkg:", pts.shape)
print(pts.filter(like='dist_').describe().round(0))
