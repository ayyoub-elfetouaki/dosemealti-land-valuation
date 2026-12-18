// 1) Upload value_points.csv as a GEE Table Asset (Latitude: latitude, Longitude: longitude).
// 2) Replace YOUR_CLOUD_PROJECT_ID below with your Google Cloud Project ID:
var points = ee.FeatureCollection('projects/YOUR_CLOUD_PROJECT_ID/assets/value_points');

var area = points.geometry().convexHull().buffer(1000);
var exportRegion = area.bounds();
Map.centerObject(area, 11);

// Sentinel-2 Surface Reflectance (Sep-Dec 2026)
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(area)
  .filterDate('2026-09-01', '2026-12-13');
print('Sentinel-2 scenes found:', s2.size());

// Clear-sky RGB composite for one reference day (report the printed date)
var best = ee.Image(s2.sort('CLOUDY_PIXEL_PERCENTAGE').first());
var day = best.date().format('YYYY-MM-dd');
print('RGB reference image date:', day);
var rgb = s2.filterDate(
    best.date().update({hour: 0, minute: 0, second: 0}),
    best.date().update({hour: 23, minute: 59, second: 59})
  )
  .mosaic()
  .clip(exportRegion);
Map.addLayer(rgb, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'RGB');

// Cloud/shadow-masked seasonal median indices
var clean = s2.map(function (img) {
  var scl = img.select('SCL');
  // Mask cloud shadow (3), medium/high cloud (8, 9), cirrus (10), snow/ice (11)
  var ok = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  return img.updateMask(ok);
}).median();

var ndvi  = clean.normalizedDifference(['B8', 'B4']).rename('ndvi');
var ndbi  = clean.normalizedDifference(['B11', 'B8']).rename('ndbi');
var mndwi = clean.normalizedDifference(['B3', 'B11']).rename('mndwi');

// VIIRS Nighttime Lights (12-month median)
var nightCol = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate('2025-10-01', '2026-10-01')
  .select('avg_rad');
print('VIIRS monthly scenes found:', nightCol.size());
var night = nightCol.median().rename('night_light');

// Elevation & Slope kept at native 30 m (NOT blurred by 250 m focal mean)
var srtm  = ee.Image('USGS/SRTMGL1_003');
var elev  = srtm.rename('elevation');
var slope = ee.Terrain.slope(srtm).rename('slope');

// ESA WorldCover (2021) land-cover binary indicators
var lc    = ee.ImageCollection('ESA/WorldCover/v200').first();
var built = lc.eq(50).rename('built_share');
var tree  = lc.eq(10).rename('tree_share');
var crop  = lc.eq(40).rename('crop_share');

// Dynamic World built-up expansion (2020 -> 2026)
function dw(start, end) {
  return ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterBounds(area)
    .filterDate(start, end)
    .select('built')
    .mean();
}
var change = dw('2026-05-01', '2026-10-01')
  .subtract(dw('2020-05-01', '2020-10-01'))
  .rename('built_change');

// 250 m neighborhood average for spectral indices, NTL, and land-cover shares
var neighborhoodLayers = ee.Image.cat([ndvi, ndbi, mndwi, night, built, tree, crop, change])
  .toFloat()
  .focalMean(250, 'circle', 'meters');

// Combine with native 30 m terrain layers
var stack = neighborhoodLayers
  .addBands(elev.toFloat())
  .addBands(slope.toFloat())
  .select(['ndvi', 'ndbi', 'mndwi', 'night_light', 'elevation', 'slope',
           'built_share', 'tree_share', 'crop_share', 'built_change']);

Map.addLayer(points, {color: 'red'}, '300 Land Parcels');

// Sample all 10 bands at parcel coordinates
var table = stack.reduceRegions({
  collection: points,
  reducer: ee.Reducer.first(),
  scale: 30,
  crs: 'EPSG:32636'
});

Export.table.toDrive({
  collection: table,
  description: 'gee_features',
  fileFormat: 'CSV',
  selectors: ['ilan_no', 'ndvi', 'ndbi', 'mndwi', 'night_light', 'elevation', 'slope',
              'built_share', 'tree_share', 'crop_share', 'built_change']
});

// Export clean rectangular rasters for QGIS & web app
Export.image.toDrive({
  image: stack.clip(exportRegion),
  description: 'feature_stack',
  region: exportRegion,
  scale: 30,
  crs: 'EPSG:32636',
  maxPixels: 1e9
});

Export.image.toDrive({
  image: rgb.select(['B4', 'B3', 'B2']),
  description: 'sentinel2_rgb',
  region: exportRegion,
  scale: 10,
  crs: 'EPSG:32636',
  maxPixels: 1e9
});
