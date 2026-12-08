/**** OPTIONS ****************************************************************/

var VARIABLE = 'pr';                      // station-wise precipitation (15 tasks)
// var VARIABLE = 'tavg';                 // subbasin-wise mean temperature (15 tasks)

var SCENARIOS = ['historical', 'ssp245', 'ssp585'];
// var SCENARIOS = ['historical'];

// Periods [start, end) per scenario
var PERIODS = {
  historical: ['1984-01-01', '2015-01-01'],
  ssp245:     ['2015-01-01', '2100-01-01'],
  ssp585:     ['2015-01-01', '2100-01-01']
};

// Precipitation: top-5 GCMs (Results/02_gcm_ranking/Top5_GCMs_and_Weights.csv)
var PR_MODELS = ['BCC-CSM2-MR', 'MIROC-ES2L', 'CanESM5', 'GISS-E2-1-G', 'MIROC6'];

// Mean temperature: the same 5 GCMs as precipitation, so each HEC-HMS run is driven
// by rainfall and temperature from one consistent GCM simulation
var TAVG_MODELS = PR_MODELS;
// All models (e.g. with SCENARIOS = ['historical'] to rank GCMs on Tavg against CPC)
// var TAVG_MODELS = [
//   'ACCESS-CM2','ACCESS-ESM1-5','BCC-CSM2-MR','CESM2','CESM2-WACCM',
//   'CMCC-CM2-SR5','CMCC-ESM2','CNRM-CM6-1','CNRM-ESM2-1','CanESM5',
//   'EC-Earth3','EC-Earth3-Veg-LR','FGOALS-g3','GFDL-CM4','GFDL-ESM4',
//   'GISS-E2-1-G','HadGEM3-GC31-LL','HadGEM3-GC31-MM','IITM-ESM',
//   'INM-CM4-8','INM-CM5-0','IPSL-CM6A-LR','KACE-1-0-G','KIOST-ESM',
//   'MIROC-ES2L','MIROC6','MPI-ESM1-2-HR','MPI-ESM1-2-LR','MRI-ESM2-0',
//   'NESM3','NorESM2-LM','NorESM2-MM','TaiESM1','UKESM1-0-LL'
// ];

// Subbasin polygons (12 features, attribute 'name')
var SUBBASINS  = ee.FeatureCollection('projects/skilled-keyword-461814-c1/assets/Tlawng_Subbasin');
var NAME_FIELD = 'name';

// Rain gauges
var STATIONS = [
  {name: 'Aizawl',         lat: 23.72963, lon: 92.71692},
  {name: 'Sialsuk',        lat: 23.39851, lon: 92.74931},
  {name: 'Neihbawi',       lat: 23.83338, lon: 92.74357},
  {name: 'Kolasib',        lat: 24.22473, lon: 92.67724},
  {name: 'Thingdawl',      lat: 23.63461, lon: 92.72200},
  {name: 'Lunglei',        lat: 22.89051, lon: 92.74385},
  {name: 'Hnahthial',      lat: 22.96554, lon: 92.92777},
  {name: 'Haulawng',       lat: 23.05182, lon: 92.77177},
  {name: 'Mamit',          lat: 23.91605, lon: 92.48445},
  {name: 'kawrtethawveng', lat: 23.87045, lon: 92.37453},
  {name: 'Zawlnuam',       lat: 24.13378, lon: 92.33922},
  {name: 'Serchhip',       lat: 23.34311, lon: 92.85069}
];

var NODATA = -9999;
var SCALE  = 1000;                  // m, averaging resolution for subbasin means

/**** FUNCTIONS **************************************************************/

var stationFC = ee.FeatureCollection(STATIONS.map(function (s) {
  return ee.Feature(ee.Geometry.Point([s.lon, s.lat]), {name: s.name});
}));
var stationNames = STATIONS.map(function (s) { return s.name; });

function gddp(model, scenario) {
  return ee.ImageCollection('NASA/GDDP-CMIP6')
    .filter(ee.Filter.eq('model', model))
    .filter(ee.Filter.eq('scenario', scenario));
}

// Daily precipitation (mm/day) or mean temperature (°C)
function prepare(col) {
  return col.map(function (img) {
    var out = (VARIABLE === 'pr')
      ? img.select('pr').multiply(86400).rename('value')                                   // kg m-2 s-1 -> mm/day
      : img.select('tasmin').add(img.select('tasmax')).divide(2).subtract(273.15).rename('value');   // K -> °C
    return out.copyProperties(img, ['system:time_start']);
  });
}

// Daily table: Date + one column per feature (gauge value or subbasin mean).
// Subbasins are smaller than some 0.25° cells, so subbasin means are taken at SCALE (1 km):
// each subbasin gets the cells covering it, weighted by area. Missing values -> NODATA.
function dailyTable(col, features, reducer, outName) {
  return col.map(function (img) {
    var fc = (VARIABLE === 'pr')
      ? img.reduceRegions({collection: features, reducer: reducer})
      : img.reduceRegions({collection: features, reducer: reducer, scale: SCALE});
    var vals = fc.map(function (f) {
      var v = f.get(outName);
      return f.set('value', ee.Algorithms.If(ee.Algorithms.IsEqual(v, null), NODATA, v));
    });
    var dict = ee.Dictionary.fromLists(vals.aggregate_array('name'), vals.aggregate_array('value'));
    return ee.Feature(null, dict).set('Date', img.date().format('YYYY-MM-dd'));
  });
}

function exportCSV(fc, name, folder, columns) {
  Export.table.toDrive({
    collection: fc,
    description: name.replace(/[^A-Za-z0-9_-]/g, '_'),
    folder: folder,
    fileNamePrefix: name,
    fileFormat: 'CSV',
    selectors: columns
  });
}

/**** RUN ********************************************************************/

var MODELS   = (VARIABLE === 'pr') ? PR_MODELS : TAVG_MODELS;
var NEEDED   = (VARIABLE === 'pr') ? ['pr'] : ['tasmin', 'tasmax'];
var FOLDER   = (VARIABLE === 'pr') ? 'HECHMS_PR_Station' : 'HECHMS_TAVG_Subbasin';
var FEATURES = (VARIABLE === 'pr') ? stationFC
                                   : SUBBASINS.map(function (f) { return f.set('name', f.get(NAME_FIELD)); });

var combos = [];
MODELS.forEach(function (m) {
  SCENARIOS.forEach(function (s) { combos.push({model: m, scenario: s}); });
});

// Feature names + availability (first day only) in one request
var check = ee.Dictionary({
  names: (VARIABLE === 'pr') ? ee.List(stationNames) : SUBBASINS.aggregate_array(NAME_FIELD),
  bands: ee.List(combos.map(function (c) {
    var d0 = ee.Date(PERIODS[c.scenario][0]);
    var col = gddp(c.model, c.scenario).filterDate(d0, d0.advance(1, 'day'));
    return ee.Algorithms.If(col.size().gt(0), col.first().bandNames(), ee.List([]));
  }))
});

if (VARIABLE === 'tavg') {
  Map.centerObject(SUBBASINS, 9);
  Map.addLayer(SUBBASINS, {color: 'red'}, 'Subbasins');
} else {
  Map.centerObject(stationFC, 9);
  Map.addLayer(stationFC, {color: 'blue'}, 'Rain gauges');
}
print('Checking ' + combos.length + ' model–scenario combinations for ' + VARIABLE + ' ...');

check.evaluate(function (info) {
  var columns = ['Date'].concat(info.names);
  var reducer = (VARIABLE === 'pr') ? ee.Reducer.first() : ee.Reducer.mean();
  var outName = (VARIABLE === 'pr') ? 'first' : 'mean';
  var prefix  = (VARIABLE === 'pr') ? 'Station_PR_' : 'Subbasin_TAVG_';
  var n = 0;
  var skipped = [];
  print('Columns (' + info.names.length + '):', info.names);

  combos.forEach(function (c, k) {
    var ok = NEEDED.every(function (b) { return info.bands[k].indexOf(b) >= 0; });
    if (!ok) {
      skipped.push(c.model + ' ' + c.scenario);
      return;
    }
    var p = PERIODS[c.scenario];
    var col = prepare(gddp(c.model, c.scenario).filterDate(p[0], p[1]));
    var tag = c.scenario + '_' + c.model + '_' + p[0].slice(0, 4) + '_' + (Number(p[1].slice(0, 4)) - 1);
    exportCSV(dailyTable(col, FEATURES, reducer, outName), prefix + tag, FOLDER, columns);
    n += 1;
  });

  print(n + ' export tasks created – start them in the Tasks tab');
  print('Not available (skipped):', skipped.length ? skipped : 'none');
});
