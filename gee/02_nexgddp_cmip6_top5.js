/**** OPTIONS ****************************************************************/

// 'areal'   -> area-weighted catchment mean (GRU input)
// 'station' -> grid-cell value at each rain gauge (HEC-HMS input)
var MODE = 'areal';
// var MODE = 'station';

// 'historical' (1950–2014), 'ssp126', 'ssp245', 'ssp370', 'ssp585' (2015–2100)
var SCENARIOS = ['ssp245', 'ssp585'];
// var SCENARIOS = ['historical', 'ssp245', 'ssp585'];   // station-wise pr for HEC-HMS

// Periods [start, end) per scenario
var PERIODS = {
  historical: ['1984-01-01', '2015-01-01'],
  ssp126:     ['2015-01-01', '2100-01-01'],
  ssp245:     ['2015-01-01', '2100-01-01'],
  ssp370:     ['2015-01-01', '2100-01-01'],
  ssp585:     ['2015-01-01', '2100-01-01']
};

// Top-5 GCMs per variable (Results/02_gcm_ranking/Top5_GCMs_and_Weights.csv)
var TOP5 = {
  pr:     ['BCC-CSM2-MR', 'MIROC-ES2L', 'CanESM5', 'GISS-E2-1-G', 'MIROC6'],
  tasmin: ['KACE-1-0-G', 'KIOST-ESM', 'HadGEM3-GC31-MM', 'UKESM1-0-LL', 'FGOALS-g3'],
  tasmax: ['GISS-E2-1-G', 'FGOALS-g3', 'INM-CM5-0', 'GFDL-CM4', 'NorESM2-LM'],
  rsds:   ['MPI-ESM1-2-LR', 'NESM3', 'MRI-ESM2-0', 'GISS-E2-1-G', 'ACCESS-ESM1-5']
};

// Variables to export (station mode: pr only – no station obs for T and rsds)
var VARIABLES = ['pr', 'tasmin', 'tasmax', 'rsds'];
// var VARIABLES = ['pr'];

var CATCHMENT = ee.FeatureCollection('users/sagarbd33/Tlawng_Catchmnet').geometry();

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

var FOLDER = 'NEXGDDP_CMIP6_top5_' + MODE;
var NODATA = -9999;

// value = raw * mul + add
var UNITS = {
  pr:     {mul: 86400, add: 0},        // kg m-2 s-1 -> mm/day
  tasmax: {mul: 1,     add: -273.15},  // K -> °C
  tasmin: {mul: 1,     add: -273.15},  // K -> °C
  rsds:   {mul: 0.024, add: 0}         // W m-2 -> kWh m-2 day-1
};

/**** FUNCTIONS **************************************************************/

var stationFC = ee.FeatureCollection(STATIONS.map(function (s) {
  return ee.Feature(ee.Geometry.Point([s.lon, s.lat]), {name: s.name});
}));
var stationNames = STATIONS.map(function (s) { return s.name; });

// model -> variables it was selected for
var MODEL_VARS = {};
VARIABLES.forEach(function (v) {
  TOP5[v].forEach(function (m) {
    if (!MODEL_VARS[m]) { MODEL_VARS[m] = []; }
    MODEL_VARS[m].push(v);
  });
});

function rawCollection(model, scenario) {
  return ee.ImageCollection('NASA/GDDP-CMIP6')
    .filter(ee.Filter.eq('model', model))
    .filter(ee.Filter.eq('scenario', scenario));
}

function loadCollection(model, scenario, variables) {
  var p = PERIODS[scenario];
  return rawCollection(model, scenario)
    .filterDate(p[0], p[1])
    .select(variables)
    .map(function (img) {
      var bands = variables.map(function (v) {
        return img.select(v).multiply(UNITS[v].mul).add(UNITS[v].add).rename(v);
      });
      return ee.Image.cat(bands).copyProperties(img, ['system:time_start']);
    });
}

// Area-weighted catchment mean on the native 0.25° grid (no scale -> native projection)
function arealTable(col) {
  return col.map(function (img) {
    var vals = img.reduceRegion({reducer: ee.Reducer.mean(), geometry: CATCHMENT, maxPixels: 1e13});
    return ee.Feature(null, vals).set('Date', img.date().format('YYYY-MM-dd'));
  });
}

// Grid-cell value at each station, wide format (Date + one column per station)
function stationTable(col, variable) {
  return col.map(function (img) {
    var fc = img.select(variable).unmask(NODATA).reduceRegions({
      collection: stationFC, reducer: ee.Reducer.first()
    });
    var vals = ee.Dictionary.fromLists(fc.aggregate_array('name'), fc.aggregate_array('first'));
    return ee.Feature(null, vals).set('Date', img.date().format('YYYY-MM-dd'));
  });
}

function exportCSV(fc, name, columns) {
  Export.table.toDrive({
    collection: fc,
    description: name.replace(/[^A-Za-z0-9_-]/g, '_'),
    folder: FOLDER,
    fileNamePrefix: name,
    fileFormat: 'CSV',
    selectors: columns
  });
}

/**** RUN ********************************************************************/

// One combination per model x scenario
var combos = [];
Object.keys(MODEL_VARS).forEach(function (model) {
  SCENARIOS.forEach(function (scenario) {
    combos.push({model: model, scenario: scenario});
  });
});

// Availability check on the first day only (fast), all combinations in one request
var firstDayBands = ee.List(combos.map(function (c) {
  var d0 = ee.Date(PERIODS[c.scenario][0]);
  var col = rawCollection(c.model, c.scenario).filterDate(d0, d0.advance(1, 'day'));
  return ee.Algorithms.If(col.size().gt(0), col.first().bandNames(), ee.List([]));
}));

print('Checking availability of ' + combos.length + ' model–scenario combinations ...');

firstDayBands.evaluate(function (bandLists) {
  var n = 0;
  var skipped = [];

  combos.forEach(function (c, k) {
    var bands = bandLists[k];
    if (bands.length === 0) {
      skipped.push(c.model + ' ' + c.scenario + ': no data');
      return;
    }
    var variables = MODEL_VARS[c.model];
    var ok = variables.filter(function (v) { return bands.indexOf(v) >= 0; });
    variables.forEach(function (v) {
      if (ok.indexOf(v) < 0) { skipped.push(c.model + ' ' + c.scenario + ' ' + v + ': variable not available'); }
    });
    if (ok.length === 0) { return; }

    var p = PERIODS[c.scenario];
    var tag = c.scenario + '_' + c.model + '_' + p[0].slice(0, 4) + '_' + (Number(p[1].slice(0, 4)) - 1);
    var col = loadCollection(c.model, c.scenario, ok);

    if (MODE === 'areal') {
      exportCSV(arealTable(col), 'Areal_' + tag, ['Date'].concat(ok));
      n += 1;
    } else {
      ok.forEach(function (v) {
        exportCSV(stationTable(col, v), 'Station_' + v.toUpperCase() + '_' + tag, ['Date'].concat(stationNames));
        n += 1;
      });
    }
  });

  print(n + ' export tasks created (' + Object.keys(MODEL_VARS).length + ' models) – start them in the Tasks tab');
  print('Not available (skipped):', skipped.length ? skipped : 'none');
});
