/**** OPTIONS ****************************************************************/

// Extraction mode
//   'station' -> value of the grid cell containing each station (HEC-HMS input)
//                one CSV per variable: Date, <station columns>
//   'areal'   -> area-weighted catchment mean (GRU input)
//                one CSV per model/scenario: Date, <variable columns>
var MODE = 'areal';
// var MODE = 'station';

// Scenarios: 'historical' (1950–2014), 'ssp126', 'ssp245', 'ssp370', 'ssp585' (2015–2100)
var SCENARIOS = ['historical'];
// var SCENARIOS = ['ssp126', 'ssp245', 'ssp585'];

// Variables: 'pr' (mm/day), 'tasmax' (°C), 'tasmin' (°C), 'rsds' (kWh/m²/day)
var VARIABLES = ['pr', 'tasmax', 'tasmin', 'rsds'];
// var VARIABLES = ['pr'];

// Periods [start, end) per scenario
var PERIODS = {
  historical: ['1984-01-01', '2015-01-01'],   // 1984–1985 warm-up + 1986–2014 reference
  ssp126:     ['2015-01-01', '2100-01-01'],
  ssp245:     ['2015-01-01', '2100-01-01'],
  ssp370:     ['2015-01-01', '2100-01-01'],
  ssp585:     ['2015-01-01', '2100-01-01']
};

// Models (one export task per model × scenario [× variable])
var MODELS = [                                      // all 34
  'ACCESS-CM2','ACCESS-ESM1-5','BCC-CSM2-MR','CESM2','CESM2-WACCM',
  'CMCC-CM2-SR5','CMCC-ESM2','CNRM-CM6-1','CNRM-ESM2-1','CanESM5',
  'EC-Earth3','EC-Earth3-Veg-LR','FGOALS-g3','GFDL-CM4','GFDL-ESM4',
  'GISS-E2-1-G','HadGEM3-GC31-LL','HadGEM3-GC31-MM','IITM-ESM',
  'INM-CM4-8','INM-CM5-0','IPSL-CM6A-LR','KACE-1-0-G','KIOST-ESM',
  'MIROC-ES2L','MIROC6','MPI-ESM1-2-HR','MPI-ESM1-2-LR','MRI-ESM2-0',
  'NESM3','NorESM2-LM','NorESM2-MM','TaiESM1','UKESM1-0-LL'
];
// var MODELS = ['KACE-1-0-G'];                     // single model (test)

// Catchment boundary (areal mode)
var CATCHMENT = ee.FeatureCollection('users/sagarbd33/Tlawng_Catchmnet').geometry();

// Stations (station mode)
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

// Drive folder
var FOLDER = 'NEXGDDP_CMIP6_' + MODE;

// Missing-value flag (station mode)
var NODATA = -9999;

/**** UNIT CONVERSION: value = raw * mul + add ********************************/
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

function loadCollection(model, scenario) {
  var p = PERIODS[scenario];
  return ee.ImageCollection('NASA/GDDP-CMIP6')
    .filter(ee.Filter.eq('model', model))
    .filter(ee.Filter.eq('scenario', scenario))
    .filterDate(p[0], p[1])
    .select(VARIABLES)
    .map(function (img) {
      var bands = VARIABLES.map(function (v) {
        return img.select(v).multiply(UNITS[v].mul).add(UNITS[v].add).rename(v);
      });
      return ee.Image.cat(bands).copyProperties(img, ['system:time_start']);
    });
}

// Area-weighted catchment mean on the native 0.25° grid (no scale -> native projection)
function arealTable(col) {
  return col.map(function (img) {
    var vals = img.reduceRegion({
      reducer: ee.Reducer.mean(),
      geometry: CATCHMENT,
      maxPixels: 1e13
    });
    return ee.Feature(null, vals).set('Date', img.date().format('YYYY-MM-dd'));
  });
}

// Grid-cell value at each station, wide format (Date + one column per station)
function stationTable(col, variable) {
  return col.map(function (img) {
    var fc = img.select(variable).unmask(NODATA).reduceRegions({
      collection: stationFC,
      reducer: ee.Reducer.first()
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

MODELS.forEach(function (model) {
  SCENARIOS.forEach(function (scenario) {
    var col = loadCollection(model, scenario);
    var p = PERIODS[scenario];
    var tag = scenario + '_' + model + '_' + p[0].slice(0, 4) + '_' + (Number(p[1].slice(0, 4)) - 1);

    if (MODE === 'areal') {
      exportCSV(arealTable(col), 'Areal_' + tag, ['Date'].concat(VARIABLES));
    } else {
      VARIABLES.forEach(function (v) {
        exportCSV(stationTable(col, v), 'Station_' + v.toUpperCase() + '_' + tag,
                  ['Date'].concat(stationNames));
      });
    }
  });
});

print('Mode:', MODE, '| Models:', MODELS.length, '| Scenarios:', SCENARIOS,
      '| Variables:', VARIABLES, '| Folder:', FOLDER);
