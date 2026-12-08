/**** OPTIONS ****************************************************************/

// Subbasin polygons uploaded as an Earth Engine asset (12 features, attribute 'name')
var SUBBASINS  = ee.FeatureCollection('projects/skilled-keyword-461814-c1/assets/Tlawng_Subbasin');
var NAME_FIELD = 'name';

var START = '1984-01-01';
var END   = '2015-01-01';          // exclusive

var FOLDER = 'Subbasin_Temperature';
var NODATA = -9999;
var SCALE  = 1000;                  // m, averaging resolution (finer than the subbasins)

/**** FUNCTIONS **************************************************************/

// Daily table: Date + one column per subbasin.
// Subbasins are smaller than a 0.5° CPC cell, so the mean is taken at SCALE (1 km):
// each subbasin gets the cells covering it, weighted by area. Missing values -> NODATA.
function subbasinTable(col, band) {
  return col.map(function (img) {
    var fc = img.select(band).reduceRegions({
      collection: SUBBASINS, reducer: ee.Reducer.mean(), scale: SCALE
    });
    var vals = fc.map(function (f) {
      var v = f.get('mean');
      return f.set('value', ee.Algorithms.If(ee.Algorithms.IsEqual(v, null), NODATA, v));
    });
    var dict = ee.Dictionary.fromLists(vals.aggregate_array(NAME_FIELD), vals.aggregate_array('value'));
    return ee.Feature(null, dict).set('Date', img.date().format('YYYY-MM-dd'));
  });
}

function exportCSV(fc, name, columns) {
  Export.table.toDrive({
    collection: fc,
    description: name,
    folder: FOLDER,
    fileNamePrefix: name,
    fileFormat: 'CSV',
    selectors: columns
  });
}

/**** RUN ********************************************************************/

// Daily mean temperature: Tavg = (Tmin + Tmax) / 2
var cpc = ee.ImageCollection('NOAA/CPC/Temperature').filterDate(START, END)
  .map(function (img) {
    return img.select('tmin').add(img.select('tmax')).divide(2).rename('tavg')
      .copyProperties(img, ['system:time_start']);
  });
var years = START.slice(0, 4) + '_' + (Number(END.slice(0, 4)) - 1);

Map.centerObject(SUBBASINS, 9);
Map.addLayer(SUBBASINS, {color: 'red'}, 'Subbasins');

SUBBASINS.aggregate_array(NAME_FIELD).evaluate(function (names) {
  var columns = ['Date'].concat(names);
  print('Subbasins (' + names.length + '):', names);
  print('CPC days:', ee.ImageCollection('NOAA/CPC/Temperature').filterDate(START, END).size());

  exportCSV(subbasinTable(cpc, 'tavg'), 'Subbasin_TAVG_CPC_' + years, columns);
  print('1 export task created – start it in the Tasks tab');
});
