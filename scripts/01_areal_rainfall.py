# -*- coding: utf-8 -*-

#%% Paths and settings
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

OBS_RAIN     = BASE / "Observed Data" / "ObservedPr.csv"
OBS_TEMP     = BASE / "Observed Data" / "Tlawng_Temp_Min_Max_CPC.csv"
OBS_RSDS     = BASE / "Observed Data" / "Solar_Radiation_Tlawng_ERA5.csv"
STATIONS_CSV = BASE / "Rainfall_Lat_Lon.csv"
SUBBASIN_ZIP = BASE / "Tlawng Subbasin.zip"
OUT          = BASE / "Results" / "01_observed"

START, END = "1986-01-01", "2014-12-31"
CRS        = "EPSG:32646"                 # UTM 46N (metric, for areas)
WET_MONTHS = [4, 5, 6, 7, 8, 9, 10]       # Apr–Oct: a zero monthly total = missing

OUT.mkdir(parents=True, exist_ok=True)

#%% Rain-gauge QC
# Missing = non-numeric code, station-year with zero total,
#           station-month with zero total in a wet month
raw  = pd.read_csv(OBS_RAIN, parse_dates=["Date"], index_col="Date")
rain = raw.apply(pd.to_numeric, errors="coerce")

year_tot  = rain.groupby(rain.index.year).transform("sum")
month_tot = rain.groupby([rain.index.year, rain.index.month]).transform("sum")
wet       = rain.index.month.isin(WET_MONTHS)

rain = rain.mask(year_tot == 0)
rain = rain.mask((month_tot == 0) & wet[:, None])
rain = rain.loc[START:END]

rain.round(2).to_csv(OUT / "Rain_station_QC.csv")          # station rainfall, missing = blank

missing_by_year = rain.isna().groupby(rain.index.year).mean().mul(100).round(1)
missing_by_year.to_csv(OUT / "Rain_missing_by_year.csv")
print("Missing days per station (%):")
print(rain.isna().mean().mul(100).round(1).to_string())

#%% Subbasins and stations
sub = gpd.read_file(SUBBASIN_ZIP).to_crs(CRS)[["name", "geometry"]]
sub["geometry"] = sub.geometry.make_valid()

st = pd.read_csv(STATIONS_CSV)
st = gpd.GeoDataFrame(st, geometry=gpd.points_from_xy(st.Lon, st.Lat), crs="EPSG:4326")
st = st.to_crs(CRS).set_index("Stations")


#%% Thiessen functions
def thiessen(stations):
    """Thiessen polygons of the given stations, intersected with the subbasins."""
    basin = sub.union_all()
    pts   = shapely.MultiPoint(list(stations.geometry))
    cells = shapely.voronoi_polygons(pts, extend_to=basin.buffer(1e5))
    cells = gpd.GeoDataFrame(geometry=list(cells.geoms), crs=CRS)
    cells = gpd.sjoin(cells, stations.reset_index()[["Stations", "geometry"]], predicate="contains")
    return gpd.overlay(sub, cells[["Stations", "geometry"]], how="intersection")


def weights(stations):
    """Area weights: rows = subbasins + 'Basin', columns = stations."""
    poly = thiessen(stations)
    poly["area"] = poly.area
    w = poly.pivot_table(index="name", columns="Stations", values="area", aggfunc="sum", fill_value=0)
    w.loc["Basin"] = w.sum()
    w = w.div(w.sum(axis=1), axis=0)
    return w.reindex(columns=stations.index, fill_value=0)


#%% Thiessen weights with all 12 stations (for HEC-HMS gage weights)
w_all = weights(st)
w_all.round(4).to_csv(OUT / "Thiessen_weights_all.csv")
print(w_all.round(3))

#%% Daily areal rainfall (weights of the stations reporting that day)
pr_areal = pd.Series(np.nan, index=rain.index)
avail = rain.notna()

for pattern, days in avail.groupby(list(avail.columns)).groups.items():
    names = [s for s, ok in zip(avail.columns, pattern) if ok]
    if not names:
        continue
    w = weights(st.loc[names]).loc["Basin"]
    pr_areal.loc[days] = rain.loc[days, names].mul(w[names]).sum(axis=1)

print(f"Days without any gauge: {pr_areal.isna().sum()}")
print(f"Mean annual areal rainfall: {pr_areal.resample('YE').sum().mean():.0f} mm")

#%% Merge with temperature and solar radiation
temp = pd.read_csv(OBS_TEMP, parse_dates=["date"], index_col="date")
rsds = pd.read_csv(OBS_RSDS, parse_dates=["date"], index_col="date")

obs = pd.DataFrame({
    "pr":         pr_areal,
    "tasmax":     temp["tmax"],
    "tasmin":     temp["tmin"],
    "rsds":       rsds["solar_kw_m2_day"],
    "n_stations": rain.notna().sum(axis=1),
}).loc[START:END]
obs.index.name = "Date"
obs.round(4).to_csv(OUT / "Observed_areal_daily.csv")

#%% Thiessen map
poly = thiessen(st).dissolve("Stations").reset_index()

fig, ax = plt.subplots(figsize=(6, 8))
poly.plot(ax=ax, column="Stations", cmap="tab20", alpha=0.45, edgecolor="none")
sub.boundary.plot(ax=ax, color="k", lw=0.6)
st.plot(ax=ax, color="red", markersize=18, zorder=3)
for name, p in st.geometry.items():
    ax.annotate(name, (p.x, p.y), xytext=(4, 4), textcoords="offset points", fontsize=8)
ax.ticklabel_format(style="plain", useOffset=False)
ax.set_xlabel("Easting (m, UTM 46N)")
ax.set_ylabel("Northing (m, UTM 46N)")
ax.set_title("Thiessen polygons of rain gauges")
fig.tight_layout()
fig.savefig(OUT / "Thiessen_map.png", dpi=300)
plt.show()
