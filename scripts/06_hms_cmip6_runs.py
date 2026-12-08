# -*- coding: utf-8 -*-

#%% Paths and settings
import os
import shutil
import subprocess
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydsstools.core import TimeSeriesContainer
from pydsstools.heclib.dss import HecDss

BASE = Path(r"C:\Users\AE-lab\Downloads\Paper 6")

HMS_DIR   = BASE / "HEC-HMS" / "HEC-HMS-4.10"
TEMPLATE  = BASE / "HEC-HMS" / "HMS_Projects" / "Observed_CalVal"
PROJ_DIR  = BASE / "HEC-HMS" / "HMS_Projects" / "CMIP6"
RAIN_DIR  = BASE / "Results" / "05_bias_corrected" / "station" / "forcing"
TEMP_DIR  = BASE / "Results" / "05_bias_corrected" / "subbasin" / "forcing"
TOP5_FILE = BASE / "Results" / "02_gcm_ranking" / "Top5_GCMs_and_Weights.csv"
OUT       = BASE / "Results" / "06_hec_hms"

TEMPLATE_NAME = "Observed_CalVal"
BASIN, MET = "Tlawng_SMA_FN", "Met 1"
RUN = "Cal"                                      # calibrated run, reused in every copy
CONTROL_FILE = "Calibration.control"             # control used by run Cal
RESULTS_DSS = "Cal.dss"                          # DSS File of run Cal
FORCING_DSS = f"{TEMPLATE_NAME}.dss"             # project DSS: HMS reads Manual Entry gages from it
OUTLET = "OUTLET"                                # element whose flow is extracted (Bairabi)

SCENARIOS = ["historical", "ssp245", "ssp585"]
ANALYSIS = {"historical": ("1986-01-01", "2014-12-31"),   # results kept after warm-up
            "ssp245":     ("2021-01-01", "2099-12-31"),
            "ssp585":     ("2021-01-01", "2099-12-31")}

top5 = pd.read_csv(TOP5_FILE)
MODELS = top5.loc[top5.Variable == "pr", "Model"].tolist()
PROJECTS = [(sc, m, f"CMIP6_{sc}_{m}") for sc in SCENARIOS for m in MODELS]

PROJ_DIR.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
print(f"{len(PROJECTS)} projects:", ", ".join(p[2] for p in PROJECTS))


#%% Functions – text files of the HEC-HMS project
def hms_date(d):
    return f"{d.day} {d:%B %Y}"


def read_gages(path):
    """Gage name -> (type, DSS pathname) from the template .gage file."""
    gages, name, gtype = {}, None, None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("Gage:"):
            name = s.split(":", 1)[1].strip()
        elif s.startswith("Gage Type:"):
            gtype = s.split(":", 1)[1].strip()
        elif s.startswith("DSS Pathname:") and name:
            gages[name] = (gtype, s.split(":", 1)[1].strip())
    return gages


def write_gage_file(path, start, end):
    """Point precipitation/temperature gages to the CMIP6 forcing DSS and its dates."""
    out, gtype = [], None
    for line in path.read_text().splitlines():
        s = line.strip()
        if s.startswith("Gage Type:"):
            gtype = s.split(":", 1)[1].strip()
        elif gtype in ("Precipitation", "Temperature"):
            if s.startswith("DSS File Name:"):
                line = f"       DSS File Name: {FORCING_DSS}"
            elif s.startswith("Start Time:"):
                line = f"       Start Time: {hms_date(start)}, 00:00"
            elif s.startswith("End Time:"):
                line = f"       End Time: {hms_date(end)}, 00:00"
        out.append(line)
    path.write_text("\n".join(out) + "\n")


def build_project(project, start, end):
    """Full copy of the calibrated project; only gage links and control dates change.
    Project name, run ('Cal') and model files stay exactly as in the template."""
    folder = PROJ_DIR / project
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(TEMPLATE, folder)
    for f in folder.glob(f"{RUN}.*"):                      # old results of the run
        if f.suffix in (".dss", ".log", ".out", ".results"):
            f.unlink()

    write_gage_file(folder / f"{TEMPLATE_NAME}.gage", start, end)

    c0, c1 = start - pd.Timedelta(days=1), end - pd.Timedelta(days=1)    # HMS: day starts at 24:00
    ctrl = []
    for line in (folder / CONTROL_FILE).read_text().splitlines():
        s = line.strip()
        if s.startswith("Start Date:"):
            line = f"     Start Date: {hms_date(c0)}"
        elif s.startswith("End Date:"):
            line = f"     End Date: {hms_date(c1)}"
        elif s.startswith("Start Time:"):
            line = "     Start Time: 24:00"
        elif s.startswith("End Time:"):
            line = "     End Time: 24:00"
        ctrl.append(line)
    (folder / CONTROL_FILE).write_text("\n".join(ctrl) + "\n")
    return folder


#%% Step 1 – build the 15 projects
GAGES = read_gages(TEMPLATE / f"{TEMPLATE_NAME}.gage")
RAIN_GAGES = {g.lower(): (g, p) for g, (t, p) in GAGES.items() if t == "Precipitation"}
TEMP_GAGES = {g.lower(): (g, p) for g, (t, p) in GAGES.items() if t == "Temperature"}

forcing = {}
for sc, model, project in PROJECTS:
    rain = pd.read_csv(RAIN_DIR / f"Station_PR_BC_{sc}_{model}.csv", parse_dates=["Date"], index_col="Date")
    temp = pd.read_csv(TEMP_DIR / f"Subbasin_TAVG_BC_{sc}_{model}.csv", parse_dates=["Date"], index_col="Date")
    days = pd.date_range(rain.index.min(), rain.index.max(), freq="D")
    rain = rain.reindex(days).fillna(0.0)                                   # missing rain -> 0
    temp = temp.reindex(days).interpolate(limit_direction="both")           # missing Tavg -> interpolated
    forcing[project] = (rain, temp)
    build_project(project, days[0], days[-1])

missing = [c for c in rain.columns if c.lower() not in RAIN_GAGES] + \
          [c for c in temp.columns if c.lower() not in TEMP_GAGES]
print("Projects built in", PROJ_DIR)
print("Forcing columns without a gage in the model:", missing or "none")

#%% Step 2 – write forcing to each project's DSS file
def put_series(fid, pathname, values, start, units, dtype):
    tsc = TimeSeriesContainer()
    tsc.pathname = pathname
    tsc.startDateTime = start.strftime("%d%b%Y %H:%M:%S")
    tsc.numberValues = len(values)
    tsc.units = units
    tsc.type = dtype
    tsc.interval = 1440
    tsc.values = values
    fid.put_ts(tsc)


for sc, model, project in PROJECTS:
    rain, temp = forcing[project]
    start = rain.index[0]
    part_d = start.strftime("%d%b%Y").upper()
    with HecDss.Open(str(PROJ_DIR / project / FORCING_DSS)) as fid:
        for col in rain.columns:
            gage, path = RAIN_GAGES[col.lower()]
            p = path.split("/")
            p[4] = part_d
            put_series(fid, "/".join(p), rain[col].astype(float).values, start, "MM", "PER-CUM")
        for col in temp.columns:
            gage, path = TEMP_GAGES[col.lower()]
            p = path.split("/")
            p[4] = part_d
            put_series(fid, "/".join(p), temp[col].astype(float).values, start, "C", "PER-AVER")
    print(f"  DSS written: {project}  ({start.date()} – {rain.index[-1].date()})")

#%% Step 3 – run HEC-HMS (Jython script, one engine call for all runs)
script = PROJ_DIR / "run_all_cmip6.py"
lines = ["import sys, time", "from hms.model import Project", "from hms import Hms", ""]
n = len(PROJECTS)
for i, (sc, model, project) in enumerate(PROJECTS, 1):
    hms_file = (PROJ_DIR / project / f"{TEMPLATE_NAME}.hms").as_posix()
    lines += [f"print('[{i}/{n}] {sc:<10} {model:<15} running ...')",
              "sys.stdout.flush()",
              "t = time.time()",
              "try:",
              f"    p = Project.open('{hms_file}')",
              f"    p.computeRun('{RUN}')",
              "    p.close()",
              f"    print('[{i}/{n}] {sc:<10} {model:<15} done in %.1f min' % ((time.time() - t) / 60))",
              "except:",
              f"    print('[{i}/{n}] {sc:<10} {model:<15} FAILED: ' + str(sys.exc_info()[1]))",
              "sys.stdout.flush()"]
lines += ["", "Hms.shutdownEngine()"]
script.write_text("\n".join(lines) + "\n")

print("Running HEC-HMS ...")
# Java is called directly (as in HEC-HMS.cmd) with each argument passed separately,
# so a space in the project path does not break the class path.
hms_bin = HMS_DIR / "bin"
env = os.environ.copy()
env["PATH"] = f"{hms_bin};{hms_bin / 'gdal'};" + env.get("PATH", "")
env["GDAL_DRIVER_PATH"] = str(hms_bin / "gdal" / "gdalplugins")
env["PROJ_LIB"] = str(hms_bin / "gdal" / "projlib")
env["GDAL_DATA"] = str(hms_bin / "gdal" / "gdal-data")
class_path = f"{HMS_DIR / 'hms.jar'};{HMS_DIR / 'lib' / '*'}"
cmd = [str(HMS_DIR / "jre" / "bin" / "java.exe"),
       "-Dsun.java2d.d3d=false", "-DMapPanel.NoVolatileImage=true", "-Dpython.import.site=false",
       "-Xms32M", f"-Dpython.path={class_path}",
       f"-Djava.library.path={hms_bin};{hms_bin / 'gdal'};{hms_bin / 'hdf'}",
       "-classpath", class_path, "hms.Hms", "-script", str(script)]
# HEC-HMS messages are printed as they arrive; only the model progress lines and errors are shown
t_all = time.time()
proc = subprocess.Popen(cmd, cwd=HMS_DIR, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    line = line.rstrip()
    if line.startswith("[") or "ERROR" in line or "Exception" in line:
        print(line, flush=True)
proc.wait()
print(f"HEC-HMS closed after {(time.time() - t_all) / 60:.1f} min (exit code {proc.returncode})")

# status of each run from its log file
for sc, model, project in PROJECTS:
    log = PROJ_DIR / project / f"{RUN}.log"
    text = log.read_text(errors="ignore") if log.exists() else ""
    status = "done" if "Finished computing" in text else ("no log" if not text else "check log")
    if status != "done":
        print(f"  {project}: {status} ({log})")

#%% Step 4 – read Outlet discharge and save
series, failed = {}, []
for sc, model, project in PROJECTS:
    dss = PROJ_DIR / project / RESULTS_DSS
    if not dss.exists():
        failed.append(project)
        continue
    a0, a1 = ANALYSIS[sc]
    with HecDss.Open(str(dss)) as fid:
        paths = fid.getPathnameList(f"/*/{OUTLET}/FLOW/*/1DAY/*/", sort=1)
        ts = fid.read_ts(paths[0], window=(pd.Timestamp(a0).strftime("%d%b%Y 00:00:00"),
                                           (pd.Timestamp(a1) + pd.Timedelta(days=1)).strftime("%d%b%Y 00:00:00")),
                         trim_missing=True)
    q = pd.Series(np.array(ts.values, float), index=pd.DatetimeIndex(ts.pytimes).normalize())
    series[(sc, model)] = q.loc[a0:a1]

if failed:
    print("No results (check <project>/Cal.log):", ", ".join(failed))
if not series:
    raise SystemExit("No HEC-HMS results found yet – rerun this cell when the runs have finished.")

for sc in SCENARIOS:
    d = pd.DataFrame({m: series[(sc, m)] for m in MODELS if (sc, m) in series})
    d["Ensemble_mean"] = d.mean(axis=1)
    d.rename_axis("Date").round(3).to_csv(OUT / f"HMS_Q_{sc}.csv")

# mean annual maximum discharge per GCM and period
periods = {"1986–2014": ("historical", 1986, 2014),     # historical baseline
           "2021–2047": (None, 2021, 2047),             # near-future (Table 7)
           "2048–2073": (None, 2048, 2073),             # mid-future
           "2074–2099": (None, 2074, 2099)}             # end-century
rows = []
for (sc, model), q in series.items():
    amax = q.groupby(q.index.year).max()
    for name, (only, y0, y1) in periods.items():
        if (only and sc != only) or (not only and sc == "historical"):
            continue
        rows.append({"Scenario": sc, "Model": model, "Period": name,
                     "Mean_annual_max_Q": amax.loc[y0:y1].mean(), "Mean_Q": q.loc[str(y0):str(y1)].mean()})
summary = pd.DataFrame(rows)
summary.round(1).to_csv(OUT / "HMS_Q_summary.csv", index=False)
print(summary.pivot_table(index=["Scenario", "Period"], columns="Model",
                          values="Mean_annual_max_Q").round(0).to_string())

#%% Figure – annual maximum discharge, five GCMs per scenario
colors = {"historical": "#6c757d", "ssp245": "#2A9D8F", "ssp585": "#E76F51"}
fig, ax = plt.subplots(figsize=(11, 4))
for sc in SCENARIOS:
    amax = pd.DataFrame({m: series[(sc, m)].groupby(series[(sc, m)].index.year).max()
                         for m in MODELS if (sc, m) in series})
    ax.fill_between(amax.index, amax.min(axis=1), amax.max(axis=1), color=colors[sc], alpha=0.25, lw=0)
    ax.plot(amax.index, amax.mean(axis=1), color=colors[sc], lw=1.4, label=sc.upper() if sc != "historical" else "Historical")
ax.set_ylabel("Annual maximum discharge (m³/s)")
ax.set_title("HEC-HMS at Bairabi: ensemble mean and range of five GCMs", loc="left")
ax.grid(alpha=0.3, linestyle="--")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT / "Fig_HMS_annual_max.png", dpi=300)
plt.show()

print(f"\nDischarge series: {OUT}")
