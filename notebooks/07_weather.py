# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 07 · Weather
#
# * How close is Open-Meteo (grid) to what FastF1 measures at the track?
# * Which archived forecasts exist for which years, and how good were they N days ahead
#   (the leak-free training input)?
# * Track temperature vs tyre degradation, air density vs top speed, wind, rain, and
#   qualifying/race weather mismatch.

# %%
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import EDA, ROOT, laps, savefig, spearman, table, with_circuit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 40)
OM = ROOT / "data" / "raw" / "openmeteo"

# %% [markdown]
# ## Load Open-Meteo per race weekend
# `archive` = ERA5 reanalysis (what happened, 2018+); `histforecast` = Open-Meteo's
# stitched historical forecast (first hours of each model run: close to observed);
# `previousruns` = the forecast issued N days before each hour (N = 1..5).

# %%
frames = []
for f in sorted(OM.glob("20*/*.json")):
    d = json.loads(f.read_text())
    h = pd.DataFrame(d["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    rnd, kind = f.stem.split("_", 1)
    frames.append(h.assign(year=int(f.parent.name), round=int(rnd), kind=kind))
OMH = pd.concat(frames, ignore_index=True)
num = [c for c in OMH.columns if c not in ("time", "kind")]
OMH[num] = OMH[num].apply(pd.to_numeric, errors="coerce")  # all-null JSON columns load as object
print(OMH.groupby(["kind", "year"])["round"].nunique().unstack(0))

# %% [markdown]
# ### Which forecast variables exist, by year?
# Share of race weekends where the "N days before" variable has any value.

# %%
pr = OMH[OMH.kind == "previousruns"]
avail = {}
for v in ("temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m", "cloud_cover"):
    for dday in (1, 3, 5):
        col = f"{v}_previous_day{dday}"
        if col in pr:
            avail[col] = pr.groupby(["year", "round"])[col].apply(lambda s: s.notna().any()).groupby(level=0).mean()
pd.DataFrame(avail).round(2).T

# %% [markdown]
# ## Race-window values
# Race window = race start (Jolpica) to +2 h. FastF1 measured: mean of the per-minute
# readings during the race session; rain = share of minutes with Rainfall.

# %%
sch = table("jolpica_schedule").rename(columns={"season": "year"})
sch["start"] = pd.to_datetime(sch.race_date + " " + sch.race_time.fillna("14:00:00Z").str.replace("Z", ""))
win = OMH.merge(sch[["year", "round", "start"]], on=["year", "round"])
win = win[(win.time >= win.start.dt.floor("h")) & (win.time < win.start + pd.Timedelta(hours=2))]
om_race = win.groupby(["year", "round", "kind"]).mean(numeric_only=True).reset_index()
w = table("weather")
w = w[w.session == "Race"]
ff = w.groupby(["year", "round"]).agg(air=("AirTemp", "mean"), track=("TrackTemp", "mean"),
                                      hum=("Humidity", "mean"), pres=("Pressure", "mean"),
                                      wind=("WindSpeed", "mean"), rain_share=("Rainfall", "mean")).reset_index()
cmp_ = ff.merge(om_race[om_race.kind == "archive"], on=["year", "round"])
print(f"{len(cmp_)} races with both")
print("air temp: ERA5 − FastF1 mean", round((cmp_.temperature_2m - cmp_.air).mean(), 2),
      "°C | MAE", round((cmp_.temperature_2m - cmp_.air).abs().mean(), 2), "| corr", round(cmp_.temperature_2m.corr(cmp_.air), 3))
print("wind: corr", round(cmp_.wind_speed_10m.corr(cmp_.wind), 2), "(FastF1 m/s vs ERA5 km/h)")
print("rain: ERA5 precip > 0.1 mm/h vs FastF1 rain > 10% of minutes: agreement",
      round(((cmp_.precipitation > 0.1) == (cmp_.rain_share > 0.1)).mean(), 2))
bias = with_circuit(cmp_.assign(bias=cmp_.temperature_2m - cmp_.air)).groupby("circuit_id").bias.agg(["mean", "std", "size"])
bias.sort_values("mean").round(1).T

# %% [markdown]
# A stable per-circuit bias (small std across years) can be learned and removed, as the
# plan proposes (item 6 of the weather section).
#
# ## Forecast skill N days ahead (leak-free inputs)
# Error of the forecast issued N days before, against FastF1 at the race (temperature)
# and FastF1 rain share (rain yes/no). The stitched historical forecast is shown too:
# its error is close to the ERA5 error, i.e. it is effectively observed weather and
# would leak if used to train a "before the weekend" model.

# %%
rows = []
P = om_race[om_race.kind == "previousruns"].merge(ff, on=["year", "round"])
H = om_race[om_race.kind == "histforecast"].merge(ff, on=["year", "round"])
for name, col, D in [("ERA5 archive", "temperature_2m", cmp_), ("historical forecast", "temperature_2m", H)] + \
        [(f"forecast {d} day(s) ahead", f"temperature_2m_previous_day{d}", P) for d in (1, 2, 3, 4, 5)]:
    if col not in D:
        continue
    e = (D[col] - D.air).dropna()
    rain_col = col.replace("temperature_2m", "precipitation")
    ok = D[[rain_col, "rain_share"]].dropna() if rain_col in D else pd.DataFrame()
    rows.append(dict(source=name, races=len(e), temp_MAE=round(e.abs().mean(), 2),
                     rain_races=len(ok),
                     rain_hit=round(((ok[rain_col] > 0.1) & (ok.rain_share > 0.1)).sum() / max((ok.rain_share > 0.1).sum(), 1), 2) if len(ok) else np.nan,
                     rain_false_alarm=round(((ok[rain_col] > 0.1) & (ok.rain_share <= 0.1)).sum() / max((ok[rain_col] > 0.1).sum(), 1), 2) if len(ok) else np.nan))
pd.DataFrame(rows)

# %% [markdown]
# ## Track temperature: from air temperature and sun
# Track − air temperature against ERA5 cloud cover. If cloud cover explains the
# difference, a forecast of air temperature + cloud cover gives a track-temperature
# forecast.

# %%
tt = cmp_.assign(diff=cmp_.track - cmp_.air)
print("corr(track − air, cloud cover):", round(tt["diff"].corr(tt.cloud_cover), 2))
fit = np.polyfit(tt.cloud_cover, tt["diff"], 1)
print(f"track − air ≈ {fit[1]:.1f} °C at clear sky, {fit[1] + 100 * fit[0]:.1f} °C at full cloud")

# %% [markdown]
# ## Track temperature vs tyre degradation (per team)
# Stint degradation β (notebook 03) relative to the race median, against the race's
# mean track temperature. Overall slope, and whether team-specific slopes ("heat-
# sensitive teams") repeat between odd and even rounds.

# %%
deg = pd.read_parquet(EDA / "degradation_per_stint.parquet")
deg = deg.merge(ff[["year", "round", "track"]], on=["year", "round"])
deg = deg[deg.beta.abs() < 0.5]
print("overall slope of β on track temp:", round(np.polyfit(deg.track, deg.beta, 1)[0] * 10, 4), "s/lap per lap of tyre age, per +10 °C")
deg["track_rel"] = deg.track - deg.groupby(["year", "Team"]).track.transform("mean")
deg["half"] = np.where(deg["round"] % 2, "odd", "even")


def slope(g):
    return np.polyfit(g.track_rel, g.beta_rel, 1)[0] if len(g) >= 15 and g.track_rel.std() > 2 else np.nan


s = deg.groupby(["year", "Team", "half"]).apply(slope).unstack().dropna()
print("team heat-sensitivity slope, odd vs even rounds: corr", round(s.odd.corr(s.even), 2), f"(team-seasons {len(s)})")

# %% [markdown]
# ## Air density vs top speed
# ρ = p_d / (R_d T) + p_v / (R_v T), p_v from relative humidity (Magnus formula).
# Top speed: each team's highest race SpeedST relative to its own season median;
# density relative to the season median of all races.

# %%
T_K = ff.air + 273.15
es = 6.1078 * 10 ** (7.5 * ff.air / (ff.air + 237.3)) * 100  # Pa
pv = ff.hum / 100 * es
pd_ = ff.pres * 100 - pv
ff["rho"] = pd_ / (287.05 * T_K) + pv / (461.5 * T_K)
print(with_circuit(ff).groupby("circuit_id").rho.mean().sort_values().round(3).head(5).to_dict())
L = laps()
spd = L[L.session == "Race"].groupby(["year", "round", "Team"]).SpeedST.max().reset_index()
spd = spd.merge(ff[["year", "round", "rho"]], on=["year", "round"])
spd["st_rel"] = spd.SpeedST - spd.groupby(["year", "Team"]).SpeedST.transform("median")
spd["rho_rel"] = spd.rho - spd.groupby("year").rho.transform("median")
print("corr(density, top speed vs team median):", round(spd.rho_rel.corr(spd.st_rel), 2),
      "| note: circuit layout (length of the straight) dominates top speed, density is one factor")

# %% [markdown]
# ## Wind along the straights
# FastF1 X/Y positions are in a local track frame. To turn wind direction (compass) into
# head/tail wind on a straight we need the heading of each straight relative to north.
# Check: is the local frame north-aligned? Compare the heading of the main straight at
# a few circuits with their known real orientation — if the frame is arbitrary, the plan
# needs a georeferenced track outline (e.g. OpenStreetMap / a public GeoJSON of F1
# circuits) for this feature.

# %%
from eda_common import telemetry_fastest

Tq = telemetry_fastest(("Qualifying",), years=[2025])
rows = []
for (y, r), g in Tq.groupby(["year", "round"]):
    lap = g[g.Driver == g.Driver.iloc[0]].sort_values("Distance")
    i = lap.Speed.to_numpy().argmax()
    seg = lap[(lap.Distance > lap.Distance.iloc[i] - 300) & (lap.Distance <= lap.Distance.iloc[i])].dropna(subset=["X", "Y"])
    if len(seg) < 3:
        continue
    dx, dy = seg.X.iloc[-1] - seg.X.iloc[0], seg.Y.iloc[-1] - seg.Y.iloc[0]
    rows.append(dict(round=r, heading_xy=round((np.degrees(np.arctan2(dx, dy)) + 360) % 360)))
hd = pd.DataFrame(rows).merge(table("jolpica_schedule").query("season == 2025")[["round", "circuit_id"]], on="round")
hd

# %% [markdown]
# Empirical test of the frame: if X/Y were north-aligned, the head-wind component on
# the fastest straight (FastF1 wind, "from" direction) should lower that event's top
# speed relative to the same circuit in other years. Correlation per assumed rotation
# of the frame (0° = north-aligned); a clear minimum away from 0° means the frame is
# rotated, a flat curve means the test cannot tell.

# %%
wind = w.groupby(["year", "round"]).agg(ws=("WindSpeed", "mean"),
                                        wd=("WindDirection", lambda s: np.degrees(np.arctan2(np.sin(np.radians(s)).mean(), np.cos(np.radians(s)).mean())))).reset_index()
sp = L[L.session == "Race"].groupby(["year", "round", "Team"]).SpeedST.max().reset_index()
sp = with_circuit(sp)
sp["dev"] = sp.SpeedST - sp.groupby(["circuit_id", "Team"]).SpeedST.transform("mean")
ev = sp.groupby(["year", "round", "circuit_id"]).dev.mean().reset_index().merge(wind, on=["year", "round"])
ev = ev.merge(hd[["circuit_id", "heading_xy"]], on="circuit_id")
rows = []
for rot in range(0, 360, 30):
    head = ev.ws * np.cos(np.radians(ev.wd - (ev.heading_xy + rot)))
    rows.append(dict(rotation=rot, corr=round(np.corrcoef(head, ev.dev)[0, 1], 3)))
print(len(ev), "races")
pd.DataFrame(rows).T

# %% [markdown]
# ## Qualifying and race in different conditions
# Wet session = ≥ 30% of laps on intermediate or wet tyres. When qualifying and race
# conditions differ, how much does the grid still tell about the finish?

# %%
def wet_flag(name):
    g = L[L.session == name].groupby(["year", "round"]).Compound.apply(lambda c: c.isin(["INTERMEDIATE", "WET"]).mean())
    return (g >= 0.3).rename(name)


wf = pd.concat([wet_flag("Qualifying"), wet_flag("Race")], axis=1).dropna()
res = table("results")
fin = res[(res.session == "Race") & (res.GridPosition > 0)]
rho = fin.groupby(["year", "round"]).apply(lambda g: spearman(g.GridPosition, g.Position)).rename("grid_finish_rho")
wf = wf.join(rho)
wf["case"] = np.select([wf.Qualifying & wf.Race, wf.Qualifying & ~wf.Race, ~wf.Qualifying & wf.Race],
                       ["both wet", "wet quali, dry race", "dry quali, wet race"], "both dry")
wf.groupby("case").grid_finish_rho.agg(["size", "mean"]).round(2)
