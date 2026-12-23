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
# # 06 · Telemetry details
#
# The "small factors" table of the plan, measured on real telemetry:
# braking points, minimum corner speed, traction, consistency, dirty air, track
# evolution, mini-sectors, and what the 2026 data says about DRS / Active Aero /
# Overtake Mode. Clipping and the 2026 engines are in notebook 08; starts in this one.
#
# Telemetry is sampled at about 4 Hz (car data) and 4 Hz (position), so one sample
# covers 15–25 m at racing speed. Every distance-based measure below has that resolution.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import EDA, clean_lap_mask, laps, savefig, spearman, table, telemetry_fastest

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

T = telemetry_fastest(("Qualifying",))
C = table("corners")[["year", "round", "Number", "Letter", "Distance"]].rename(columns={"Distance": "corner_m"})
print(f"{T.groupby(['year', 'round', 'Driver']).ngroups} fastest qualifying laps; "
      f"{C.groupby(['year', 'round']).ngroups} events with corner positions")
dt = T.groupby(["year", "round", "Driver"]).SessionTime.apply(lambda s: s.diff().dt.total_seconds().median())
print("median sample interval:", round(dt.median(), 3), "s")

# %% [markdown]
# ## Per corner: braking point, minimum speed, traction
# For each corner and each fastest lap:
# * **min speed** = lowest speed within ±120 m of the corner position;
# * **braking point** = distance before the minimum-speed point where the brake
#   was first applied (searching back up to 400 m);
# * **traction** = distance from the minimum-speed point until throttle ≥ 98%.

# %%
def corner_metrics(lap: pd.DataFrame, corners: pd.DataFrame) -> pd.DataFrame:
    lap = lap.sort_values("Distance")
    d, v = lap.Distance.to_numpy(), lap.Speed.to_numpy()
    br, th = lap.Brake.astype(bool).to_numpy(), lap.Throttle.to_numpy()
    out = []
    for _, c in corners.iterrows():
        w = np.where(np.abs(d - c.corner_m) <= 120)[0]
        if len(w) < 2:
            continue
        i = w[np.argmin(v[w])]
        j = i
        while j > 0 and d[i] - d[j - 1] <= 400 and (br[j - 1] or not br[j]):
            j -= 1
            if br[j] and (j == 0 or not br[j - 1]):
                break
        brake_m = d[i] - d[j] if br[j] else np.nan
        k = i
        while k < len(th) - 1 and th[k] < 98 and d[k] - d[i] < 600:
            k += 1
        out.append(dict(Number=c.Number, min_speed=v[i], brake_dist=brake_m,
                        traction_m=d[k] - d[i] if th[k] >= 98 else np.nan))
    return pd.DataFrame(out)


rows = []
for (y, r), g in T.groupby(["year", "round"]):
    cs = C[(C.year == y) & (C["round"] == r)]
    if cs.empty:
        continue
    for drv, lap in g.groupby("Driver"):
        m = corner_metrics(lap, cs)
        if len(m):
            rows.append(m.assign(year=y, round=r, Driver=drv))
CM = pd.concat(rows, ignore_index=True)
teams = laps()[["year", "round", "Driver", "Team"]].drop_duplicates()
CM = CM.merge(teams, on=["year", "round", "Driver"], how="left")
CM["class"] = pd.cut(CM.groupby(["year", "round", "Number"]).min_speed.transform("median"),
                     [0, 120, 200, 400], labels=["slow", "medium", "fast"])
CM.to_parquet(EDA / "corner_metrics.parquet", index=False)
CM.groupby("class")[["min_speed", "brake_dist", "traction_m"]].median().round(1)

# %% [markdown]
# ### Team strength by corner type (car profile) and its repeatability
# Per corner, z-score of minimum speed across cars; average per team and corner class
# per event. Repeatable if a team's slow/medium/fast-corner z in odd rounds correlates
# with the same in even rounds of the season.

# %%
CM["v_z"] = CM.groupby(["year", "round", "Number"]).min_speed.transform(lambda s: (s - s.mean()) / s.std())
tc = CM.groupby(["year", "round", "Team", "class"]).v_z.mean().reset_index()
tc["half"] = np.where(tc["round"] % 2, "odd", "even")
rows = []
for cl, g in tc.groupby("class"):
    h = g.groupby(["year", "Team", "half"]).v_z.mean().unstack().dropna()
    rows.append(dict(corner_class=cl, team_seasons=len(h), odd_even_corr=round(h.odd.corr(h.even), 2)))
pd.DataFrame(rows)

# %% [markdown]
# Teams differ across corner classes (the profile), not only in overall speed?
# Remove each team's overall level per event and check the remaining class pattern.

# %%
tc["v_rel"] = tc.v_z - tc.groupby(["year", "round", "Team"]).v_z.transform("mean")
rows = []
for cl, g in tc.groupby("class"):
    h = g.groupby(["year", "Team", "half"]).v_rel.mean().unstack().dropna()
    rows.append(dict(corner_class=cl, odd_even_corr_of_profile=round(h.odd.corr(h.even), 2)))
pd.DataFrame(rows)

# %% [markdown]
# ### Braking point vs teammate (driver trait?)
# Braking distance relative to teammate at the same corner (positive = brakes earlier).
# Repeatable if a driver's mean in odd rounds correlates with even rounds.

# %%
b = CM.dropna(subset=["brake_dist"]).merge(
    CM.dropna(subset=["brake_dist"])[["year", "round", "Number", "Team", "Driver", "brake_dist"]],
    on=["year", "round", "Number", "Team"], suffixes=("", "_tm"))
b = b[b.Driver != b.Driver_tm]
b["rel"] = b.brake_dist - b.brake_dist_tm
b = b[b.rel.abs() < 60]
b["half"] = np.where(b["round"] % 2, "odd", "even")
h = b.groupby(["year", "Driver", "Driver_tm", "half"]).rel.mean().unstack().dropna()
print("braking point vs teammate, odd vs even rounds: corr", round(h.odd.corr(h.even), 2), f"(pairs {len(h)})")
print("median |difference| at a corner:", round(b.rel.abs().median(), 1), "m  (one telemetry sample ≈ 15–25 m)")

# %% [markdown]
# ## Consistency: spread of clean race laps
# Coefficient of variation of a driver's fuel-corrected clean laps in each stint
# (fuel k from notebook 03), averaged per race. Repeatable as a driver trait?

# %%
L = laps()
L = L[~L.is_testing]
L["clean"] = clean_lap_mask(L)
fits = pd.read_parquet(EDA / "fuel_k_per_race.parquet")
R = L[(L.session == "Race") & L.clean].copy()
R["k"] = R.key.map(fits.set_index("key").k).fillna(fits.k.median())
R["t"] = R.lap_s - R.k * R.LapNumber
cv = R.groupby(["year", "round", "Driver", "Team", "Stint"]).t.agg(lambda s: s.std() / s.mean() if len(s) >= 8 else np.nan)
cv = cv.dropna().groupby(["year", "round", "Driver", "Team"]).mean().rename("cv").reset_index()
cv["cv_rel"] = cv.cv - cv.groupby(["year", "round", "Team"]).cv.transform("mean")
cv["half"] = np.where(cv["round"] % 2, "odd", "even")
h = cv.groupby(["year", "Driver", "half"]).cv_rel.mean().unstack().dropna()
print("consistency vs teammate, odd vs even rounds: corr", round(h.odd.corr(h.even), 2), f"(n={len(h)})")

# %% [markdown]
# ## Dirty air: lap time when following closely
# For clean race laps, gap to the car ahead at the line (as in notebook 01). Lap time
# relative to the driver's own stint baseline (fuel-corrected median of laps with a gap
# > 3 s). Effect by gap bucket and by era (2018–21 cars, 2022–25 ground-effect cars,
# 2026 cars).

# %%
A = L[L.session == "Race"].sort_values(["key", "LapNumber", "Time"]).copy()
A["gap_ahead_s"] = A.groupby(["key", "LapNumber"]).Time.diff().dt.total_seconds()
A = A[A.clean].copy()
A["k"] = A.key.map(fits.set_index("key").k).fillna(fits.k.median())
A["t"] = A.lap_s - A.k * A.LapNumber
base = A[A.gap_ahead_s > 3].groupby(["key", "Driver", "Stint"]).t.median().rename("base")
A = A.join(base, on=["key", "Driver", "Stint"])
A["delta"] = A.t - A.base
A["bucket"] = pd.cut(A.gap_ahead_s, [0, 0.5, 1, 1.5, 2, 3, 99], labels=["<0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">3"])
A["era"] = pd.cut(A.year, [2017, 2021, 2025, 2026], labels=["2018-21", "2022-25", "2026"])
A.groupby(["era", "bucket"]).delta.median().unstack().round(3)

# %% [markdown]
# Caution: a car close behind is often faster and held up (it would lap quicker in
# free air), so part of this is "stuck behind", not aerodynamic loss. Both effects
# matter for a race prediction.
#
# ## Track evolution within a session
# Qualifying and practice: slope of clean lap times vs session time (seconds per 10
# minutes), per session, using each driver's own laps on one compound.

# %%
E = L[L.session.isin(["Practice 1", "Practice 2", "Practice 3", "Qualifying"]) & L.clean].copy()
E["t_min"] = E.LapStartTime.dt.total_seconds() / 60
E["dev"] = E.lap_s - E.groupby(["key", "Driver", "Compound"]).lap_s.transform("median")
E["tc"] = E.t_min - E.groupby(["key", "Driver", "Compound"]).t_min.transform("mean")
slope = E.groupby(["key", "session"]).apply(lambda g: 10 * (g.tc * g.dev).sum() / (g.tc ** 2).sum() if len(g) > 50 else np.nan)
slope.dropna().groupby(level=1).describe()[["count", "25%", "50%", "75%"]].round(3)

# %% [markdown]
# ## Mini-sectors
# Each fastest qualifying lap is split into 25 equal-distance segments; the fastest
# team in each segment "wins" it. Share of segments won per team in 2026 (car strengths
# along a lap). The figure shows one event.

# %%
def minisector_times(lap, n=25):
    lap = lap.sort_values("Distance")
    d = lap.Distance.to_numpy()
    t = lap.SessionTime.dt.total_seconds().to_numpy()
    edges = np.linspace(0, d.max(), n + 1)
    tt = np.interp(edges, d, t)
    return np.diff(tt)


T26 = T[T.year == 2026].merge(teams, on=["year", "round", "Driver"], how="left")
wins = []
for (y, r), g in T26.groupby(["year", "round"]):
    ms = {drv: minisector_times(lap) for drv, lap in g.groupby("Driver")}
    df = pd.DataFrame(ms).T
    team_of = g.drop_duplicates("Driver").set_index("Driver").Team
    best_team = df.idxmin().map(team_of)
    wins.append(best_team.value_counts(normalize=True).rename(r))
W = pd.concat(wins, axis=1).fillna(0).T
W.mean().sort_values(ascending=False).round(3)

# %% [markdown]
# ## Starts: 0–100 and 0–200 km/h
# From race lap-1 car data (loaded from the cache for 2025 and 2026), time from the
# first movement to 100 and 200 km/h. Compared with positions gained on lap 1.

# %%
import sys
sys.path.insert(0, str(EDA.parents[2] / "scripts"))
import build_processed as bp

ff1 = bp._setup()
rows = []
for y in (2025, 2026):
    for r in sorted(L[(L.year == y) & (L.session == "Race")]["round"].unique()):
        try:
            s = ff1.get_session(int(y), int(r), "Race")
            s.load(laps=True, telemetry=True, weather=False, messages=False)
        except Exception as e:  # noqa: BLE001
            continue
        for drv in s.drivers:
            try:
                lap = s.laps.pick_drivers(drv).pick_laps(1).iloc[0]
                car = lap.get_car_data()
            except Exception:  # noqa: BLE001
                continue
            t = car.SessionTime.dt.total_seconds().to_numpy()
            v = car.Speed.to_numpy()
            mv = np.argmax(v > 5)
            if v[mv] <= 5:
                continue
            def reach(x):
                k = np.argmax(v >= x)
                return t[k] - t[mv] if v[k] >= x else np.nan
            rows.append(dict(year=y, round=r, DriverNumber=drv, Driver=lap.Driver, Team=lap.Team,
                             t100=reach(100), t200=reach(200)))
ST = pd.DataFrame(rows)
ST = ST[(ST.t100 > 1.5) & (ST.t100 < 6)]
ST.to_parquet(EDA / "starts.parquet", index=False)
ST.groupby("year")[["t100", "t200"]].median().round(2)

# %%
res = table("results")
fin = res[res.session == "Race"][["year", "round", "Abbreviation", "GridPosition"]]
l1 = L[(L.session == "Race") & (L.LapNumber == 1)][["year", "round", "Driver", "Position"]]
S = ST.merge(fin, left_on=["year", "round", "Driver"], right_on=["year", "round", "Abbreviation"]).merge(
    l1, on=["year", "round", "Driver"])
S = S[S.GridPosition > 0]
S["gain"] = S.GridPosition - S.Position
S["t100_rel"] = S.t100 - S.groupby(["year", "round"]).t100.transform("median")
print("corr(0-100 time vs field, lap-1 gain):", round(S.t100_rel.corr(S.gain), 2), f"(n={len(S)})")
S.groupby(["year", "Team"]).t100_rel.median().unstack(0).round(2)

# %% [markdown]
# ## DRS, Active Aero and Overtake Mode (2026)
# The car data still has a `DRS` column in 2026. Its values, compared with 2025, and
# the 2026 race control messages that mention Overtake Mode or aero.

# %%
T25 = telemetry_fastest(("Race",), years=[2025, 2026])
print(T25.groupby("year").DRS.value_counts().unstack(fill_value=0))
rcm = table("race_control")
m26 = rcm[(rcm.year == 2026) & rcm.Message.str.contains("OVERTAKE|AERO|STRAIGHT MODE|DRS", case=False, na=False)]
m26.Message.str.replace(r"\d+", "#", regex=True).value_counts().head(15)
