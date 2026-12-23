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
# # 08 · 2026 power units: clipping, top speed, acceleration
#
# In 2026 about half of the power is electric. When the battery runs low on a straight
# the car "clips": the driver is at full throttle but the car stops accelerating or
# slows down. The plan treats clipping as one of the main engine signals. Here:
#
# * how clipping shows in the telemetry, 2025 vs 2026;
# * clipping, top speed and high-speed acceleration per team and per power-unit maker;
# * separating engine from aero: acceleration at high speed after removing what the
#   car's downforce level (fast-corner speed) explains;
# * whether the PU ranking is stable through the season.

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import EDA, laps, savefig, spearman, telemetry_fastest

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

PU_2026 = {"Mercedes": "Mercedes", "McLaren": "Mercedes", "Williams": "Mercedes", "Alpine": "Mercedes",
           "Ferrari": "Ferrari", "Haas F1 Team": "Ferrari", "Cadillac": "Ferrari",
           "Aston Martin": "Honda", "Red Bull Racing": "Red Bull Ford", "Racing Bulls": "Red Bull Ford",
           "Audi": "Audi"}
teams = laps()[["year", "round", "Driver", "Team"]].drop_duplicates()

# %% [markdown]
# ## Straights at full throttle
# A straight = a run of ≥ 300 m with throttle ≥ 98%. On each straight:
# * **peak** = highest speed; **end** = speed at the end of the full-throttle run;
# * **clip_kmh** = peak − end (speed given up while still at full throttle);
# * **clip_m** = metres at full throttle with speed falling, above 200 km/h.

# %%
def straights(lap: pd.DataFrame, min_len=300):
    lap = lap.sort_values("Distance")
    d, v, th = lap.Distance.to_numpy(), lap.Speed.to_numpy(), lap.Throttle.to_numpy()
    full = th >= 98
    out, i = [], 0
    while i < len(full):
        if not full[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(full) and full[j + 1]:
            j += 1
        if d[j] - d[i] >= min_len:
            seg_v, seg_d = v[i:j + 1], d[i:j + 1]
            dv = np.diff(seg_v)
            falling = (dv < 0) & (seg_v[1:] > 200)
            k200 = np.argmax(seg_v >= 200)
            k280 = np.argmax(seg_v >= 280)
            t = lap.SessionTime.dt.total_seconds().to_numpy()[i:j + 1]
            out.append(dict(start_m=seg_d[0], length_m=seg_d[-1] - seg_d[0], peak=seg_v.max(),
                            end=seg_v[-1], clip_kmh=seg_v.max() - seg_v[-1],
                            clip_m=float(np.diff(seg_d)[falling].sum()),
                            t_200_280=(t[k280] - t[k200]) if seg_v[k200] >= 200 and seg_v[k280] >= 280 and k280 > k200 else np.nan))
        i = j + 1
    return pd.DataFrame(out)


T = telemetry_fastest(("Qualifying", "Race"), years=[2025, 2026])
T["session"] = T.key.str.split("/").str[-1]
rows = []
for (y, r, s, drv), lap in T.groupby(["year", "round", "session", "Driver"]):
    st = straights(lap)
    if len(st):
        rows.append(st.assign(year=y, round=r, session=s, Driver=drv))
SG = pd.concat(rows, ignore_index=True).merge(teams, on=["year", "round", "Driver"], how="left")
SG["pu"] = np.where(SG.year == 2026, SG.Team.map(PU_2026), None)
SG.to_parquet(EDA / "straights_2025_2026.parquet", index=False)
SG.groupby(["year", "session"])[["clip_kmh", "clip_m", "peak"]].median().round(1)

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
for y, c in ((2025, "#4C72B0"), (2026, "#C44E52")):
    ax.hist(SG[(SG.year == y) & (SG.session == "Qualifying")].clip_kmh.clip(0, 60), bins=60, alpha=.6, label=str(y), color=c)
ax.set(xlabel="speed given up at full throttle on a straight (km/h)", ylabel="straights",
       title="Clipping on fastest qualifying laps, 2025 vs 2026")
ax.legend()
savefig(fig, "08_clipping_hist")

# %% [markdown]
# ### Example: speed trace of the longest straight, one 2026 qualifying lap

# %%
ex = SG[(SG.year == 2026) & (SG.session == "Qualifying")].sort_values("clip_kmh").iloc[-1]
lap = T[(T.year == ex.year) & (T["round"] == ex["round"]) & (T.session == "Qualifying") & (T.Driver == ex.Driver)].sort_values("Distance")
seg = lap[(lap.Distance >= ex.start_m - 200) & (lap.Distance <= ex.start_m + ex.length_m + 200)]
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(seg.Distance, seg.Speed, label="speed (km/h)")
ax2 = ax.twinx()
ax2.plot(seg.Distance, seg.Throttle, color="gray", alpha=.5, label="throttle %")
ax.set(xlabel="distance (m)", ylabel="km/h", title=f"2026 R{int(ex['round'])} {ex.Driver}: {ex.clip_kmh:.0f} km/h lost at full throttle")
savefig(fig, "08_clipping_example")

# %% [markdown]
# ## Per team and per power-unit maker (2026)
# Per event: team median over its two drivers' fastest qualifying laps of
# total clip_m per lap, mean clip_kmh on the longest two straights, and median
# 200→280 km/h time. Ranked within the event, then averaged over the season.

# %%
Q26 = SG[(SG.year == 2026) & (SG.session == "Qualifying")]
per_lap = Q26.groupby(["round", "Team", "pu", "Driver"]).agg(
    clip_m=("clip_m", "sum"),
    clip_kmh=("clip_kmh", lambda s: s.nlargest(2).mean()),
    t_acc=("t_200_280", "median"), peak=("peak", "max")).reset_index()
team_ev = per_lap.groupby(["round", "Team", "pu"]).median(numeric_only=True).reset_index()
for c in ("clip_m", "clip_kmh", "t_acc", "peak"):
    team_ev[c + "_z"] = team_ev.groupby("round")[c].transform(lambda s: (s - s.mean()) / s.std())
season = team_ev.groupby(["pu", "Team"])[["clip_m", "clip_kmh", "t_acc", "peak", "clip_m_z", "t_acc_z", "peak_z"]].mean()
season.sort_values("clip_m_z").round(2)

# %%
season.groupby(level=0).mean().sort_values("clip_m_z").round(2)

# %% [markdown]
# ## Separating engine from aero
# High-speed acceleration depends on power and on drag. A high-downforce car is
# usually draggier. Proxy for downforce: the team's minimum-speed z in fast corners
# (notebook 06). Regress acceleration z on that proxy across team-events; the residual
# is the part the aero level does not explain — a cleaner engine signal.

# %%
CM = pd.read_parquet(EDA / "corner_metrics.parquet")
CM["v_z"] = CM.groupby(["year", "round", "Number"]).min_speed.transform(lambda s: (s - s.mean()) / s.std())
fast = CM[(CM.year == 2026) & (CM["class"] == "fast")].groupby(["round", "Team"]).v_z.mean().rename("fast_corner_z")
X = team_ev.join(fast, on=["round", "Team"]).dropna(subset=["fast_corner_z", "t_acc_z"])
b = np.polyfit(X.fast_corner_z, X.t_acc_z, 1)
X["acc_resid"] = X.t_acc_z - np.polyval(b, X.fast_corner_z)
print(f"slope of acceleration z on fast-corner z: {b[0]:.2f} (positive = more downforce, slower acceleration)")
X.groupby("pu")[["t_acc_z", "acc_resid", "clip_m_z"]].mean().sort_values("acc_resid").round(2)

# %% [markdown]
# ### Is the PU ranking stable through the season?
# Rank correlation of PU-maker averages between the first and second half of 2026, and
# a team-level odd/even round check.

# %%
X["half"] = np.where(X["round"] <= X["round"].median(), "first", "second")
for col in ("acc_resid", "clip_m_z", "peak_z"):
    h = X.groupby(["pu", "half"])[col].mean().unstack()
    t = X.assign(oe=np.where(X["round"] % 2, "odd", "even")).groupby(["Team", "oe"])[col].mean().unstack()
    print(f"{col:10s} PU first vs second half: spearman {spearman(h['first'], h['second']):.2f} | "
          f"team odd vs even: corr {t.odd.corr(t.even):.2f}")

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
roll = X.groupby(["pu", "round"]).acc_resid.mean().unstack(0).rolling(4, min_periods=2).mean()
roll.plot(ax=ax)
ax.axhline(0, c="gray", lw=.8)
ax.set(xlabel="2026 round", ylabel="acceleration z (aero-adjusted), lower = faster",
       title="Power-unit signal through 2026 (4-race rolling mean)")
savefig(fig, "08_pu_trend")
