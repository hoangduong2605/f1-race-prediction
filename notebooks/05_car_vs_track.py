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
# # 05 · Car vs track, circuit groups, sprint and testing signals
#
# Checks formulas 11–13 of the plan:
#
# * **11** car top-speed character × how power-sensitive a circuit is.
# * **12** k-means groups of circuits from qualifying telemetry.
# * **13** how much sprint results and pre-season testing tell about the race / season.

# %%
import glob
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from eda_common import PROC, laps, savefig, spearman, table, with_circuit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

# %% [markdown]
# ## Circuit profile from qualifying telemetry
# Fastest qualifying lap of the 5 quickest drivers at every event; per lap:
# mean speed, share of distance at full throttle (≥ 98%), share below 150 km/h,
# top speed, number of heavy braking zones (≥ 80 km/h shed under braking), and the
# number of corners from the circuit info.

# %%
files = [f for f in glob.glob(str(PROC / "telemetry_fastest/year=*/*.parquet")) if f.endswith("_Qualifying.parquet")]
T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
Lq = laps()
Lq = Lq[Lq.session == "Qualifying"].groupby(["year", "round", "Driver"]).lap_s.min().reset_index()
Lq["rank"] = Lq.groupby(["year", "round"]).lap_s.rank()
top5 = Lq[Lq["rank"] <= 5][["year", "round", "Driver"]]
T = T.merge(top5, on=["year", "round", "Driver"])


def lap_profile(g):
    g = g.sort_values("Distance")
    d = g.Distance.diff().fillna(0).clip(lower=0)
    total = d.sum()
    brake = g.Brake.astype(bool).to_numpy()
    sp = g.Speed.to_numpy()
    zones, i = 0, 0
    while i < len(brake):
        if brake[i]:
            j = i
            while j < len(brake) and brake[j]:
                j += 1
            if sp[i] - sp[min(j, len(sp) - 1)] >= 80:
                zones += 1
            i = j
        else:
            i += 1
    return pd.Series(dict(mean_speed=np.average(g.Speed, weights=d) if total else np.nan,
                          full_throttle=(d * (g.Throttle >= 98)).sum() / total,
                          slow_share=(d * (g.Speed < 150)).sum() / total,
                          top_speed=g.Speed.max(), heavy_brakes=zones, length_m=total))


prof = T.groupby(["year", "round", "Driver"]).apply(lap_profile).reset_index()
prof = with_circuit(prof.groupby(["year", "round"]).median(numeric_only=True).reset_index())
corners = table("corners").groupby(["year", "round"]).Number.nunique().rename("corners")
prof = prof.join(corners, on=["year", "round"])
prof.groupby("year")[["mean_speed", "full_throttle", "top_speed"]].median().round(2)

# %% [markdown]
# 2026 cars are a new generation (less downforce, active aero, half the power from the
# battery), so circuit features are standardised **within each season** before they
# are averaged per circuit.

# %%
FEATS = ["mean_speed", "full_throttle", "slow_share", "top_speed", "heavy_brakes", "corners"]
z = prof.copy()
z[FEATS] = z.groupby("year")[FEATS].transform(lambda s: (s - s.mean()) / s.std())
circ = z.groupby("circuit_id")[FEATS].mean().dropna()
X = StandardScaler().fit_transform(circ)
rows = []
for k in range(3, 8):
    km = KMeans(k, n_init=50, random_state=0).fit(X)
    rows.append(dict(k=k, silhouette=round(silhouette_score(X, km.labels_), 3), inertia=round(km.inertia_, 1)))
pd.DataFrame(rows)

# %%
K = 5
km = KMeans(K, n_init=50, random_state=0).fit(X)
circ["group"] = km.labels_
for g, d in circ.groupby("group"):
    print(f"group {g}: {', '.join(d.index)}")
circ.groupby("group")[FEATS].mean().round(2)

# %% [markdown]
# Stability: re-run k-means on each half of the seasons (2018–2021 vs 2022–2026) and
# measure how often two circuits that share a group in one half also share it in the
# other (pair agreement, adjusted Rand index).

# %%
from sklearn.metrics import adjusted_rand_score

halves = {}
for name, yrs in (("2018-21", range(2018, 2022)), ("2022-26", range(2022, 2027))):
    c = z[z.year.isin(yrs)].groupby("circuit_id")[FEATS].mean().dropna()
    halves[name] = pd.Series(KMeans(K, n_init=50, random_state=0).fit_predict(StandardScaler().fit_transform(c)), c.index)
common = halves["2018-21"].index.intersection(halves["2022-26"].index)
print(f"{len(common)} circuits in both halves; adjusted Rand index:",
      round(adjusted_rand_score(halves["2018-21"][common], halves["2022-26"][common]), 2))

# %% [markdown]
# ## 11 · Car top speed × power-sensitive circuits
# Team top-speed character = the team's median qualifying SpeedST z-score over the
# season. Track-specific pace = team qualifying % gap at the event minus the team's
# season median gap (negative = better than usual). If straight-line cars gain at
# high full-throttle circuits, the product (top-speed z × circuit full-throttle z) is
# negatively correlated with the track-specific pace.

# %%
Lall = laps()
q = Lall[Lall.session == "Qualifying"]
st = q.groupby(["year", "round", "Team"]).SpeedST.max().reset_index()
st["st_z"] = st.groupby(["year", "round"]).SpeedST.transform(lambda s: (s - s.mean()) / s.std())
team_st = st.groupby(["year", "Team"]).st_z.median().rename("team_st_z")
tp = q.groupby(["year", "round", "Team"]).lap_s.min().reset_index()
tp["gap"] = 100 * (tp.lap_s / tp.groupby(["year", "round"]).lap_s.transform("min") - 1)
tp = tp[tp.gap < 5]
tp["gap_rel"] = tp.gap - tp.groupby(["year", "Team"]).gap.transform("median")
tp = tp.join(team_st, on=["year", "Team"]).merge(z[["year", "round", "full_throttle"]], on=["year", "round"])
tp["interaction"] = tp.team_st_z * tp.full_throttle
print("corr(interaction, track-specific pace):", round(tp.interaction.corr(tp.gap_rel), 3), f"(n={len(tp)})")
tp.groupby("year").apply(lambda g: round(g.interaction.corr(g.gap_rel), 3)).rename("corr by season")

# %% [markdown]
# ## 13a · Sprint weekends: how close is the sprint to the race?
# Rank correlation with the race finishing order at sprint weekends (2021–2026), for the
# sprint result and for the main qualifying result.

# %%
res = table("results")
race = res[res.session == "Race"][["year", "round", "Abbreviation", "Position"]]
spr_name = {}  # FastF1 names the 2021 sprint races "Sprint" too
rows = []
for (y, r), g in race.groupby(["year", "round"]):
    s = res[(res.year == y) & (res["round"] == r) & (res.session == spr_name.get(y, "Sprint"))]
    if s.empty:
        continue
    qn = "Sprint Qualifying" if y >= 2024 else ("Sprint Shootout" if y == 2023 else None)
    m = g.merge(s[["Abbreviation", "Position"]], on="Abbreviation", suffixes=("", "_sprint")).dropna()
    row = dict(year=y, round=r, sprint_vs_race=spearman(m.Position_sprint, m.Position))
    qq = res[(res.year == y) & (res["round"] == r) & (res.session == "Qualifying")]
    m2 = g.merge(qq[["Abbreviation", "Position"]], on="Abbreviation", suffixes=("", "_q")).dropna()
    row["quali_vs_race"] = spearman(m2.Position_q, m2.Position)
    rows.append(row)
sp = pd.DataFrame(rows)
print(f"{len(sp)} sprint weekends")
sp.groupby("year")[["sprint_vs_race", "quali_vs_race"]].median().round(2)

# %% [markdown]
# ## 13b · Pre-season testing vs the season
# For each test (2020–2026), team pace = best lap and long-run median (≥ 6 consecutive
# clean laps, compound-adjusted as in notebook 03) over all test days. Compared with
# the team's average qualifying gap in the first 5 races and over the season.

# %%
T = Lall[Lall.is_testing].copy()
if T.empty:
    print("no testing data processed yet")
else:
    best = T.groupby(["year", "Team"]).lap_s.min().reset_index()
    best["test_best_pct"] = 100 * (best.lap_s / best.groupby("year").lap_s.transform("min") - 1)
    from eda_common import clean_lap_mask
    T["clean"] = clean_lap_mask(T)
    C = T[T.clean].sort_values(["key", "Driver", "Stint", "LapNumber"]).copy()
    C["run"] = (C.groupby(["key", "Driver", "Stint"]).LapNumber.diff() != 1).cumsum()
    C = C[C.groupby("run").lap_s.transform("size") >= 6]
    runs = C.groupby(["year", "key", "Team", "run", "Compound"]).lap_s.median().reset_index()
    off = runs.groupby(["year", "Compound"]).lap_s.median()
    off = off - off.groupby(level=0).transform("min")
    runs["adj"] = runs.lap_s - [off.get((y, c), 0) for y, c in zip(runs.year, runs.Compound)]
    lr = runs.groupby(["year", "Team"]).adj.quantile(0.25).reset_index()
    lr["test_lr_pct"] = 100 * (lr.adj / lr.groupby("year").adj.transform("min") - 1)
    season = tp.groupby(["year", "Team"]).gap.median().rename("season_gap")
    first5 = tp[tp["round"] <= 5].groupby(["year", "Team"]).gap.median().rename("first5_gap")
    tt = best.merge(lr, on=["year", "Team"], how="outer").join(season, on=["year", "Team"]).join(first5, on=["year", "Team"])
    rows = []
    for y, g in tt.groupby("year"):
        g = g.dropna(subset=["season_gap"])
        rows.append(dict(year=y, teams=len(g),
                         best_vs_first5=spearman(g.test_best_pct, g.first5_gap),
                         longrun_vs_first5=spearman(g.test_lr_pct, g.first5_gap),
                         best_vs_season=spearman(g.test_best_pct, g.season_gap),
                         longrun_vs_season=spearman(g.test_lr_pct, g.season_gap)))
    display(pd.DataFrame(rows).round(2))
