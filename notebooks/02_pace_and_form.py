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
# # 02 · Qualifying pace, race pace and driver form
#
# Checks formulas 1 and 4 and the form index of the plan:
#
# * **Qualifying pace** = best lap % slower than pole; ideal lap; teammate gap.
# * **Race pace** = median clean lap % slower than the fastest driver.
# * Are these repeatable from one race to the next (signal) or mostly noise?
# * **Form index**: EWMA with half-life h = 4 races. Which h predicts the next race best?

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import clean_lap_mask, laps, savefig, spearman, table

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

L = laps()
L = L[~L.is_testing]
L["clean"] = clean_lap_mask(L)
res = table("results")

# %% [markdown]
# ## Qualifying pace (formula 1)

# %%
Q = L[L.session == "Qualifying"].dropna(subset=["lap_s"])
Q = Q[~Q.Deleted.fillna(False).astype(bool)]
best = Q.groupby(["year", "round", "Driver", "Team"]).agg(
    best=("lap_s", "min"), s1=("Sector1_s", "min"), s2=("Sector2_s", "min"), s3=("Sector3_s", "min")
).reset_index()
best["ideal"] = best.s1 + best.s2 + best.s3
best["quali_pct"] = 100 * (best.best / best.groupby(["year", "round"]).best.transform("min") - 1)
best["ideal_gain"] = best.best - best.ideal
print("ideal lap vs best lap (s): median", round(best.ideal_gain.median(), 3),
      "| 90th pct", round(best.ideal_gain.quantile(.9), 3))
best.groupby("year").quali_pct.describe()[["50%", "75%", "max"]].round(2)

# %% [markdown]
# Wet or interrupted sessions produce large % gaps (a driver who did not set a lap in
# Q3 conditions). For features, cap or use rank within the session.
#
# ### Teammate gap
# Gap to teammate in the same car: positive = slower. Each pair is compared on the
# best lap of the last segment both drivers reached (Q1/Q2/Q3 from the results table),
# so a driver knocked out in Q1 is not compared with a Q3 lap.

# %%
r = res[res.session == "Qualifying"][["year", "round", "Abbreviation", "TeamName", "Q1", "Q2", "Q3"]].copy()
for q in ("Q1", "Q2", "Q3"):
    r[q] = r[q].dt.total_seconds()
pairs = r.merge(r, on=["year", "round", "TeamName"], suffixes=("", "_tm"))
pairs = pairs[pairs.Abbreviation != pairs.Abbreviation_tm]


def common_gap(row):
    for q in ("Q3", "Q2", "Q1"):
        a, b = row[q], row[q + "_tm"]
        if pd.notna(a) and pd.notna(b):
            return 100 * (a / b - 1)
    return np.nan


pairs["tm_gap_pct"] = pairs.apply(common_gap, axis=1)
tm = pairs.dropna(subset=["tm_gap_pct"])
tm = tm[tm.tm_gap_pct.abs() < 3]  # > 3% = crash, wet change, or no real lap
print(len(tm), "driver-race teammate comparisons; median |gap|", round(tm.tm_gap_pct.abs().median(), 3), "%")

# %% [markdown]
# ### Repeatability
# Correlation between a driver's average teammate gap in odd rounds and in even rounds
# of the same season (same teammate). High = the gap measures the driver, not luck.

# %%
tm["half"] = np.where(tm["round"] % 2, "odd", "even")
h = tm.groupby(["year", "Abbreviation", "Abbreviation_tm", "half"]).tm_gap_pct.median().unstack().dropna()
print("teammate quali gap, odd vs even rounds: pearson", round(h.odd.corr(h.even), 2),
      "| spearman", round(spearman(h.odd, h.even), 2), f"| pairs: {len(h)}")

# %% [markdown]
# ## Race pace (formula 4)

# %%
R = L[(L.session == "Race") & L.clean]
rp = R.groupby(["year", "round", "Driver", "Team"]).agg(med=("lap_s", "median"), n=("lap_s", "size")).reset_index()
rp = rp[rp.n >= 10]
rp["race_pct"] = 100 * (rp.med / rp.groupby(["year", "round"]).med.transform("min") - 1)
fin = res[res.session == "Race"][["year", "round", "Abbreviation", "Position", "GridPosition"]]
rp = rp.merge(fin, left_on=["year", "round", "Driver"], right_on=["year", "round", "Abbreviation"], how="left")
rows = []
for (y, rr), g in rp.groupby(["year", "round"]):
    g = g.dropna(subset=["Position"])
    if len(g) >= 10:
        rows.append(dict(year=y, pace_vs_finish=spearman(g.race_pct, g.Position),
                         grid_vs_finish=spearman(g.GridPosition, g.Position)))
pd.DataFrame(rows).groupby("year").median().round(2)

# %% [markdown]
# Race pace explains the finishing order about as well as or better than the grid,
# even though it ignores starts, pit stops and incidents: it is a cleaner signal of
# car + driver speed.
#
# ### Race-pace teammate gap: repeatability

# %%
rp2 = rp.merge(rp, on=["year", "round", "Team"], suffixes=("", "_tm"))
rp2 = rp2[rp2.Driver != rp2.Driver_tm]
rp2["tm_race_pct"] = 100 * (rp2.med / rp2.med_tm - 1)
rp2 = rp2[rp2.tm_race_pct.abs() < 3]
rp2["half"] = np.where(rp2["round"] % 2, "odd", "even")
h2 = rp2.groupby(["year", "Driver", "Driver_tm", "half"]).tm_race_pct.median().unstack().dropna()
print("teammate race-pace gap, odd vs even rounds: pearson", round(h2.odd.corr(h2.even), 2),
      "| spearman", round(spearman(h2.odd, h2.even), 2), f"| pairs: {len(h2)}")

# %% [markdown]
# ## Form index: which EWMA half-life predicts the next race?
# Per-race score S (simplified for this check) = minus the mean of the z-scored
# qualifying teammate gap and race-pace teammate gap (higher = better than teammate).
# For each driver, predict the next race's S with the EWMA of past S for
# h ∈ {1, 2, 3, 4, 6, 8, 12, ∞ (season mean)} and the "same as last race" baseline.
# Score: correlation between prediction and actual S. Only within one season and one
# team, so a change of car does not mix in.

# %%
qg = tm.groupby(["year", "round", "Abbreviation"]).tm_gap_pct.mean().rename("q")
rg = rp2.groupby(["year", "round", "Driver"]).tm_race_pct.mean().rename("r")
rg.index = rg.index.set_names(["year", "round", "Abbreviation"])
S = pd.concat([qg, rg], axis=1)
S = -(S - S.groupby(level=[0, 1]).transform("mean")) / S.groupby(level=[0, 1]).transform("std")
S["S"] = S[["q", "r"]].mean(axis=1)
S = S.reset_index().sort_values(["year", "Abbreviation", "round"])


def ewm_pred(s: pd.Series, h):
    past = s.shift(1)
    if h == np.inf:
        return past.expanding().mean()
    return past.ewm(halflife=h, min_periods=1).mean()


rows = []
for h in (1, 2, 3, 4, 6, 8, 12, np.inf):
    pred = S.groupby(["year", "Abbreviation"]).S.transform(lambda s: ewm_pred(s, h))
    ok = pred.notna() & S.S.notna()
    rows.append(dict(half_life=h, corr=round(np.corrcoef(pred[ok], S.S[ok])[0, 1], 3), n=int(ok.sum())))
last = S.groupby(["year", "Abbreviation"]).S.shift(1)
ok = last.notna() & S.S.notna()
rows.append(dict(half_life="last race", corr=round(np.corrcoef(last[ok], S.S[ok])[0, 1], 3), n=int(ok.sum())))
hl = pd.DataFrame(rows)
hl

# %%
fig, ax = plt.subplots(figsize=(6, 3.2))
num = hl[hl.half_life.apply(lambda v: isinstance(v, (int, float)) and np.isfinite(v))]
ax.plot(num.half_life.astype(float), num["corr"], marker="o")
ax.axhline(hl[hl.half_life == np.inf]["corr"].iloc[0], ls="--", c="gray", label="season mean")
ax.axhline(hl[hl.half_life == "last race"]["corr"].iloc[0], ls=":", c="red", label="last race")
ax.set(xlabel="EWMA half-life (races)", ylabel="corr with next race S", title="Form index half-life")
ax.legend()
savefig(fig, "02_form_halflife")

# %% [markdown]
# ### Does a trend term help? (Step 3 of the form model)
# Prediction = EWMA(h) + φ · slope of S over the last 5 races, for several φ.
# φ = 0 is the plain EWMA.

# %%
def slope5(s: pd.Series) -> pd.Series:
    past = s.shift(1)
    return past.rolling(5, min_periods=3).apply(lambda w: np.polyfit(np.arange(len(w)), w, 1)[0], raw=True)


H = 6
base = S.groupby(["year", "Abbreviation"]).S.transform(lambda s: ewm_pred(s, H))
tr = S.groupby(["year", "Abbreviation"]).S.transform(slope5)
rows = []
for phi in (0, 0.25, 0.5, 1.0, 2.0):
    pred = base + phi * tr.fillna(0)
    ok = pred.notna() & S.S.notna() & tr.notna()
    rows.append(dict(phi=phi, corr=round(np.corrcoef(pred[ok], S.S[ok])[0, 1], 4), n=int(ok.sum())))
pd.DataFrame(rows)
