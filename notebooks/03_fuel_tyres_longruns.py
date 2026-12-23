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
# # 03 · Fuel effect, tyre degradation and practice long runs
#
# Checks formulas 2 and 3 of the plan:
#
# * **Fuel effect k** (seconds per lap gained as fuel burns). The plan assumed
#   0.03–0.06 s/lap. Within one stint, fuel load and tyre age both grow by one per lap,
#   so they cannot be separated there. Across the stints of a race they can: tyre age
#   resets at a pit stop, lap number does not. Per race we fit
#   `lap_time = driver + k · lap + compound offset + β_compound · tyre_age`.
# * **Tyre degradation β** per stint, on fuel-corrected times.
# * **Practice long-run pace**: does it predict race pace at the same event better
#   than qualifying pace does?

# %%
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import EDA, clean_lap_mask, laps, savefig, spearman, table, with_circuit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

L = laps()
L = L[~L.is_testing]
L["clean"] = clean_lap_mask(L)
SLICKS = ["SOFT", "MEDIUM", "HARD", "SUPERSOFT", "ULTRASOFT", "HYPERSOFT", "SUPERHARD"]

# %% [markdown]
# ## Fuel effect k, one regression per dry race
# Dry race = no intermediate or wet tyre laps. Laps: clean, slick, Race sessions only
# (sprints are too short for pit stops to reset tyre age).

# %%
race = L[(L.session == "Race") & L.clean & L.Compound.isin(SLICKS)].copy()
wet_races = L[(L.session == "Race") & L.Compound.isin(["INTERMEDIATE", "WET"])].key.unique()
race = race[~race.key.isin(wet_races)]


def fit_race(g: pd.DataFrame):
    g = g.dropna(subset=["lap_s", "TyreLife", "LapNumber"])
    if len(g) < 200 or g.Compound.nunique() < 1 or g.Stint.nunique() < 2:
        return None
    X = [np.ones(len(g)), g.LapNumber.to_numpy(float)]
    names = ["const", "k"]
    for d in sorted(g.Driver.unique())[1:]:
        X.append((g.Driver == d).to_numpy(float)); names.append(f"drv_{d}")
    comps = sorted(g.Compound.unique())
    for c in comps[1:]:
        X.append((g.Compound == c).to_numpy(float)); names.append(f"off_{c}")
    for c in comps:
        X.append(((g.Compound == c) * g.TyreLife).to_numpy(float)); names.append(f"deg_{c}")
    X = np.column_stack(X).astype(float)
    y = g.lap_s.to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    except np.linalg.LinAlgError:
        return None
    # one robust pass: drop |residual| > 3 MAD and refit
    res = y - X @ beta
    keep = np.abs(res - np.median(res)) < 3 * 1.4826 * np.median(np.abs(res - np.median(res)))
    try:
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    except np.linalg.LinAlgError:
        return None
    res = y[keep] - X[keep] @ beta
    sigma2 = res @ res / (keep.sum() - X.shape[1])
    cov = sigma2 * np.linalg.pinv(X[keep].T @ X[keep])
    out = dict(zip(names, beta))
    out["k_se"] = float(np.sqrt(cov[1, 1]))
    out["n"] = int(keep.sum())
    out["median_lap"] = float(np.median(y))
    return pd.Series(out)


rows = []
for (key, y, r, ev), g in race.groupby(["key", "year", "round", "event"]):
    f = fit_race(g)
    if f is not None:
        rows.append(dict(key=key, year=y, round=r, event=ev, **f[["k", "k_se", "n", "median_lap"]].to_dict(),
                         **{c: f[c] for c in f.index if c.startswith("deg_")}))
fits = pd.DataFrame(rows)
print(f"{race.key.nunique() - len(fits)} dry races not fitted (too few laps, no stop, or no solution)")
fits["k_pct"] = 100 * fits.k / fits.median_lap  # % of lap time per lap
print(len(fits), "dry races fitted")
fits[["k", "k_se", "k_pct"]].describe().round(4)

# %% [markdown]
# A negative k means laps get faster as fuel burns. Track rubbering-in also makes laps
# faster through a race and cannot be told apart from fuel here, so k is the combined
# "lap-to-lap improvement" of the race. That is the quantity the long-run correction
# needs anyway (practice long runs also run on a rubbering track).

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
axes[0].hist(fits.k, bins=40, color="#4C72B0")
axes[0].axvspan(-0.06, -0.03, color="orange", alpha=0.25, label="plan assumption")
axes[0].set(xlabel="k (s per lap)", ylabel="races", title="Fuel + track effect per race")
axes[0].legend()
by_year = fits.groupby("year").k.median()
axes[1].bar(by_year.index.astype(str), by_year.values, color="#55A868")
axes[1].set(ylabel="median k (s/lap)", title="By season")
savefig(fig, "03_fuel_k")
fits.groupby("year")[["k", "k_pct"]].median().round(4)

# %% [markdown]
# ### Does k depend on the circuit?
# Fuel burned per lap scales with lap length, so k per lap should scale with lap
# time. If k as a share of lap time is stable across circuits, one number per season
# (in %/lap) is enough; otherwise use a circuit value shrunk towards the season value.

# %%
fits_c = with_circuit(fits)
per_circuit = fits_c.groupby("circuit_id").agg(races=("k", "size"), k=("k", "median"),
                                              k_pct=("k_pct", "median")).sort_values("k")
print("spread of k across circuits (s/lap): IQR",
      round(per_circuit.k.quantile(.75) - per_circuit.k.quantile(.25), 4),
      "| spread of k_pct (%/lap): IQR",
      round(per_circuit.k_pct.quantile(.75) - per_circuit.k_pct.quantile(.25), 4))
# share of between-race variance explained by circuit (one-way ANOVA style)
grand = fits_c.k_pct.mean()
ss_tot = ((fits_c.k_pct - grand) ** 2).sum()
ss_between = fits_c.groupby("circuit_id").k_pct.apply(lambda s: len(s) * (s.mean() - grand) ** 2).sum()
print(f"circuit explains {ss_between / ss_tot:.0%} of the variance of k_pct")
per_circuit

# %% [markdown]
# ## Tyre degradation β per stint
# Fuel-correct every clean lap with the race's own k (or the season median when the
# race could not be fitted), then fit a straight line of corrected time on tyre age in
# each stint with ≥ 6 clean laps.

# %%
k_race = fits.set_index("key").k
k_season = fits.groupby("year").k.median()
rl = L[L.is_race & L.clean & L.Compound.isin(SLICKS) & ~L.key.isin(wet_races)].copy()
rl["k"] = rl.key.map(k_race).fillna(rl.year.map(k_season))
rl["t_corr"] = rl.lap_s - rl.k * (rl.LapNumber - 1)  # fuel-corrected to lap 1 load


def stint_slope(g):
    if len(g) < 6 or g.TyreLife.nunique() < 4:
        return np.nan
    return np.polyfit(g.TyreLife, g.t_corr, 1)[0]


deg = (rl.groupby(["key", "year", "round", "session", "Driver", "Team", "Stint", "Compound"])
       .apply(stint_slope).rename("beta").dropna().reset_index())
deg = deg[deg.session == "Race"]
print(len(deg), "race stints with ≥ 6 clean laps")
deg.groupby("Compound").beta.describe()[["count", "25%", "50%", "75%"]].round(3)

# %% [markdown]
# ### Is β a team property (repeatable), or noise?
# Split each season's races into odd and even rounds; correlate a team's median β
# (relative to the race median, to remove circuit and weather) between the two halves.
# A clearly positive correlation means β carries a real team signal.

# %%
deg["beta_rel"] = deg.beta - deg.groupby("key").beta.transform("median")
deg["half"] = np.where(deg["round"] % 2, "odd", "even")
team_half = deg.groupby(["year", "Team", "half"]).beta_rel.median().unstack()
rows = []
for y, g in team_half.groupby(level=0):
    g = g.dropna()
    if len(g) >= 6:
        rows.append(dict(year=y, teams=len(g), pearson=round(g.odd.corr(g.even), 2),
                         spearman=round(spearman(g.odd, g.even), 2)))
pd.DataFrame(rows)

# %% [markdown]
# ## Practice long-run pace (formula 2) vs race pace
# Long run = a practice stint with ≥ 6 consecutive clean laps on one compound.
# Corrected time = lap time − k_season · (lap index in stint) (fuel only; the stint's
# own tyre wear is left in, as in the plan). Driver long-run pace = median corrected
# time, put on one compound using the session's median compound offsets, as % slower
# than the fastest driver.
#
# Race pace (formula 4) = median clean lap of the driver in the race, % slower than the
# fastest driver. Qualifying pace (formula 1) = best lap % slower than pole.
# For every race weekend, rank correlation of practice long-run pace and of qualifying
# pace with race pace.

# %%
prac_names = ("Practice 1", "Practice 2", "Practice 3")
P = L[L.session.isin(prac_names) & L.clean & L.Compound.isin(SLICKS)].copy()
P = P.sort_values(["key", "Driver", "Stint", "LapNumber"])
# consecutive clean laps: a break in LapNumber starts a new run
P["run"] = (P.groupby(["key", "Driver", "Stint"]).LapNumber.diff() != 1).cumsum()
P["run_len"] = P.groupby("run").lap_s.transform("size")
P = P[P.run_len >= 6].copy()
P["i"] = P.groupby("run").cumcount()
P["t_corr"] = P.lap_s - P.year.map(k_season).fillna(k_season.median()) * P.i
runs = P.groupby(["key", "year", "round", "session", "Driver", "Team", "run", "Compound"]).agg(
    pace=("t_corr", "median"), laps=("t_corr", "size")).reset_index()
# compound offset per session: median run pace per compound relative to the fastest compound
off = runs.groupby(["key", "Compound"]).pace.median()
off = off - off.groupby(level=0).transform("min")
runs["pace_adj"] = runs.pace - [off.get((k, c), 0.0) for k, c in zip(runs.key, runs.Compound)]
lr = runs.groupby(["year", "round", "session", "Driver"]).pace_adj.min().reset_index()
lr["lr_pct"] = 100 * (lr.pace_adj / lr.groupby(["year", "round", "session"]).pace_adj.transform("min") - 1)
print(runs.groupby("session").size().rename("long runs"))

# %%
R = L[(L.session == "Race") & L.clean]
rp = R.groupby(["year", "round", "Driver"]).lap_s.median().reset_index()
rp["race_pct"] = 100 * (rp.lap_s / rp.groupby(["year", "round"]).lap_s.transform("min") - 1)
Q = L[L.session == "Qualifying"].groupby(["year", "round", "Driver"]).lap_s.min().reset_index()
Q["quali_pct"] = 100 * (Q.lap_s / Q.groupby(["year", "round"]).lap_s.transform("min") - 1)

rows = []
for (y, r), g in rp.groupby(["year", "round"]):
    row = dict(year=y, round=r)
    q = g.merge(Q, on=["year", "round", "Driver"])
    if len(q) >= 10:
        row["quali_vs_race"] = spearman(q.quali_pct, q.race_pct)
    for s in prac_names:
        p = g.merge(lr[lr.session == s], on=["year", "round", "Driver"])
        if len(p) >= 10:
            row[f"{s}_vs_race"] = spearman(p.lr_pct, p.race_pct)
    rows.append(row)
corr = pd.DataFrame(rows)
summary = corr.drop(columns="round").groupby("year").median().round(2)
summary.loc["all"] = corr.drop(columns=["year", "round"]).median().round(2)
summary.assign(weekends=corr.groupby("year").size())

# %% [markdown]
# ### Does long-run pace add information on top of qualifying?
# Partial view: correlate the race-pace residual after qualifying pace with the
# long-run pace (FP2 at normal weekends, FP1 at sprint weekends).

# %%
rows = []
for (y, r), g in rp.groupby(["year", "round"]):
    q = g.merge(Q, on=["year", "round", "Driver"])
    for s in ("Practice 2", "Practice 1"):
        p = q.merge(lr[lr.session == s], on=["year", "round", "Driver"]).dropna(
            subset=["quali_pct", "race_pct", "lr_pct"])
        if len(p) >= 10:
            break
    if len(p) < 10:
        continue
    res = p.race_pct - np.polyval(np.polyfit(p.quali_pct, p.race_pct, 1), p.quali_pct)
    rows.append(dict(year=y, round=r, session=s, partial=spearman(p.lr_pct, res)))
part = pd.DataFrame(rows)
print("median rank correlation of long-run pace with the race-pace residual after quali:",
      round(part.partial.median(), 2), f"(n={len(part)} weekends; > 0 means extra information)")
part.groupby("year").partial.median().round(2)

# %%
# shared with notebooks 07 (weather) and 08 (2026 engines)
fits.to_parquet(EDA / "fuel_k_per_race.parquet", index=False)
deg.to_parquet(EDA / "degradation_per_stint.parquet", index=False)
