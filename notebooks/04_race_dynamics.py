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
# # 04 · Race dynamics: starts, overtaking, pit loss, Safety Car, DNF, wet races
#
# Checks formulas 5–10 of the plan on 2018–2026 races.

# %%
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import clean_lap_mask, laps, savefig, spearman, table, with_circuit

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

L = laps()
L = L[~L.is_testing]
L["clean"] = clean_lap_mask(L)
RACE = L[L.session == "Race"].copy()
res = table("results")
fin = res[res.session == "Race"][["year", "round", "Abbreviation", "TeamName", "Position", "GridPosition", "Status"]]

# %% [markdown]
# ## 5 · Start: lap-1 gain = grid − position at the end of lap 1
# Pit-lane starters (grid 0) are left out. Repeatability: odd vs even rounds of a
# season, and one season vs the next.

# %%
l1 = RACE[RACE.LapNumber == 1][["year", "round", "Driver", "Position"]]
l1 = l1.merge(fin, left_on=["year", "round", "Driver"], right_on=["year", "round", "Abbreviation"])
l1 = l1[l1.GridPosition > 0]
l1["gain"] = l1.GridPosition - l1.Position_x
l1["half"] = np.where(l1["round"] % 2, "odd", "even")
h = l1.groupby(["year", "Driver", "half"]).gain.mean().unstack().dropna()
print("lap-1 gain, odd vs even rounds: pearson", round(h.odd.corr(h.even), 2), f"(n={len(h)})")
season = l1.groupby(["year", "Driver"]).gain.mean().unstack(0)
pairs = [(season[y], season[y + 1]) for y in season.columns[:-1] if y + 1 in season.columns]
cc = [a.corr(b) for a, b in pairs]
print("season to next season:", [round(c, 2) for c in cc])
# gain depends on grid slot (front rows cannot gain much): residual vs grid average
l1["gain_rel"] = l1.gain - l1.groupby("GridPosition").gain.transform("mean")
h = l1.groupby(["year", "Driver", "half"]).gain_rel.mean().unstack().dropna()
print("grid-adjusted lap-1 gain, odd vs even: pearson", round(h.odd.corr(h.even), 2))

# %% [markdown]
# ## 6 · How hard is it to overtake?
# On-track position gains: between two consecutive laps, positions gained by drivers
# who did not pit on either lap and with green track status, per race, per lap.
# Compared with the grid-to-finish rank correlation at the same circuit.

# %%
r = RACE.sort_values(["key", "Driver", "LapNumber"]).copy()
r["prev_pos"] = r.groupby(["key", "Driver"]).Position.shift(1)
r["prev_pit"] = r.groupby(["key", "Driver"]).PitInTime.shift(1).notna()
ok = (r.LapNumber > 1) & r.PitInTime.isna() & r.PitOutTime.isna() & ~r.prev_pit & \
     r.TrackStatus.fillna("").str.strip().eq("1")
r["gained"] = (r.prev_pos - r.Position).clip(lower=0).where(ok, 0)
ov = r.groupby(["key", "year", "round"]).agg(gains=("gained", "sum"), laps=("LapNumber", "max")).reset_index()
ov["per_lap"] = ov.gains / ov.laps
gf = fin[fin.GridPosition > 0].groupby(["year", "round"]).apply(
    lambda g: spearman(g.GridPosition, g.Position)).rename("grid_finish_rho").reset_index()
ov = with_circuit(ov.merge(gf, on=["year", "round"]))
circ = ov.groupby("circuit_id").agg(races=("key", "size"), gains_per_lap=("per_lap", "mean"),
                                    grid_finish_rho=("grid_finish_rho", "mean")).sort_values("gains_per_lap")
print("corr between the two difficulty measures across circuits:",
      round(circ[circ.races >= 3].gains_per_lap.corr(circ[circ.races >= 3].grid_finish_rho), 2))
circ[circ.races >= 3].round(3)

# %% [markdown]
# Year-to-year stability of a circuit's overtaking rate (same circuit, consecutive
# years). The 2022 rules (ground effect) and 2026 rules (no DRS, Overtake Mode) may
# shift the level; the table shows the mean per season.

# %%
print(ov.groupby("year").per_lap.mean().round(3).to_dict())
p = ov.pivot_table(index="circuit_id", columns="year", values="per_lap")
cc = {f"{y}->{y + 1}": round(p[y].corr(p[y + 1]), 2) for y in p.columns[:-1] if y + 1 in p.columns}
cc

# %% [markdown]
# The two measures disagree, and the per-circuit overtaking rate is not stable from one
# year to the next. Same check for the grid-to-finish correlation:

# %%
pg = ov.pivot_table(index="circuit_id", columns="year", values="grid_finish_rho")
{f"{y}->{y + 1}": round(pg[y].corr(pg[y + 1]), 2) for y in pg.columns[:-1] if y + 1 in pg.columns}

# %% [markdown]
# ## 7 · Time lost in a pit stop
# Loss = (in-lap + out-lap) − 2 × the driver's median clean lap in that race, green
# flag on both laps only. Median per circuit. Check: stable from year to year, and
# consistent with the pit-lane times Jolpica reports.

# %%
r = RACE.sort_values(["key", "Driver", "LapNumber"]).copy()
r["next_lap_s"] = r.groupby(["key", "Driver"]).lap_s.shift(-1)
r["next_out"] = r.groupby(["key", "Driver"]).PitOutTime.shift(-1).notna()
r["next_ts"] = r.groupby(["key", "Driver"]).TrackStatus.shift(-1)
med = r[r.clean].groupby(["key", "Driver"]).lap_s.median().rename("med")
stops = r[r.PitInTime.notna() & r.next_out & (r.LapNumber > 1)].join(med, on=["key", "Driver"])
green = stops.TrackStatus.fillna("").str.strip().eq("1") & stops.next_ts.fillna("").str.strip().eq("1")
stops = stops[green].copy()
stops["loss"] = stops.lap_s + stops.next_lap_s - 2 * stops.med
stops = stops[(stops.loss > 5) & (stops.loss < 60)]  # drop drive-throughs/penalties/damage
stops = with_circuit(stops)
pl = stops.groupby("circuit_id").loss.agg(["median", "count"]).sort_values("median")
py = stops.pivot_table(index="circuit_id", columns="year", values="loss", aggfunc="median")
cc = [py[y].corr(py[y + 1]) for y in py.columns[:-1] if y + 1 in py.columns]
print(f"{len(stops)} green-flag stops; circuit median loss year-to-year corr:",
      [round(c, 2) for c in cc])
jp = table("jolpica_pitstops").rename(columns={"season": "year"})
jp = jp[jp.duration_s < 60].groupby("circuit_id").duration_s.median()
both = pl.join(jp.rename("jolpica_pitlane_s"), how="inner")
print("corr of circuit loss with Jolpica pit-lane time:", round(both["median"].corr(both.jolpica_pitlane_s), 2))
both.round(1)

# %% [markdown]
# ## 8 · Safety Car probability per circuit (with shrinkage)
# A race "has an SC" if track status 4 (SC), 6 (VSC) or 5 (red flag) appears during
# the race. Smoothed rate: p_c = (k_c + m · p̄) / (n_c + m). We choose m by
# leave-one-season-out log loss and compare with the raw circuit rate and the global rate.

# %%
ts = table("track_status")
ts = ts[ts.session == "Race"]
flag = ts.assign(sc=ts.Status.astype(str).isin(["4", "5", "6"])).groupby(["year", "round"]).sc.any()
races = with_circuit(flag.rename("sc").reset_index())
print(f"{races.sc.mean():.0%} of {len(races)} races had SC/VSC/red flag")


def logloss(p, y):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


rows = []
for m in (0, 1, 2, 3, 5, 8, 12, 20, 1e9):
    preds, ys = [], []
    for y in sorted(races.year.unique()):
        train, test = races[races.year != y], races[races.year == y]
        pbar = train.sc.mean()
        k = train.groupby("circuit_id").sc.sum()
        n = train.groupby("circuit_id").sc.size()
        pc = (k + m * pbar) / (n + m) if m < 1e9 else k * 0 + pbar
        preds.append(test.circuit_id.map(pc).fillna(pbar).to_numpy())
        ys.append(test.sc.to_numpy(float))
    rows.append(dict(m="global only" if m >= 1e9 else m, logloss=round(logloss(np.concatenate(preds), np.concatenate(ys)), 4)))
pd.DataFrame(rows)

# %% [markdown]
# ## 9 · DNF classification
# Status strings from the race results, grouped into mechanical, collision/accident,
# and other. Unclassified strings are listed so the mapping can be checked.

# %%
MECH = r"engine|gearbox|hydraulic|power unit|electr|brake|suspension|transmission|clutch|turbo|" \
       r"overheat|oil|water|fuel|exhaust|mechanical|wheel|tyre|puncture|driveshaft|battery|" \
       r"ers|mgu|cooling|throttle|radiator|steering|vibration|power loss|technical|undertray|" \
       r"differential|spark|pneumatic|halfshaft|wing|floor|damage"
CRASH = r"accident|collision|spun|crash|contact"
jr = table("jolpica_results")
st = jr.status.fillna("")
finished = st.str.match(r"^(Finished|\+\d+ Laps?|Lapped)$")
cls = np.select([finished, st.eq("Retired"), st.str.contains(CRASH, case=False), st.str.contains(MECH, case=False),
                 st.str.contains("Disqualified|Did not|Withdrew|Not classified", case=False)],
                ["finished", "retired (cause not given)", "crash", "mechanical", "dsq/dns"], "other")
jr["dnf_class"] = cls
print(jr.dnf_class.value_counts().to_dict())
print("other (check):", jr[jr.dnf_class == "other"].status.value_counts().head(15).to_dict())
jr[jr.dnf_class != "finished"].groupby(["season", "dnf_class"]).size().unstack(fill_value=0)

# %% [markdown]
# **Since 2023 the results only say "Retired"**: the cause (mechanical or crash) is no
# longer in Jolpica nor in FastF1. Formula 9 needs another source for 2023–2026, e.g.
# the race control messages (incidents, cars stopped on track) or the FIA documents.
#
# Is a team's mechanical DNF rate persistent? (2018–2022, when causes were recorded) Correlation of team rates between
# consecutive seasons (teams that exist in both).

# %%
jr["mech"] = jr.dnf_class == "mechanical"
tr = jr.groupby(["season", "constructor_id"]).mech.mean().unstack(0)
print({f"{y}->{y + 1}": round(tr[y].corr(tr[y + 1]), 2) for y in tr.columns[:-1]})
jr["dnf_any"] = ~jr.dnf_class.isin(["finished", "dsq/dns"])
ta = jr.groupby(["season", "constructor_id"]).dnf_any.mean().unstack(0)
print("team rate of any DNF, season-to-season:",
      {f"{y}->{y + 1}": round(ta[y].corr(ta[y + 1]), 2) for y in ta.columns[:-1]})
jr["crash"] = jr.dnf_class == "crash"
dr = jr.groupby(["season", "driver_id"]).crash.mean().unstack(0)
print("driver crash rate season-to-season:",
      {f"{y}->{y + 1}": round(dr[y].corr(dr[y + 1]), 2) for y in dr.columns[:-1]})

# %% [markdown]
# ## 10 · Wet races and wet-weather skill
# A race counts as wet when ≥ 20% of its laps were run on intermediate or wet tyres.
# Wet skill of a driver = mean finishing-position gain vs teammate in wet races minus
# the same in dry races, shrunk towards 0 with weight n / (n + 3) over the driver's
# number of wet races.

# %%
wet_share = RACE.groupby(["year", "round"]).Compound.apply(lambda c: c.isin(["INTERMEDIATE", "WET"]).mean())
wet = wet_share[wet_share >= 0.2]
print(f"{len(wet)} wet races of {len(wet_share)}:",
      ", ".join(f"{y} R{r}" for y, r in wet.index))
f = fin.dropna(subset=["Position"]).copy()
f = f.merge(f, on=["year", "round", "TeamName"], suffixes=("", "_tm"))
f = f[f.Abbreviation != f.Abbreviation_tm]
f["beat_tm"] = (f.Position < f.Position_tm).astype(float)
f["wet"] = [(y, r) in wet.index for y, r in zip(f.year, f["round"])]
ws = f.groupby(["Abbreviation", "wet"]).beat_tm.agg(["mean", "size"]).unstack()
ws.columns = [f"{a}_{'wet' if b else 'dry'}" for a, b in ws.columns]
ws = ws.dropna()
ws["n_wet"] = ws.size_wet
ws["wet_skill"] = (ws.mean_wet - ws.mean_dry) * ws.n_wet / (ws.n_wet + 3)
ws.sort_values("wet_skill", ascending=False).round(2).head(12)
