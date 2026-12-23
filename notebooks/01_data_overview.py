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
# # 01 · Data overview and the clean-lap rules
#
# What is in the processed tables (2018–2026, built from the raw FastF1 cache and
# Jolpica), what is missing, and how many laps each of the 6 clean-lap rules in the
# plan removes. Every later notebook measures pace on clean laps, so the filter has
# to keep enough laps while removing the noise.

# %%
import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eda_common import ROOT, clean_lap_mask, laps, savefig, table

warnings.filterwarnings("ignore")
pd.set_option("display.width", 160, "display.max_columns", 30)

# %% [markdown]
# ## Coverage

# %%
sessions = table("sessions")
cov = (sessions[~sessions.is_testing]
       .pivot_table(index="year", columns="session", values="key", aggfunc="count", fill_value=0))
cov["total"] = cov.sum(axis=1)
cov

# %%
L = laps()
print(f"{len(L):,} laps in {L.key.nunique()} sessions "
      f"({L[~L.is_testing].key.nunique()} race-weekend, {L[L.is_testing].key.nunique()} testing)")
L.groupby(["year", "is_testing"]).agg(sessions=("key", "nunique"), laps=("lap_s", "size"),
                                      drivers=("Driver", "nunique")).unstack()

# %% [markdown]
# ### Gaps in the raw data
# Items the downloader gave up on after 3 attempts, with what is missing.

# %%
ck = json.loads((ROOT / "data/raw/checkpoint.json").read_text())
gaps = pd.DataFrame([dict(key=k, status=v["status"], missing=",".join(v.get("missing") or []),
                          attempts=v.get("attempts"))
                     for k, v in ck.items()
                     if k.startswith(("fastf1/", "fastf1test/", "jolpica/", "circuits/"))
                     and v["status"] != "done"])
gaps

# %% [markdown]
# ## The clean-lap rules
# A lap is used to measure pace only if it passes all of:
# 1. not lap 1 of a race, 2. not an in- or out-lap, 3. green flag for the whole lap,
# 4. accurate timing and not deleted, 5. ≤ 107% of the driver's median in that stint,
# 6. (optional) ≥ 1.5 s behind the car ahead.
#
# Below: the share of laps each rule removes on its own, and the share that survives,
# by session type. Rules overlap, so the removed shares do not add up.

# %%
mask, reasons = clean_lap_mask(L, return_reasons=True)
L["clean"] = mask
L["kind"] = np.select([L.is_testing, L.is_race, L.session.str.contains("Qualifying|Shootout")],
                      ["testing", "race", "qualifying"], "practice")
summary = reasons.groupby(L["kind"]).mean().mul(100).round(1)
summary["clean_%"] = L.groupby("kind")["clean"].mean().mul(100).round(1)
summary["laps"] = L.groupby("kind").size()
summary

# %% [markdown]
# In qualifying and practice most laps are out-laps, in-laps or cool-down laps, so a
# low clean share is expected there: the 107% rule removes the cool-down laps. In
# races most laps should survive.
#
# ### Rule 4: how often is timing marked inaccurate?

# %%
acc = L.assign(inaccurate=~L.IsAccurate.fillna(False).astype(bool)).groupby(["year", "kind"])["inaccurate"].mean().unstack().mul(100).round(1)
acc

# %% [markdown]
# ### Rule 5: sensitivity of the 107% threshold
# Share of race laps kept, and the spread of clean-lap times within a stint, for
# different thresholds. A good threshold keeps almost all racing laps and still cuts
# the long tail (laps lost behind a slow car, a lock-up, a spin).

# %%
race = L[L.kind == "race"].copy()
rows = []
for p in (1.03, 1.05, 1.07, 1.10, 1.15):
    m = clean_lap_mask(race, pct107=p)
    kept = race[m]
    cv = kept.groupby(["key", "Driver", "Stint"])["lap_s"].agg(lambda s: s.std() / s.mean()).median()
    rows.append(dict(threshold=p, kept_pct=round(100 * m.mean(), 1), median_stint_cv_pct=round(100 * cv, 2)))
pd.DataFrame(rows)

# %%
fig, ax = plt.subplots(figsize=(8, 3.5))
ratio = race["lap_s"] / race.groupby(["key", "Driver", "Stint"])["lap_s"].transform("median")
ok = clean_lap_mask(race, pct107=10)  # all rules except 107%
ax.hist(ratio[ok].clip(0.95, 1.2), bins=120, color="#4C72B0")
ax.axvline(1.07, color="k", ls="--", lw=1)
ax.set(xlabel="lap time / driver's stint median (race, other rules applied)", ylabel="laps",
       title="Race laps relative to stint median; dashed line = 107%")
ax.set_yscale("log")
savefig(fig, "01_107pct")

# %% [markdown]
# ### Rule 6: gap to the car ahead
# FastF1 laps have the time each driver crossed the line (`Time`). The gap to the car
# directly ahead at the line is the difference to the next-smaller `Time` among cars
# on the same lap. How many clean race laps are run within 1.5 s of another car?

# %%
r = race.sort_values(["key", "LapNumber", "Time"]).copy()
r["gap_ahead_s"] = r.groupby(["key", "LapNumber"])["Time"].diff().dt.total_seconds()
r = r[r.clean]
print("clean race laps with a car < 1.5 s ahead:", f"{(r.gap_ahead_s < 1.5).mean():.1%}")
print("clean race laps with a car < 1.0 s ahead:", f"{(r.gap_ahead_s < 1.0).mean():.1%}")

# %% [markdown]
# Note: the gap is measured at the finish line only, between cars on the same lap
# (lapped cars are not counted), so it understates traffic. The dirty-air notebook (06) measures
# what that traffic costs in lap time.
