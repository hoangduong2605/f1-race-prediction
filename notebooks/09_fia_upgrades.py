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
# # 09 · FIA Car Presentation Submissions: do upgrades change team pace?
#
# The plan asks for one EDA analysis of the scraped FIA documents: after a "major
# upgrade", how much does a team's pace change in the following events?
#
# * Documents: one PDF per event, one page per team; the FIA site has them from 2024.
# * Major upgrade (feature `upg_major`): >= 3 components updated for performance, or
#   any floor update. Circuit-specific parts (wings for low/high downforce, cooling)
#   are excluded, they are not development.
# * Pace: team qualifying pace = the team's best lap, % slower than pole.
#   Change = mean of the next 3 events minus mean of the previous 3, compared with the
#   same change for teams that did not bring a major upgrade at that event.

# %%
import numpy as np
import pandas as pd

from f1pred import features, static, summaries

pd.set_option("display.width", 160, "display.max_columns", 30)
U, S = features.fia_tables()
print(len(S), "team submissions,", len(U), "updated components,", S.groupby("year").size().to_dict())

# %% [markdown]
# ## What gets updated

# %%
perf = U[U.reason_class == "performance"]
pd.crosstab(perf.region, perf.year, margins=True)

# %%
U.reason_class.value_counts().to_frame("components")

# %% [markdown]
# ## Pace before and after a major upgrade

# %%
ds = summaries.load("driver_session")
q = ds[ds.kind == "quali"].copy()
q["lineage"] = static.lineage(q.Team)
team = q.groupby(["year", "round", "lineage"]).best_pct.min().reset_index()
team = team[team.year >= 2024].sort_values(["lineage", "year", "round"])
n_perf = perf.groupby(["year", "round", "lineage"]).size().rename("n_perf")
floor = perf[perf.region == "floor"].groupby(["year", "round", "lineage"]).size().rename("n_floor")
sub = S.set_index(["year", "round", "lineage"])[["n_updates"]].join(n_perf).join(floor).fillna(0)
sub["major"] = (sub.n_perf >= 3) | (sub.n_floor > 0)

rows = []
for lin, g in team.groupby("lineage"):
    g = g.reset_index(drop=True)
    for i in range(3, len(g) - 3):
        if g.year[i - 3] != g.year[i] or g.year[i + 3] != g.year[i]:
            continue  # stay within one season
        key = (g.year[i], g["round"][i], lin)
        if key not in sub.index:
            continue
        before = g.best_pct[i - 3:i].mean()
        after = g.best_pct[i + 1:i + 4].mean()
        rows.append(dict(year=g.year[i], round=g["round"][i], lineage=lin, major=bool(sub.loc[key, "major"]),
                         n_perf=sub.loc[key, "n_perf"], change=after - before))
ch = pd.DataFrame(rows)
summary = ch.groupby("major").change.agg(["count", "mean", "median", "std"]).round(3)
summary

# %%
a, b = ch[ch.major].change, ch[~ch.major].change
diff = a.mean() - b.mean()
se = np.sqrt(a.var() / len(a) + b.var() / len(b))
print(f"major minus no-major: {diff:+.3f} % of lap time (negative = team got faster), "
      f"standard error {se:.3f}, n = {len(a)} / {len(b)}")
print("by year:", ch.groupby(["year", "major"]).change.mean().unstack().round(3).to_dict("index"))
