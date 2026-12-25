"""Layer B: one feature row per driver, event and checkpoint.

`build(store, year, rnd, checkpoint)` sees only `store.asof(cutoff)`: every table in
the store carries `available_utc`, and nothing known after the cutoff reaches the
feature code. All history-based quantities (fuel factor per circuit, ratings, EWMA
form, circuit similarity, reliability) are recomputed from that view, so there is no
precomputed statistic that could carry future information.

Formulas follow the Gate 1 decisions (reports/giai-doan-1-cong-1.md):
    form           EWMA, half-life 6 events, no trend term, rookies shrunk to a prior
    fuel k         per circuit, shrunk towards the season (fallback: all past races)
    safety car     one global rate (no per-circuit rate)
    reliability    team rate of any DNF (EWMA), no cause split
    traffic        a correction of race pace, not a lap filter
    circuits       continuous similarity, no k-means clusters
    weather        forecast for the race window as issued before the cutoff
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from f1pred import ratings, static, summaries, timeline, weather
from f1pred.paths import FEATURES

log = logging.getLogger("features")

H_FORM = 6            # half-life in events (Gate 1)
PREV_SEASON_WEIGHT = 0.3  # form: weight of earlier seasons (approved 2026-12-23; Gate 1 formula = 1.0)
H_CAR = 4             # car pace moves faster than driver skill (development)
H_SLOW = 12           # reliability, lap-1 gain, circuit-level rates
PRE_REG_WEIGHT = 0.2  # weight of seasons before the last rules change, car metrics
LONG_RUN_MIN = 6
K_SHRINK_M = 2.0      # pseudo-races pulling a circuit's k towards the season value
SIM_TAU = 1.0         # similarity kernel width (standardised circuit profile units)
CIRCUIT_COLS = ("full_throttle_share", "v_mean", "brake_share", "share_slow", "share_medium", "share_fast")


# --------------------------------------------------------------------------- store
@dataclass
class Store:
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    cutoff: pd.Timestamp | None = None

    def asof(self, cutoff: pd.Timestamp) -> "Store":
        return Store({k: v[v.available_utc <= cutoff] for k, v in self.tables.items()}, cutoff)

    def __getitem__(self, k: str) -> pd.DataFrame:
        return self.tables.get(k, pd.DataFrame())


def _event_index() -> pd.DataFrame:
    ev = timeline.events()[["year", "round", "event_idx", "circuit_id", "race_start"]]
    return ev


def _add_event_cols(df: pd.DataFrame) -> pd.DataFrame:
    """event_idx, circuit_id and lineage on a summary table. Testing (round 0) sits just
    before round 1 of its season."""
    ev = _event_index()
    out = df.merge(ev[["year", "round", "event_idx", "circuit_id"]], on=["year", "round"], how="left")
    first = ev.groupby("year").event_idx.min()
    test = out["round"] == 0
    out.loc[test, "event_idx"] = out.loc[test, "year"].map(first) - 0.5
    if "Team" in out:
        blank = out.Team.fillna("").eq("")
        if blank.any():  # e.g. HUL at 2020 R04 FP2, a late substitute without team name
            log.debug("dropping %d rows without a team", int(blank.sum()))
            out = out[~blank].copy()
        out["lineage"] = static.lineage(out.Team)
    return out


def load_store() -> Store:
    t = {}
    for name in summaries.TABLES:
        f = summaries.SUMMARY_DIR / f"{name}.parquet"
        if f.exists():
            t[name] = _add_event_cols(summaries.load(name))
    # the starting grid is published before the race, unlike the rest of the result
    ev = timeline.events().set_index(["year", "round"]).race_start
    res = t["results"]
    grid = res[res.kind == "race"][["year", "round", "event_idx", "Driver", "Team", "lineage", "GridPosition"]].copy()
    grid["available_utc"] = [ev.loc[(y, r)] - timeline.GRID_LEAD for y, r in zip(grid.year, grid["round"])]
    t["grid"] = grid
    t["weather_fc"] = weather.forecasts()
    # entry list (driver, number, team) of every event: published before practice
    ent = res[res.kind == "race"][["year", "round", "event_idx", "Driver", "DriverNumber", "Team", "lineage"]]
    ent = ent.drop_duplicates(["year", "round", "Driver"]).copy()
    fp1 = timeline.events().set_index(["year", "round"]).fp1_start
    ent["available_utc"] = [fp1.loc[(y, r)] - pd.Timedelta("2D") for y, r in zip(ent.year, ent["round"])]
    t["entry_list"] = ent
    U, S = fia_tables()
    if len(S):
        t["fia_submissions"] = _add_event_cols(S)
        t["fia_updates"] = _add_event_cols(U)
    return Store(t)


def fia_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parsed Car Presentation tables, re-parsed only when a PDF is newer than the cache."""
    from f1pred.sources import fia

    cu, cs = FEATURES / "fia_updates.parquet", FEATURES / "fia_submissions.parquet"
    pdfs = list(fia.FIA_DIR.glob("20*/*.pdf")) + list((fia.FIA_DIR / "index").glob("*.json"))
    newest = max((f.stat().st_mtime for f in pdfs), default=0)
    if cu.exists() and cs.exists() and min(cu.stat().st_mtime, cs.stat().st_mtime) > newest:
        return pd.read_parquet(cu), pd.read_parquet(cs)
    U, S = fia.updates_table()
    FEATURES.mkdir(parents=True, exist_ok=True)
    U.to_parquet(cu, index=False)
    S.to_parquet(cs, index=False)
    return U, S


# --------------------------------------------------------------------------- helpers
def ewm(df: pd.DataFrame, by, col: str, now_idx: float, h: float, m: float = 0.0,
        prior: float | pd.Series = 0.0, extra_w: pd.Series | None = None) -> pd.DataFrame:
    """Exponentially weighted mean per group, weights halve every h events back.

    With m > 0 the estimate is shrunk towards `prior`: (sum w x + m prior) / (sum w + m).
    Returns columns <col>_ewm and <col>_n (sum of weights).
    """
    d = df.dropna(subset=[col])
    if d.empty:
        return pd.DataFrame(columns=[f"{col}_ewm", f"{col}_n"])
    w = 0.5 ** ((now_idx - d.event_idx) / h)
    if extra_w is not None:
        w = w * extra_w.loc[d.index]
    g = pd.DataFrame({"wx": w * d[col], "w": w}).groupby([d[b] for b in ([by] if isinstance(by, str) else by)]).sum()
    p = prior if np.isscalar(prior) else prior.reindex(g.index).fillna(0.0)
    out = pd.DataFrame({f"{col}_ewm": (g.wx + m * p) / (g.w + m), f"{col}_n": g.w})
    return out


def car_weight(df: pd.DataFrame, year: int) -> pd.Series:
    """Down-weight car data from before the last rules change."""
    last_reg = max([y for y in ratings.REG_CHANGE_YEARS if y <= year], default=0)
    return pd.Series(np.where(df.year < last_reg, PRE_REG_WEIGHT, 1.0), index=df.index)


def zscore(s: pd.Series) -> pd.Series:
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd and np.isfinite(sd) else s * 0.0


def group_z(s: pd.Series, by: pd.Series) -> pd.Series:
    """z-score within groups (vectorised; a constant group gives 0)."""
    g = s.groupby(by)
    sd = g.transform("std", ddof=0)
    return ((s - g.transform("mean")) / sd.replace(0, np.nan)).fillna(0.0).where(s.notna())


# --------------------------------------------------------------------------- circuit level
def circuit_k_pct(S: Store, circuit: str, year: int) -> float:
    rf = S["race_fit"]
    if rf.empty:
        return -0.064  # Gate 1 median, only before any race is available
    season = rf[rf.year == year].k_pct
    base = season.mean() if len(season) >= 3 else rf.k_pct.mean()
    c = rf[rf.circuit_id == circuit].k_pct
    return float((c.sum() + K_SHRINK_M * base) / (len(c) + K_SHRINK_M))


def circuit_k_table(S: Store, keys: pd.DataFrame) -> pd.Series:
    """circuit_k_pct for many (circuit_id, year) rows at once; same formula."""
    rf = S["race_fit"]
    if rf.empty:
        return pd.Series(-0.064, index=range(len(keys)))
    allm = rf.k_pct.mean()
    sy = rf.groupby("year").k_pct.agg(["mean", "size"])
    base = keys.year.map(sy["mean"].where(sy["size"] >= 3)).fillna(allm).to_numpy()
    c = rf.groupby("circuit_id").k_pct.agg(["sum", "size"])
    csum = keys.circuit_id.map(c["sum"]).fillna(0).to_numpy()
    cn = keys.circuit_id.map(c["size"]).fillna(0).to_numpy()
    return pd.Series((csum + K_SHRINK_M * base) / (cn + K_SHRINK_M))


def circuit_profiles(S: Store) -> pd.DataFrame:
    """Latest known profile per circuit (quali first, practice as fallback)."""
    cp = S["circuit_profile"]
    if cp.empty:
        return pd.DataFrame()
    cp = cp[cp.kind.isin(["quali", "sprint_quali", "practice"])].copy()
    n = cp[["n_slow_corners", "n_medium_corners", "n_fast_corners"]].fillna(0)
    tot = n.sum(axis=1).replace(0, np.nan)
    for c in ("slow", "medium", "fast"):
        cp[f"share_{c}"] = n[f"n_{c}_corners"] / tot
    cp["prio"] = cp.kind.map({"quali": 0, "sprint_quali": 1, "practice": 2})
    cp = cp.sort_values(["event_idx", "prio"], ascending=[False, True])
    return cp.drop_duplicates("circuit_id").set_index("circuit_id")


def similarity(profiles: pd.DataFrame, circuit: str) -> pd.Series:
    """Gaussian kernel similarity of every known circuit to `circuit` (1 = itself)."""
    if profiles.empty or circuit not in profiles.index:
        return pd.Series(dtype=float)
    X = profiles[list(CIRCUIT_COLS)].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    d2 = ((X - X.loc[circuit]) ** 2).sum(axis=1, min_count=1)
    return np.exp(-d2 / (2 * SIM_TAU ** 2 * len(CIRCUIT_COLS)))


# --------------------------------------------------------------------------- form
def event_scores(S: Store) -> pd.DataFrame:
    """Per past event and driver: the 4 components of the plan's score S (z within event)."""
    ds = S["driver_session"]
    q = ds[ds.kind == "quali"][["event_idx", "year", "Driver", "lineage", "tm_best_pct"]]
    r = ds[ds.kind == "race"][["event_idx", "Driver", "tm_median_corr_pct", "median_corr_pct", "lineage"]]
    res = S["results"]
    res = res[res.kind == "race"][["event_idx", "Driver", "Position", "classified"]]
    runs = long_runs(S)
    lr = runs[["event_idx", "Driver", "tm_lr_pct"]] if not runs.empty else pd.DataFrame(
        {"event_idx": pd.Series(dtype=float), "Driver": pd.Series(dtype=object), "tm_lr_pct": pd.Series(dtype=float)})
    m = q.merge(r, on=["event_idx", "Driver"], how="outer", suffixes=("", "_r"))
    m["lineage"] = m.lineage.combine_first(m.lineage_r)
    m = m.drop(columns="lineage_r")
    m = m.merge(res, on=["event_idx", "Driver"], how="left").merge(lr, on=["event_idx", "Driver"], how="left")
    # result vs car expectation: car = the team's mean race-pace rank, as positions
    team_pace = m.groupby(["event_idx", "lineage"]).median_corr_pct.mean()
    car_rank = team_pace.groupby(level=0).rank()
    m["exp_pos"] = [2 * car_rank.get((e, l), np.nan) - 0.5 for e, l in zip(m.event_idx, m.lineage)]
    m["vs_car"] = (m.exp_pos - m.Position).where(m.classified.astype(object).fillna(False).astype(bool))
    comps = {"c_quali": -m.tm_best_pct, "c_race": -m.tm_median_corr_pct, "c_vs_car": m.vs_car, "c_longrun": -m.tm_lr_pct}
    for k, v in comps.items():
        m[k] = group_z(v, m.event_idx)
    m["S"] = m[list(comps)].mean(axis=1, skipna=True)
    return m


def long_runs(S: Store) -> pd.DataFrame:
    """Practice long-run pace per driver and session, fuel-corrected with the circuit k."""
    runs = S["runs"]
    if runs.empty:
        return pd.DataFrame()
    P = runs[(runs.kind == "practice") & (runs.n >= LONG_RUN_MIN)].copy()
    if P.empty:
        return pd.DataFrame()
    kpct = circuit_k_table(S, P[["circuit_id", "year"]]).set_axis(P.index)
    P["pace"] = P.mean_lap - kpct / 100 * P.mean_lap * P.mean_idx
    off = P.groupby(["key", "Compound"]).pace.median()
    off = off - off.groupby(level=0).transform("min")
    P["pace_adj"] = P.pace - [off.get((k, c), 0.0) for k, c in zip(P.key, P.Compound)]
    lr = P.groupby(["key", "event_idx", "year", "Driver", "lineage"]).agg(
        pace_adj=("pace_adj", "min"), lr_laps=("n", "sum"), lr_slope=("slope", "median")).reset_index()
    lr["lr_pct"] = 100 * (lr.pace_adj / lr.groupby("key").pace_adj.transform("min") - 1)
    both = lr.groupby(["key", "lineage"]).lr_pct
    lr["tm_lr_pct"] = (2 * lr.lr_pct - both.transform("sum")).where(both.transform("size") == 2)
    lr["tm_lr_pct"] = lr.tm_lr_pct.where(lr.tm_lr_pct.abs() <= 3)
    return lr


# --------------------------------------------------------------------------- build
def entries(S: Store, year: int, rnd: int) -> pd.DataFrame:
    """Drivers of the event: the rows to predict.

    Identities (driver, number, team) of the race starters and non-starters, stamped
    2 days before FP1: the FIA publishes the entry list before practice. Substitutes
    named later in the weekend are a known small approximation.
    """
    e = S["entry_list"]
    cols = ["Driver", "DriverNumber", "Team", "lineage"]
    out = e[(e.year == year) & (e["round"] == rnd)][cols]
    if len(out):
        return out.reset_index(drop=True).assign(provisional=False)
    return provisional_entries(S, year, rnd)[cols + ["provisional"]]


def provisional_entries(S: Store, year: int, rnd: int) -> pd.DataFrame:
    """Upcoming weekend without an entry list: the drivers of this weekend's qualifying-type
    sessions once there is one; before that the line-up of pre-season testing (round 1)
    or of the latest race, corrected by static/entry_overrides.csv."""
    ds = S["driver_session"]
    cur = ds[(ds.year == year) & (ds["round"] == rnd)] if len(ds) else ds
    q = cur[cur.kind.isin(["quali", "sprint_quali", "sprint"])] if len(cur) else cur
    if len(q):
        # a qualifying-type session shows the racing line-up; practice alone does not
        # (teams run young drivers in some FP1 sessions)
        base = q.drop_duplicates("Driver")[["Driver", "Team"]].copy()
        last = S["entry_list"].sort_values("event_idx").drop_duplicates("Driver", keep="last")
        base["DriverNumber"] = base.Driver.map(last.set_index("Driver").DriverNumber)
    else:
        e = S["entry_list"]
        test = ds[(ds.year == year) & (ds["round"] == 0)] if len(ds) else ds
        if len(test):
            # pre-season testing of this season: per team the two drivers with most laps
            laps = test.groupby(["Team", "Driver"]).n_laps.sum().reset_index()
            base = laps.sort_values("n_laps", ascending=False).groupby("Team").head(2)[["Driver", "Team"]].copy()
            num = test.dropna(subset=["DriverNumber"]).drop_duplicates("Driver").set_index("Driver").DriverNumber
            base["DriverNumber"] = base.Driver.map(num)
        else:
            base = e[e.event_idx == e.event_idx.max()][["Driver", "DriverNumber", "Team"]].copy()
    ov = static.entry_overrides()
    ov = ov[(ov.year == year) & (ov["round"].isna() | (ov["round"] == rnd))]
    if len(q) == 0:  # an observed qualifying line-up needs no correction
        base = base[~base.Driver.isin(ov[ov.action == "remove"].Driver)]
        add = ov[ov.action == "add"][["Driver", "DriverNumber", "Team"]]
        base = pd.concat([base[~base.Driver.isin(add.Driver)], add], ignore_index=True)
    base["lineage"] = static.lineage(base.Team)
    base["provisional"] = True
    return base.reset_index(drop=True)


def targets(year: int, rnd: int) -> pd.DataFrame:
    res = summaries.load("results")
    r = res[(res.year == year) & (res["round"] == rnd) & (res.kind == "race")]
    return r[["Driver", "Position", "classified", "dnf", "dns", "Points", "status_class"]].rename(
        columns={"Position": "finish_position", "Points": "points"})


def build(store: Store, year: int, rnd: int, checkpoint: str) -> pd.DataFrame:
    cut = timeline.cutoff(year, rnd, checkpoint)
    S = store.asof(cut)
    ev = timeline.events().set_index(["year", "round"]).loc[(year, rnd)]
    now, circuit = float(ev.event_idx), ev.circuit_id
    E = entries(S, year, rnd)
    E["pu"] = E.lineage.map(static.power_units().query("year == @year").set_index("lineage").pu)
    out = E.copy()
    hist = lambda df: df[df.event_idx < now]  # noqa: E731  (past events only)
    cur = lambda df: df[df.event_idx == now]  # noqa: E731  (this weekend, as far as known)

    # --- ratings (baseline 2) --------------------------------------------------
    res = S["results"]
    rr = res[res.kind == "race"]
    drv, car = ratings.run(rr, now)
    last_year = int(rr.year.max()) if len(rr) else None
    drv, car = ratings.season_carry(drv, car, last_year, year)
    out["elo_driver"] = out.Driver.map(drv).fillna(0.0)
    out["elo_car"] = out.lineage.map(car).fillna(0.0)
    out["elo"] = out.elo_driver + out.elo_car

    # --- experience --------------------------------------------------------------
    starts = hist(rr).groupby("Driver").size()
    out["starts"] = out.Driver.map(starts).fillna(0)
    last_team = hist(rr).sort_values("event_idx").groupby("Driver").lineage.last()
    out["team_change"] = (out.Driver.map(last_team).notna() & (out.Driver.map(last_team) != out.lineage)).astype(float)
    out["season_round"] = rnd

    # --- driver form (S score, EWMA h=6, no trend) --------------------------------
    sc = hist(event_scores(S))
    rookie_prior = 0.0
    if len(sc):
        first5 = sc.sort_values("event_idx").groupby("Driver").head(5)
        rookie_prior = float(first5.S.mean()) if len(first5) else 0.0
    prev_w = pd.Series(np.where(sc.year < year, PREV_SEASON_WEIGHT, 1.0), index=sc.index) if len(sc) else None
    for col, h, m in (("S", H_FORM, 3.0), ("c_quali", H_FORM, 3.0), ("c_race", H_FORM, 3.0)):
        f = ewm(sc, "Driver", col, now, h, m=m, prior=rookie_prior if col == "S" else 0.0, extra_w=prev_w)
        out = out.merge(f, left_on="Driver", right_index=True, how="left")
    out["S_ewm"] = out.S_ewm.fillna(rookie_prior)
    out["S_n"] = out.S_n.fillna(0)
    ds = S["driver_session"]
    q = hist(ds[ds.kind == "quali"])
    f = ewm(q, "Driver", "tm_best_pct", now, H_FORM, m=2.0)
    out = out.merge(f, left_on="Driver", right_index=True, how="left")
    rp = hist(ds[ds.kind == "race"])
    f = ewm(rp, "Driver", "tm_median_corr_pct", now, H_FORM, m=2.0)
    out = out.merge(f, left_on="Driver", right_index=True, how="left")

    # --- car pace (team lineage) ---------------------------------------------------
    tq = q.groupby(["event_idx", "year", "lineage"]).best_pct.min().reset_index()
    f = ewm(tq, "lineage", "best_pct", now, H_CAR, extra_w=car_weight(tq, year)).add_prefix("team_q_")
    out = out.merge(f, left_on="lineage", right_index=True, how="left")
    tr = rp.groupby(["event_idx", "year", "lineage"]).median_corr_pct.mean().reset_index()
    f = ewm(tr, "lineage", "median_corr_pct", now, H_CAR, extra_w=car_weight(tr, year)).add_prefix("team_r_")
    out = out.merge(f, left_on="lineage", right_index=True, how="left")

    # pre-season testing of this season (round 0), known before round 1
    t = ds[(ds.kind == "testing") & (ds.year == year)]
    if len(t):
        tb = t.groupby("lineage").best_s.min()
        out["test_best_pct"] = out.lineage.map(100 * (tb / tb.min() - 1))
    lr_all = long_runs(S)

    # --- car profile, power unit, track fit -----------------------------------------
    cp = S["car_profile"]
    cpq = hist(cp[cp.kind == "quali"]).copy()
    if len(cpq):
        for c in ("v_max", "t_200_280", "straight_peak", "clip_m"):
            if c in cpq:
                cpq[f"{c}_z"] = group_z(cpq[c], cpq.event_idx)
        team_cp = cpq.groupby(["event_idx", "year", "lineage"]).mean(numeric_only=True).reset_index()
        w = car_weight(team_cp, year)
        for c in ("corner_z_slow", "corner_z_medium", "corner_z_fast", "v_max_z", "t_200_280_z", "brake_rel_m"):
            if c in team_cp:
                f = ewm(team_cp, "lineage", c, now, H_CAR, m=1.0, extra_w=w).add_prefix("team_")
                out = out.merge(f[[f"team_{c}_ewm"]], left_on="lineage", right_index=True, how="left")
        # power unit: mean over the PU's customer teams (Gate 1: compare teams sharing a PU)
        pu = static.power_units().set_index(["year", "lineage"]).pu
        team_cp["pu"] = [pu.get((y, l)) for y, l in zip(team_cp.year, team_cp.lineage)]
        pucp = team_cp.groupby(["event_idx", "year", "pu"]).mean(numeric_only=True).reset_index()
        aduo = static.power_units().dropna(subset=["aduo_from_round"])
        wpu = car_weight(pucp, year)
        for a in aduo[aduo.year == year].itertuples():  # ADUO upgrade: older PU data counts less
            ev_a = timeline.events().query("year == @a.year and round == @a.aduo_from_round").event_idx
            if len(ev_a):
                wpu[(pucp.pu == a.pu) & (pucp.event_idx < ev_a.iat[0])] *= 0.3
        for c in ("v_max_z", "t_200_280_z"):
            f = ewm(pucp, "pu", c, now, H_CAR, m=1.0, extra_w=wpu).add_prefix("pu_")
            out = out.merge(f[[f"pu_{c}_ewm"]], left_on="pu", right_index=True, how="left")

    prof = circuit_profiles(S)
    if circuit in prof.index:
        p = prof.loc[circuit]
        for c in CIRCUIT_COLS + ("lap_m", "v_max"):
            out[f"circuit_{c}"] = p.get(c, np.nan)
        if "team_corner_z_slow_ewm" in out:
            out["track_fit_corners"] = sum(out[f"team_corner_z_{c}_ewm"].fillna(0) * p.get(f"share_{c}", 0)
                                           for c in ("slow", "medium", "fast"))
        if "team_v_max_z_ewm" in out:
            ft = p.full_throttle_share - prof.full_throttle_share.mean()
            out["track_fit_straight"] = out.team_v_max_z_ewm.fillna(0) * ft
        # similar circuits: team quali pace residual (vs its own EWMA level) at similar tracks
        sim = similarity(prof, circuit)
        if len(sim) and len(tq):
            tq2 = tq.copy()
            tq2["resid"] = tq2.best_pct - tq2.groupby(["year", "lineage"]).best_pct.transform("mean")
            tq2 = tq2.merge(timeline.events()[["event_idx", "circuit_id"]], on="event_idx", how="left")
            tq2["sim"] = tq2.circuit_id.map(sim).fillna(0)
            f = ewm(tq2, "lineage", "resid", now, 24, m=1.0, extra_w=tq2.sim).add_prefix("team_sim_")
            out = out.merge(f[["team_sim_resid_ewm"]], left_on="lineage", right_index=True, how="left")
            sc2 = sc.merge(timeline.events()[["event_idx", "circuit_id"]], on="event_idx", how="left")
            sc2["sim"] = sc2.circuit_id.map(sim).fillna(0)
            f = ewm(sc2, "Driver", "S", now, 24, m=2.0, extra_w=sc2.sim).add_prefix("driver_sim_")
            out = out.merge(f[["driver_sim_S_ewm"]], left_on="Driver", right_index=True, how="left")

    # --- circuit level --------------------------------------------------------------
    out["circuit_k_pct"] = circuit_k_pct(S, circuit, year)
    pl = hist(S["pit_loss"])
    pc = pl[pl.circuit_id == circuit].loss
    out["pit_loss_s"] = float(pc.median()) if len(pc) >= 3 else (float(pl.loss.median()) if len(pl) else np.nan)
    flags = hist(S["session_flags"])
    fr = flags[flags.kind == "race"]
    out["sc_rate"] = float((fr.sc | fr.vsc | fr.red).mean()) if len(fr) else np.nan

    # --- reliability, starts, degradation -----------------------------------------------
    dn = hist(rr[~rr.dns.astype(bool)]).copy()
    if len(dn):
        dn["dnf_f"] = dn.dnf.astype(float)
        base = float(dn.dnf_f.mean())
        f = ewm(dn, "lineage", "dnf_f", now, H_SLOW, m=10.0, prior=base).add_prefix("team_")
        out = out.merge(f[["team_dnf_f_ewm"]], left_on="lineage", right_index=True, how="left")
        out["team_dnf_f_ewm"] = out.team_dnf_f_ewm.fillna(base)
    l1 = hist(S["lap1"])
    l1 = l1[l1.kind == "race"].copy()
    if len(l1):
        l1["gain_rel"] = l1.gain - l1.groupby("GridPosition").gain.transform("mean")
        f = ewm(l1, "Driver", "gain_rel", now, H_SLOW, m=10.0)
        out = out.merge(f[["gain_rel_ewm"]], left_on="Driver", right_index=True, how="left")
    ru = hist(S["runs"])
    ru = ru[(ru.kind == "race") & (ru.n >= 6)].copy()
    if len(ru):
        ru["beta_rel"] = ru.slope - ru.groupby("event_idx").slope.transform("median")
        tb = ru.groupby(["event_idx", "year", "lineage"]).beta_rel.median().reset_index()
        f = ewm(tb, "lineage", "beta_rel", now, H_CAR, m=2.0, extra_w=car_weight(tb, year)).add_prefix("team_")
        out = out.merge(f[["team_beta_rel_ewm"]], left_on="lineage", right_index=True, how="left")

    # --- FIA upgrades for this event (published before the cutoff) ------------------------
    if len(S["fia_submissions"]):
        sub = cur(S["fia_submissions"])
        up = cur(S["fia_updates"])
        perf = up[up.reason_class == "performance"]
        known = len(sub) > 0
        out["fia_doc_known"] = float(known)
        na = lambda x: x if known else np.nan  # noqa: E731  (no document yet: unknown, not zero)
        out["upg_perf_n"] = na(out.lineage.map(perf.groupby("lineage").size()).fillna(0))
        for reg in ("floor", "front_wing", "rear_wing", "sidepod_bodywork"):
            n = perf[perf.region == reg].groupby("lineage").size()
            out[f"upg_{reg}"] = na(out.lineage.map(n).fillna(0))
        season = S["fia_updates"]
        season = season[(season.year == year) & (season.event_idx <= now) & (season.reason_class == "performance")]
        out["upg_season_n"] = out.lineage.map(season.groupby("lineage").size()).fillna(0)
        out["upg_major"] = na(((out.upg_perf_n >= 3) | (out.upg_floor > 0)).astype(float))

    # --- weather forecast for the race window -------------------------------------------
    wf = S["weather_fc"]
    wf = wf[(wf.year == year) & (wf["round"] == rnd)]
    if len(wf):
        w0 = wf.sort_values(["lead_days", "available_utc"], ascending=[True, False]).iloc[0]
        for c in ("temperature_2m", "precipitation", "wind_speed_10m", "relative_humidity_2m", "cloud_cover"):
            out[f"wx_{c}"] = w0[c]
        out["wx_lead_days"] = w0.lead_days
        out["wx_synthetic"] = float(w0.synthetic)
        out["wx_air_density"] = float(weather.air_density(w0.temperature_2m, w0.surface_pressure, w0.relative_humidity_2m))
        out["wx_rain"] = float(w0.precipitation > weather.RAIN_MM)
        # track temperature estimate: forecast air + this circuit's past track-air offset
        fl = flags[(flags.kind == "race")].dropna(subset=["track_temp", "air_temp"])
        off = (fl.track_temp - fl.air_temp)
        oc = off[fl.circuit_id == circuit]
        out["wx_track_temp_est"] = w0.temperature_2m + (oc.mean() if len(oc) else off.mean() if len(off) else 12.0)

    # --- this weekend: practice (post_practice, post_quali) ----------------------------
    dsc = cur(ds)
    pr = dsc[dsc.kind == "practice"]
    if len(pr):
        p = pr.set_index("Driver")
        out["fp_best_pct"] = out.Driver.map(p.best_pct)
        out["fp_tm_best_pct"] = out.Driver.map(p.tm_best_pct)
        out["fp_top_speed_z"] = out.Driver.map(zscore(p.top_speed))
        out["fp_n_laps"] = out.Driver.map(p.n_laps)
        lr = cur(lr_all) if len(lr_all) else pd.DataFrame()
        if len(lr):
            l = lr.set_index("Driver")
            out["fp_lr_pct"] = out.Driver.map(l.lr_pct)
            out["fp_tm_lr_pct"] = out.Driver.map(l.tm_lr_pct)
            out["fp_lr_laps"] = out.Driver.map(l.lr_laps)
            out["fp_team_lr_pct"] = out.lineage.map(lr.groupby("lineage").lr_pct.min())
    cpp = cur(cp[cp.kind == "practice"]) if len(cp) else pd.DataFrame()
    if len(cpp):
        c = cpp.set_index("Driver")
        for col in ("corner_z_slow", "corner_z_medium", "corner_z_fast"):
            if col in c:
                out[f"fp_{col}"] = out.Driver.map(c[col])

    # --- this weekend: qualifying, sprint, grid (post_quali) ------------------------------
    qq = dsc[dsc.kind == "quali"]
    if len(qq):
        qd = qq.set_index("Driver")
        out["q_best_pct"] = out.Driver.map(qd.best_pct)
        out["q_ideal_pct"] = out.Driver.map(100 * (qd.ideal_s / qd.best_s.min() - 1))
        out["q_tm_best_pct"] = out.Driver.map(qd.tm_best_pct)
        qres = cur(res[res.kind == "quali"]).set_index("Driver")
        out["q_position"] = out.Driver.map(qres.Position)
        fl_all = S["session_flags"]
        qf = cur(fl_all[fl_all.kind == "quali"])
        out["q_wet"] = float(qf.wet.astype(bool).any()) if len(qf) else np.nan
        if "wx_rain" in out:
            out["wet_mismatch"] = (out.q_wet != out.wx_rain).astype(float).where(out.q_wet.notna() & out.wx_rain.notna())
    sq = dsc[dsc.kind == "sprint_quali"]
    if len(sq):
        out["sq_best_pct"] = out.Driver.map(sq.set_index("Driver").best_pct)
    sp = cur(res[res.kind == "sprint"])
    if len(sp):
        s = sp.set_index("Driver")
        out["sprint_position"] = out.Driver.map(s.Position)
        out["sprint_dnf"] = out.Driver.map(s.dnf.astype(float))
        spd = dsc[dsc.kind == "sprint"]
        if len(spd):
            out["sprint_pace_pct"] = out.Driver.map(spd.set_index("Driver").median_corr_pct)
    g = cur(S["grid"])
    if len(g):
        gd = g.set_index("Driver").GridPosition
        out["grid"] = out.Driver.map(gd)
        out["pit_lane_start"] = (out.grid == 0).astype(float)
        out["grid"] = out.grid.replace(0, len(out) + 1)  # pit-lane start: behind the whole field
        if "q_position" in out:
            out["grid_penalty"] = out.grid - out.q_position
        out["grid_source"] = "official"
    elif "q_position" in out and out.q_position.notna().any():
        # live, before the starting grid is published (it comes with the race result in
        # Jolpica): qualifying order, no penalties. Never used in training, where the
        # official grid is always known at the post_quali cut-off.
        out["grid"] = out.q_position.fillna(len(out) + 1).rank(method="first")
        out["pit_lane_start"] = 0.0
        out["grid_penalty"] = 0.0
        out["grid_source"] = "qualifying order"

    # --- relative versions within the event -----------------------------------------------
    for c in ("elo", "S_ewm", "team_q_best_pct_ewm", "team_r_median_corr_pct_ewm"):
        if c in out:
            out[f"{c}_rank"] = out[c].rank(ascending=c in ("team_q_best_pct_ewm", "team_r_median_corr_pct_ewm"))

    out.insert(0, "checkpoint", checkpoint)
    out.insert(0, "round", rnd)
    out.insert(0, "year", year)
    out["cutoff_utc"] = cut
    return out


def build_all(years=None, checkpoints=timeline.CHECKPOINTS) -> pd.DataFrame:
    store = load_store()
    ev = timeline.events()
    if years is not None:
        ev = ev[ev.year.isin(years)]
    parts = []
    for i, e in enumerate(ev.itertuples()):
        for cp in checkpoints:
            parts.append(build(store, e.year, e.round, cp))
        if i % 25 == 0:
            log.info("features %d/%d events", i, len(ev))
    out = pd.concat(parts, ignore_index=True)
    tg = pd.concat([targets(e.year, e.round).assign(year=e.year, round=e.round) for e in ev.itertuples()])
    out = out.merge(tg, on=["year", "round", "Driver"], how="left")
    FEATURES.mkdir(parents=True, exist_ok=True)
    for cp in checkpoints:
        part = out[out.checkpoint == cp]
        part = part.dropna(axis=1, how="all")  # e.g. practice columns before practice
        part.to_parquet(FEATURES / f"features_{cp}.parquet", index=False)
    return out
