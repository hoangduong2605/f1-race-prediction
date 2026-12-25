"""Predict one race weekend at one checkpoint: the six outputs of the plan.

    1. predicted finishing order: expected position and a usual range (10-90 %)
    2. probabilities: win, podium, top 10, DNF
    3. driver form: index 0-100 and its trend over the last 3 events
    4. race context: safety car, pit stops, overtaking difficulty, rain
    5. teammate head-to-head: P(finishing ahead of the teammate)
    6. explanation: SHAP contributions per driver, in plain words and finishing places

The models are trained on every event with a result before the predicted one, with
the configuration chosen in Phase 3 (data/models/config_*.json, mc_*.json). Features
come from features.build at the checkpoint cutoff, so the same leak rules apply.
"""
from __future__ import annotations

import json
import logging
import re
import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from f1pred import explain, features, timeline, weather
from f1pred.models import backtest, data, dnf, rankers, simulate
from f1pred.paths import PROCESSED, ROOT

log = logging.getLogger("predict")
OUT = ROOT / "predictions"
LOG_FILE = OUT / "log.csv"
DEFAULT_SC = 0.75


@dataclass
class Prediction:
    drivers: pd.DataFrame
    context: dict
    shap: pd.DataFrame
    meta: dict


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def event_dir(year: int, rnd: int) -> "Path":  # noqa: F821
    ev = timeline.events().set_index(["year", "round"]).loc[(year, rnd)]
    return OUT / str(year) / f"{rnd:02d}-{slug(ev.race_name)}"


@lru_cache(maxsize=1)
def store() -> features.Store:
    return features.load_store()


# --------------------------------------------------------------------------- context
def _circuit_history(circuit: str, before_year: int) -> dict:
    res = pd.read_parquet(PROCESSED / "jolpica_results.parquet")
    pits = pd.read_parquet(PROCESSED / "jolpica_pitstops.parquet")
    res = res[res.season < before_year]
    out: dict = {}
    # overtaking difficulty: rank correlation of grid and finish among classified cars
    rs = res[res.position_text.astype(str).str.isdigit() & (pd.to_numeric(res.grid, errors="coerce") > 0)].copy()
    rs["grid"] = pd.to_numeric(rs.grid)
    rs["position"] = pd.to_numeric(rs.position)
    per = rs.groupby(["season", "circuit_id"]).apply(
        lambda g: g.grid.corr(g.position, method="spearman"), include_groups=False).rename("rho").reset_index()
    by_circuit = per.groupby("circuit_id").rho.mean()
    if circuit in by_circuit:
        out["grid_finish_corr"] = round(float(by_circuit[circuit]), 3)
        out["overtaking_difficulty_pct"] = round(float((by_circuit <= by_circuit[circuit]).mean() * 100))
        out["editions"] = int((per.circuit_id == circuit).sum())
    # pit stops per classified driver, last 4 editions at the circuit
    pc = pits[(pits.circuit_id == circuit) & (pits.season < before_year)]
    if len(pc):
        last = sorted(pc.season.unique())[-4:]
        stops = pc[pc.season.isin(last)].groupby(["season", "driver_id"]).stop.max()
        fin = rs[(rs.circuit_id == circuit) & rs.season.isin(last)][["season", "driver_id"]]
        s = stops.reindex(pd.MultiIndex.from_frame(fin)).dropna()
        out["pit_stops_expected"] = round(float(s.mean()), 2) if len(s) else None
        out["pit_stops_seasons"] = [int(x) for x in last]
    return out


def _sc_history(circuit: str, now_idx: float) -> dict:
    fl = store()["session_flags"]
    fl = fl[(fl.kind == "race") & (fl.event_idx < now_idx)]
    c = fl[fl.circuit_id == circuit]
    return dict(sc_rate_all_races=round(float((fl.sc | fl.vsc | fl.red).mean()), 3) if len(fl) else None,
                sc_rate_this_circuit=round(float((c.sc | c.vsc | c.red).mean()), 3) if len(c) else None,
                sc_circuit_races=int(len(c)))


def _rain(X: pd.DataFrame, year: int, rnd: int, circuit: str, cutoff: pd.Timestamp) -> dict:
    lf = weather.live_forecasts()
    lf = lf[(lf.year == year) & (lf["round"] == rnd) & (lf.available_utc <= cutoff)] if len(lf) else lf
    out: dict = {}
    if "wx_precipitation" in X and X.wx_precipitation.notna().any():
        out["forecast_precipitation_mm"] = round(float(X.wx_precipitation.iat[0]), 2)
        out["forecast_temperature_c"] = round(float(X.wx_temperature_2m.iat[0]), 1)
        out["forecast_lead_days"] = int(X.wx_lead_days.iat[0])
        out["rain_expected"] = bool(X.wx_rain.iat[0] > 0)
        out["source"] = "live forecast" if len(lf) else "archived forecast"
    # climatology: share of past races here with rain in the race window (ERA5)
    W = weather.race_windows()
    ev = timeline.events()[["year", "round", "circuit_id", "event_idx"]]
    W = W.merge(ev, on=["year", "round"])
    now = float(ev.set_index(["year", "round"]).event_idx.loc[(year, rnd)])
    c = W[(W.circuit_id == circuit) & (W.event_idx < now)].dropna(subset=["era5_precipitation"])
    if len(c):
        out["rain_climatology"] = round(float((c.era5_precipitation > weather.RAIN_MM).mean()), 3)
        out["climatology_races"] = int(len(c))
    return out


# --------------------------------------------------------------------------- form
def _form(X: pd.DataFrame, train: pd.DataFrame, e: float, year: int) -> pd.DataFrame:
    """Form index: percentile of the driver's form S_ewm among all driver-weekends
    before this one (50 = typical F1 driver; S is relative to teammate and car)."""
    ref = np.sort(train.S_ewm.dropna().to_numpy())
    pct = lambda v: np.searchsorted(ref, v) / len(ref) * 100 if len(ref) else np.nan  # noqa: E731
    out = pd.DataFrame(index=X.index)
    out["form_index"] = [round(float(pct(v)), 1) if pd.notna(v) else np.nan for v in X.S_ewm]
    # trend within the season only: earlier seasons are down-weighted in the form, so a
    # comparison across the season break would show a change that is not there
    past = train[train.year == year][["event_idx", "Driver", "S_ewm"]].dropna()
    prev = []
    for d in X.Driver:
        p = past[past.Driver == d].sort_values("event_idx")
        prev.append(p.S_ewm.iloc[-3] if len(p) >= 3 else np.nan)
    out["form_index_3_events_ago"] = [round(float(pct(v)), 1) if pd.notna(v) else np.nan for v in prev]
    out["form_trend"] = (out.form_index - out.form_index_3_events_ago).round(1)
    return out


# --------------------------------------------------------------------------- predict
def predict(year: int, rnd: int, checkpoint: str, n_sims: int = simulate.N_SIMS) -> Prediction:
    ev = timeline.events().set_index(["year", "round"]).loc[(year, rnd)]
    e = float(ev.event_idx)
    cut = timeline.cutoff(year, rnd, checkpoint)
    X_all = data.load(checkpoint)
    cols = data.feature_cols(X_all)
    train = X_all[X_all.event_idx < e]
    cfg = backtest.load_config(checkpoint)
    mc = json.loads((backtest.MODELS / f"mc_{checkpoint}.json").read_text())

    X = features.build(store(), year, rnd, checkpoint)
    X["event_idx"] = e
    provisional = bool(X["provisional"].any()) if "provisional" in X else False

    ens = rankers.fit(train, cols, year, cfg)
    dm = dnf.fit(train, cols, mc["dnf_model"])
    score = ens.score(X)
    p_dnf = dm.predict(X)
    sc = float(X.sc_rate.iat[0]) if "sc_rate" in X and pd.notna(X.sc_rate.iat[0]) else DEFAULT_SC
    pos = simulate.positions(score, p_dnf, sc, mc["sigma"], mc["sc_boost"], n=n_sims,
                             seed=zlib.crc32(f"{year}/{rnd}/{checkpoint}".encode()), gamma=mc.get("gamma", 0.0))
    S = simulate.summarize(simulate.position_matrix(pos))

    D = X[["Driver", "DriverNumber", "Team"]].copy()
    D["score"] = score
    D["pred_rank"] = (-D.score).rank(method="first").astype(int)
    D["exp_position"] = S.exp_position.round(2).to_numpy()
    D["range_low"] = (np.quantile(pos, 0.1, axis=0) + 1).astype(int)
    D["range_high"] = (np.quantile(pos, 0.9, axis=0) + 1).astype(int)
    for c in ("p_win", "p_podium", "p_top10"):
        D[c] = S[c].round(4).to_numpy()
    D["p_dnf"] = np.round(p_dnf, 4)
    # teammate head-to-head
    beat = np.full(len(D), np.nan)
    mate = [""] * len(D)
    for i, (d, t) in enumerate(zip(D.Driver, D.Team)):
        js = [j for j, t2 in enumerate(D.Team) if t2 == t and j != i]
        if js:
            beat[i] = float((pos[:, i] < pos[:, js[0]]).mean())
            mate[i] = D.Driver.iat[js[0]]
    D["teammate"] = mate
    D["p_beat_teammate"] = np.round(beat, 4)
    D = D.join(_form(X, train, e, year))
    if checkpoint != "pre_weekend" and "grid" in X:
        D["grid"] = X.grid.to_numpy()
    D = D.sort_values("pred_rank").reset_index(drop=True)

    # explanation: SHAP of both rankers, blended like the score, in finishing places
    why = explain.explain(ens, X, score, S.exp_position.to_numpy())

    ctx = dict(safety_car_probability_model=round(sc, 3), **_sc_history(ev.circuit_id, e),
               **_circuit_history(ev.circuit_id, year), rain=_rain(X, year, rnd, ev.circuit_id, cut))
    now = pd.Timestamp.now(tz="UTC")
    meta = dict(year=year, round=rnd, race_name=ev.race_name, circuit_id=ev.circuit_id,
                checkpoint=checkpoint, cutoff_utc=cut.isoformat(), race_start_utc=ev.race_start.isoformat(),
                generated_utc=now.isoformat(timespec="seconds"),
                backfill=bool(now >= ev.race_start), calendar_estimated=bool(ev.get("calendar_estimated", False)),
                provisional_entry_list=provisional, train_events=int(train.event_idx.nunique()),
                n_sims=n_sims, sigma=mc["sigma"], sc_boost=mc["sc_boost"], gamma=mc.get("gamma", 0.0),
                dnf_model=mc["dnf_model"],
                grid_source=str(X.grid_source.iat[0]) if "grid_source" in X and pd.notna(X.grid_source.iat[0]) else None)
    meta["baseline_position"] = round(explain.baseline_position(S.exp_position.to_numpy()), 2)
    return Prediction(D, ctx, why, meta)


# --------------------------------------------------------------------------- output
def _markdown(P: Prediction) -> str:
    m, D = P.meta, P.drivers
    lines = [f"# {m['year']} {m['race_name']}: {m['checkpoint'].replace('_', ' ')}", "",
             f"Data cut-off {m['cutoff_utc'][:16].replace('T', ' ')} UTC, generated "
             f"{m['generated_utc'][:16].replace('T', ' ')} UTC"
             + (" (made after the race, for testing)" if m["backfill"] else "") + "."]
    if m["calendar_estimated"] or m["provisional_entry_list"]:
        lines.append("Provisional: " + ", ".join(x for x, f in (("estimated session times", m["calendar_estimated"]),
                                                                ("entry list not yet published", m["provisional_entry_list"])) if f) + ".")
    t = D[["pred_rank", "Driver", "Team", "exp_position", "range_low", "range_high", "p_win", "p_podium",
           "p_top10", "p_dnf", "form_index", "p_beat_teammate"]].copy()
    t["range"] = "P" + t.range_low.astype(str) + "–P" + t.range_high.astype(str)
    for c in ("p_win", "p_podium", "p_top10", "p_dnf", "p_beat_teammate"):
        t[c] = (t[c] * 100).round(0).astype("Int64").astype(str) + "%"
    t = t.drop(columns=["range_low", "range_high"]).rename(columns={
        "pred_rank": "#", "exp_position": "expected", "p_win": "win", "p_podium": "podium", "p_top10": "top 10",
        "p_dnf": "retires", "form_index": "form", "p_beat_teammate": "beats teammate"})
    lines += ["", t.to_markdown(index=False), "", "Context: " + json.dumps(P.context), ""]
    return "\n".join(lines)


def save(P: Prediction, force: bool = False) -> "Path | None":  # noqa: F821
    """Write the prediction files and its rows in the public log.

    A prediction published before the race is never replaced by one generated after
    the start (a backfill), unless force=True: the log must show what was predicted
    in advance."""
    d = event_dir(P.meta["year"], P.meta["round"])
    d.mkdir(parents=True, exist_ok=True)
    cp = P.meta["checkpoint"]
    old_meta = d / f"{cp}.json"
    if not force and P.meta["backfill"] and old_meta.exists() \
            and not json.loads(old_meta.read_text())["meta"].get("backfill", True):
        log.warning("%s: keeping the prediction published before the race", old_meta)
        return None
    P.drivers.to_csv(d / f"{cp}.csv", index=False)
    P.shap.to_csv(d / f"{cp}_shap.csv", index=False)
    (d / f"{cp}.json").write_text(json.dumps(dict(meta=P.meta, context=P.context), indent=1, default=str))
    (d / f"{cp}.md").write_text(_markdown(P))
    # public prediction log: one row per driver, event and checkpoint (rerun replaces)
    cols = ["Driver", "Team", "pred_rank", "exp_position", "p_win", "p_podium", "p_top10", "p_dnf"]
    rows = P.drivers[cols].assign(year=P.meta["year"], round=P.meta["round"], race_name=P.meta["race_name"],
                                  checkpoint=cp, cutoff_utc=P.meta["cutoff_utc"],
                                  generated_utc=P.meta["generated_utc"], backfill=P.meta["backfill"])
    rows = rows[["year", "round", "race_name", "checkpoint", "cutoff_utc", "generated_utc", "backfill"] + cols]
    if LOG_FILE.exists():
        old = pd.read_csv(LOG_FILE)
        old = old[~((old.year == P.meta["year"]) & (old["round"] == P.meta["round"]) & (old.checkpoint == cp))]
        rows = pd.concat([old, rows], ignore_index=True)
    rows.sort_values(["year", "round", "checkpoint", "pred_rank"]).to_csv(LOG_FILE, index=False)
    return d


def score_log() -> pd.DataFrame:
    """Join the prediction log with real results (when known) and write scores.csv."""
    if not LOG_FILE.exists():
        return pd.DataFrame()
    L = pd.read_csv(LOG_FILE)
    res = features.summaries.load("results")
    res = res[res.kind == "race"][["year", "round", "Driver", "Position", "classified", "dnf"]]
    M = L.merge(res, on=["year", "round", "Driver"], how="inner")
    if M.empty:
        return M
    from f1pred.models import metrics
    rows = []
    for (y, r, cp), g in M.groupby(["year", "round", "checkpoint"]):
        g = g[g.Position.notna()]
        m = metrics.event_metrics(g.pred_rank.to_numpy(), g.Position.to_numpy())
        win = g.loc[g.p_win.idxmax()]
        rows.append(dict(year=y, round=r, race_name=g.race_name.iat[0], checkpoint=cp, backfill=bool(g.backfill.iat[0]),
                         favourite=win.Driver, favourite_p_win=win.p_win,
                         actual_winner=g.loc[g.Position.idxmin()].Driver,
                         **{("winner_hit" if k == "winner" else k): round(v, 3) for k, v in m.items()}))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "scores.csv", index=False)
    return S
