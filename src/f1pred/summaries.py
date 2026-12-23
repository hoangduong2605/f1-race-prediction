"""Layer A: per-session summaries.

Each summary is a pure function of ONE session's data, so it is known as soon as that
session is finalised: every row gets the session's `available_utc`. Anything that
needs history (fuel factor per circuit, ratings, form) is layer B (features.py),
which only ever sees summaries available before a checkpoint.

Tables (one parquet each under data/features/summaries/):
    driver_session  pace per driver and session (best, ideal, median clean, top speed)
    runs            consecutive clean-lap runs (practice long runs, race stints)
    race_fit        per dry race: fuel + track factor k and degradation per compound
    results         classification, grid, status, DNF flags (race, sprint, quali)
    lap1            positions gained on lap 1
    pit_loss        green-flag pit stop time losses
    session_flags   SC / VSC / red flag, wet laps, temperatures, rain
    car_profile     per driver fastest lap: corner-class speeds, braking, straights
    circuit_profile per session: full-throttle share, corner mix, top speed, lap length
"""
from __future__ import annotations

import logging
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from f1pred import data, timeline
from f1pred.paths import FEATURES

SUMMARY_DIR = FEATURES / "summaries"
TABLES = ("driver_session", "runs", "race_fit", "results", "lap1", "pit_loss", "session_flags",
          "car_profile", "circuit_profile")
DNF_CODES = {"R", "D", "E", "F", "N"}  # retired, disqualified, excluded, failed to qualify, not classified
DNS_CODES = {"W"}
CORNER_CLASSES = ((0, 120, "slow"), (120, 200, "medium"), (200, 999, "fast"))
log = logging.getLogger("summaries")


# --------------------------------------------------------------------------- pace
def dirty_air_s(year: int, gap_s: pd.Series) -> pd.Series:
    """Time lost per lap when following closely (Gate 1, notebook 06), by rules era.

    The negative 0.5-1 s values measured since 2022 are a selection effect (faster car
    catching up), so they are set to 0.
    """
    near, mid = (0.55, 0.34) if year <= 2021 else (0.23, 0.0) if year <= 2025 else (0.25, 0.0)
    return pd.Series(np.select([gap_s < 0.5, gap_s < 1.0], [near, mid], 0.0), index=gap_s.index)


def gap_ahead_s(L: pd.DataFrame) -> pd.Series:
    """Seconds to the car one position ahead at the end of the lap (races)."""
    t = L.Time.dt.total_seconds()
    df = pd.DataFrame({"lap": L.LapNumber, "pos": L.Position, "t": t}, index=L.index).dropna()
    df = df.sort_values(["lap", "pos"])
    prev_t = df.groupby("lap").t.shift(1)
    prev_pos = df.groupby("lap").pos.shift(1)
    gap = (df.t - prev_t).where(prev_pos == df.pos - 1)
    return gap.reindex(L.index)


def driver_session(L: pd.DataFrame) -> pd.DataFrame:
    valid = L[L.lap_s.notna() & ~L.Deleted.astype(object).fillna(False).astype(bool)]
    g = valid.groupby("Driver")
    out = pd.DataFrame({
        "best_s": g.lap_s.min(),
        "ideal_s": g.s1.min() + g.s2.min() + g.s3.min(),
        "n_laps": L.groupby("Driver").size(),
    })
    clean = L[L.clean]
    out["n_clean"] = clean.groupby("Driver").size()
    out["median_clean_s"] = clean.groupby("Driver").lap_s.median()
    out["top_speed"] = L.groupby("Driver").SpeedST.max()
    if L.is_race.any():  # race pace with the dirty-air correction (Gate 1: rule 6 -> correction)
        c = L[L.clean]
        corr = c.lap_s - dirty_air_s(int(L.year.iat[0]), gap_ahead_s(L).loc[c.index].fillna(99))
        out["median_corr_s"] = corr.groupby(c.Driver).median()
        out["traffic_share"] = (gap_ahead_s(L).loc[c.index] < 1.0).groupby(c.Driver).mean()
    team = L.dropna(subset=["Team"]).groupby("Driver").Team.agg(lambda s: s.mode().iat[0])
    out["Team"] = team
    out["DriverNumber"] = L.groupby("Driver").DriverNumber.first()
    out = out.reset_index()
    out["n_clean"] = out.n_clean.fillna(0).astype(int)
    # ideal lap cannot beat the best lap by more than the sum of sector noise; keep >= 0 gain
    out["ideal_s"] = out[["ideal_s", "best_s"]].min(axis=1)
    pcts = [("best_s", "best_pct"), ("median_clean_s", "median_pct")]
    if "median_corr_s" in out:
        pcts.append(("median_corr_s", "median_corr_pct"))
    for col, name in pcts:
        out[name] = 100 * (out[col] / out[col].min() - 1)
    # teammate gaps (% of lap): defined when exactly two drivers of the team have a value
    for _, col in pcts:
        both = out.dropna(subset=[col]).groupby("Team")[col]
        n = both.transform("size")
        gap = (out[col] - both.transform("sum") + out[col]).where(n == 2)
        out[f"tm_{col}"] = gap.where(gap.abs() <= 3)  # Gate 1: gaps > 3% (crash, rain) are not pace
    return out


def runs(L: pd.DataFrame, min_laps: int = 3) -> pd.DataFrame:
    """Runs of consecutive clean laps on one compound (practice long runs, race stints)."""
    P = L[L.clean & L.Compound.isin(data.SLICKS)].sort_values(["Driver", "Stint", "LapNumber"]).copy()
    if P.empty:
        return pd.DataFrame()
    P["run"] = (P.groupby(["Driver", "Stint"]).LapNumber.diff() != 1).cumsum()
    P["idx"] = P.groupby("run").cumcount()
    rows = []
    for (drv, run), g in P.groupby(["Driver", "run"]):
        if len(g) < min_laps:
            continue
        x, y = g.idx.to_numpy(float), g.lap_s.to_numpy(float)
        slope = np.polyfit(x, y, 1)[0] if len(g) >= 4 else np.nan
        rows.append(dict(Driver=drv, Team=g.Team.iat[0], run=int(run), Stint=g.Stint.iat[0],
                         Compound=g.Compound.iat[0], n=len(g), mean_lap=y.mean(), median_lap=np.median(y),
                         mean_idx=x.mean(), mean_age=g.TyreLife.mean(), mean_lapnum=g.LapNumber.mean(),
                         slope=slope))
    return pd.DataFrame(rows)


def race_fit(L: pd.DataFrame) -> pd.DataFrame:
    """lap = driver + k * lap + compound offset + beta_compound * tyre_age (dry races).

    Port of the notebook 03 regression; one robust pass drops |res| > 3 MAD.
    """
    if L.Compound.isin(data.WET).any():
        return pd.DataFrame()
    g = L[L.clean & L.Compound.isin(data.SLICKS)].dropna(subset=["lap_s", "TyreLife", "LapNumber"])
    if len(g) < 200 or g.Stint.nunique() < 2:
        return pd.DataFrame()
    X, names = [np.ones(len(g)), g.LapNumber.to_numpy(float)], ["const", "k"]
    for d in sorted(g.Driver.unique())[1:]:
        X.append((g.Driver == d).to_numpy(float)); names.append(f"drv_{d}")
    comps = sorted(g.Compound.unique())
    for c in comps[1:]:
        X.append((g.Compound == c).to_numpy(float)); names.append(f"off_{c}")
    for c in comps:
        X.append(((g.Compound == c) * g.TyreLife).to_numpy(float)); names.append(f"deg_{c}")
    X = np.column_stack(X).astype(float)
    y = g.lap_s.to_numpy(float)
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ beta
        mad = np.median(np.abs(res - np.median(res)))
        keep = np.abs(res - np.median(res)) < 3 * 1.4826 * mad
        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    except np.linalg.LinAlgError:
        return pd.DataFrame()
    res = y[keep] - X[keep] @ beta
    sigma2 = res @ res / max(keep.sum() - X.shape[1], 1)
    cov = sigma2 * np.linalg.pinv(X[keep].T @ X[keep])
    b = dict(zip(names, beta))
    med = float(np.median(y))
    row = dict(k=b["k"], k_se=float(np.sqrt(cov[1, 1])), n=int(keep.sum()), median_lap=med,
               k_pct=100 * b["k"] / med)
    for c in ("SOFT", "MEDIUM", "HARD"):
        row[f"deg_{c}"] = b.get(f"deg_{c}", np.nan)
    return pd.DataFrame([row])


# --------------------------------------------------------------------------- results
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def results(R: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    if R.empty:
        return pd.DataFrame()
    out = R[["Abbreviation", "DriverNumber", "TeamName", "Position", "ClassifiedPosition",
             "GridPosition", "Status", "Points", "Laps"]].rename(columns={"Abbreviation": "Driver"}).copy()
    for q in ("Q1", "Q2", "Q3"):
        out[f"{q}_s"] = R[q].dt.total_seconds() if q in R else np.nan
    cls = out.ClassifiedPosition.astype(str).str.strip()
    out["dnf"] = cls.isin(DNF_CODES)
    out["dns"] = cls.isin(DNS_CODES)
    out["classified"] = _num(cls).notna()
    out["Position"] = _num(out.Position)
    out["GridPosition"] = _num(out.GridPosition)
    status = out.Status.fillna("").astype(str).str.lower()
    out["status_class"] = np.select(
        [~out.dnf, status.str.contains("collision|accident|crash|spun|damage|puncture"),
         status.str.contains("retired|^$")],
        ["finished", "incident", "retired_unspecified"], "mechanical")
    if not L.empty:  # FastF1 results may miss the team for reserve drivers
        team = L.dropna(subset=["Team"]).groupby("Driver").Team.first()
        out["Team"] = out.Driver.map(team).fillna(out.TeamName)
    else:
        out["Team"] = out.TeamName
    return out


def lap1(L: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    if res.empty or L.empty:
        return pd.DataFrame()
    p1 = L[L.LapNumber == 1][["Driver", "Position"]].rename(columns={"Position": "pos_lap1"})
    out = res[["Driver", "GridPosition"]].merge(p1, on="Driver")
    out = out[out.GridPosition > 0].copy()
    out["gain"] = out.GridPosition - out.pos_lap1
    return out


def pit_loss(L: pd.DataFrame) -> pd.DataFrame:
    r = L.sort_values(["Driver", "LapNumber"]).copy()
    if r.empty:
        return pd.DataFrame()
    g = r.groupby("Driver")
    r["next_lap_s"] = g.lap_s.shift(-1)
    r["next_out"] = g.PitOutTime.shift(-1).notna()
    r["next_ts"] = g.TrackStatus.shift(-1)
    med = r[r.clean].groupby("Driver").lap_s.median().rename("med")
    st = r[r.PitInTime.notna() & r.next_out & (r.LapNumber > 1)].join(med, on="Driver")
    green = st.TrackStatus.fillna("").astype(str).str.strip().eq("1") & \
        st.next_ts.fillna("").astype(str).str.strip().eq("1")
    st = st[green].copy()
    st["loss"] = st.lap_s + st.next_lap_s - 2 * st.med
    st = st[(st.loss > 5) & (st.loss < 60)]  # drive-throughs, penalties, damage
    return st[["Driver", "Team", "LapNumber", "loss"]].reset_index(drop=True)


def session_flags(L: pd.DataFrame, TS: pd.DataFrame, W: pd.DataFrame) -> pd.DataFrame:
    codes = set("".join(TS.Status.fillna("").astype(str))) if not TS.empty else set()
    lap_codes = set("".join(L.TrackStatus.fillna("").astype(str)))
    codes |= lap_codes
    comp = L.Compound.fillna("")
    row = dict(sc="4" in codes, vsc=bool({"6", "7"} & codes), red="5" in codes,
               wet_lap_share=float(comp.isin(data.WET).mean()) if len(L) else np.nan,
               n_laps_max=float(L.LapNumber.max()) if len(L) else np.nan)
    if not W.empty:
        row.update(air_temp=W.AirTemp.mean(), track_temp=W.TrackTemp.mean(), humidity=W.Humidity.mean(),
                   pressure=W.Pressure.mean(), rain_share=W.Rainfall.astype(object).fillna(False).astype(bool).mean(),
                   wind_speed=W.WindSpeed.mean())
    row["wet"] = bool(row["wet_lap_share"] > 0.1) if np.isfinite(row["wet_lap_share"]) else False
    return pd.DataFrame([row])


# --------------------------------------------------------------------------- telemetry
def _straights(d, v, th, t, min_len=300):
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
            sv, sd, st = v[i:j + 1], d[i:j + 1], t[i:j + 1]
            falling = (np.diff(sv) < 0) & (sv[1:] > 200)
            k200, k280 = np.argmax(sv >= 200), np.argmax(sv >= 280)
            acc = st[k280] - st[k200] if sv[k200] >= 200 and sv[k280] >= 280 and k280 > k200 else np.nan
            out.append((sd[-1] - sd[0], sv.max(), sv.max() - sv[-1], float(np.diff(sd)[falling].sum()), acc))
        i = j + 1
    return out


def _corners(d, v, br, th, corner_m):
    out = []
    for num, cm in corner_m:
        w = np.where(np.abs(d - cm) <= 120)[0]
        if len(w) < 2:
            continue
        i = w[np.argmin(v[w])]
        j = i
        while j > 0 and d[i] - d[j - 1] <= 400 and (br[j - 1] or not br[j]):
            j -= 1
            if br[j] and (j == 0 or not br[j - 1]):
                break
        out.append((num, v[i], d[i] - d[j] if br[j] else np.nan))
    return out


def car_profile(T: pd.DataFrame | None, corners: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per driver fastest-lap metrics and the session's circuit profile."""
    if T is None or T.empty:
        return pd.DataFrame(), pd.DataFrame()
    corner_m = list(corners[["Number", "Distance"]].itertuples(index=False, name=None)) if corners is not None else []
    rows, crow = [], []
    for drv, lap in T.groupby("Driver"):
        lap = lap.sort_values("Distance").dropna(subset=["Distance", "Speed"])
        if len(lap) < 50:
            continue
        d, v = lap.Distance.to_numpy(float), lap.Speed.to_numpy(float)
        th = lap.Throttle.to_numpy(float)
        br = lap.Brake.astype(object).fillna(False).astype(bool).to_numpy()
        t = lap.SessionTime.dt.total_seconds().to_numpy()
        dd = np.diff(d, prepend=d[0])
        row = dict(Driver=drv, lap_m=d[-1] - d[0], v_max=v.max(), v_mean=np.average(v, weights=dd + 1e-9),
                   full_throttle_share=float(dd[th >= 98].sum() / max(dd.sum(), 1)),
                   brake_share=float(dd[br].sum() / max(dd.sum(), 1)))
        s = _straights(d, v, th, t)
        if s:
            a = np.array(s, float)
            row.update(n_straights=len(s), straight_peak=np.nanmedian(a[:, 1]), clip_kmh=np.nanmedian(a[:, 2]),
                       clip_m=np.nansum(a[:, 3]), t_200_280=np.nanmedian(a[:, 4]) if np.isfinite(a[:, 4]).any() else np.nan)
        for num, vmin, bdist in _corners(d, v, br, th, corner_m):
            crow.append(dict(Driver=drv, Number=num, min_speed=vmin, brake_dist=bdist))
        rows.append(row)
    prof = pd.DataFrame(rows)
    if prof.empty:
        return prof, pd.DataFrame()
    circ = dict(lap_m=prof.lap_m.median(), v_max=prof.v_max.median(), v_mean=prof.v_mean.median(),
                full_throttle_share=prof.full_throttle_share.median(), brake_share=prof.brake_share.median())
    if crow:
        C = pd.DataFrame(crow)
        med = C.groupby("Number").min_speed.median()
        cls = pd.cut(med, [lo for lo, _, _ in CORNER_CLASSES] + [CORNER_CLASSES[-1][1]],
                     labels=[n for _, _, n in CORNER_CLASSES])
        C["cls"] = C.Number.map(cls)
        C["v_z"] = C.groupby("Number").min_speed.transform(lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else s * 0)
        C["brake_rel"] = C.brake_dist - C.groupby("Number").brake_dist.transform("median")
        z = C.pivot_table(index="Driver", columns="cls", values="v_z", aggfunc="mean", observed=False)
        z.columns = [f"corner_z_{c}" for c in z.columns]
        b = C.groupby("Driver").brake_rel.mean().rename("brake_rel_m")
        prof = prof.merge(z, left_on="Driver", right_index=True, how="left").merge(b, left_on="Driver",
                                                                                     right_index=True, how="left")
        n = cls.value_counts()
        for _, _, name in CORNER_CLASSES:
            circ[f"n_{name}_corners"] = int(n.get(name, 0))
    return prof, pd.DataFrame([circ])


# --------------------------------------------------------------------------- driver
def summarize(key: str, L: pd.DataFrame, R: pd.DataFrame, TS: pd.DataFrame, W: pd.DataFrame,
              corners: pd.DataFrame | None, T: pd.DataFrame | None, kind: str) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    if not L.empty:
        out["driver_session"] = driver_session(L)
    if kind in ("practice", "race", "sprint", "testing") and not L.empty:
        out["runs"] = runs(L)
    if kind == "race" and not L.empty:
        out["race_fit"] = race_fit(L)
        out["pit_loss"] = pit_loss(L)
    if kind in ("race", "sprint", "quali", "sprint_quali"):
        out["results"] = results(R, L)
    if kind in ("race", "sprint"):
        out["lap1"] = lap1(L, out["results"])
    out["session_flags"] = session_flags(L, TS, W)
    if kind in ("quali", "sprint_quali", "practice", "testing"):
        prof, circ = car_profile(T, corners)
        if len(prof) and "driver_session" in out:
            prof = prof.merge(out["driver_session"][["Driver", "Team"]], on="Driver", how="left")
        out["car_profile"], out["circuit_profile"] = prof, circ
    return {k: v for k, v in out.items() if v is not None and not v.empty}


def _one(key: str) -> dict[str, pd.DataFrame]:
    s = timeline.sessions().set_index("key").loc[key]
    L = data.laps([key])
    R_all = data.table("results")
    R = R_all[R_all.key == key]
    # some practice sessions have no team names (2026 R05 FP1, R06 FP2, one 2020 driver):
    # teams are fixed for the weekend (entry list), take them from the event's other sessions
    if len(L) and L.Team.fillna("").eq("").any():
        ev = R_all[(R_all.year == s.year) & (R_all["round"] == s["round"]) & R_all.TeamName.fillna("").ne("")]
        team = ev.drop_duplicates("Abbreviation").set_index("Abbreviation").TeamName
        L = L.copy()
        L["Team"] = L.Team.where(L.Team.fillna("").ne(""), L.Driver.map(team))
    TS = data.table("track_status"); TS = TS[TS.key == key]
    W = data.table("weather"); W = W[W.key == key]
    C = data.table("corners")
    C = C[(C.year == s.year) & (C["round"] == s["round"])] if not s.is_testing else None
    if C is not None and "key" in C:
        C = C[C.key == C.key.iloc[0]] if len(C) else C  # one layout per event
    T = data.telemetry_fastest(key) if s.kind in ("quali", "sprint_quali", "practice", "testing") else None
    res = summarize(key, L, R, TS, W, C, T, s.kind)
    meta = dict(key=key, year=int(s.year), round=int(s["round"]), session=s.session, kind=s.kind,
                available_utc=s.available_utc)
    return {k: v.assign(**meta) for k, v in res.items()}


def build_all(keys=None, workers: int = 4) -> dict[str, pd.DataFrame]:
    keys = list(timeline.sessions().key) if keys is None else list(keys)
    parts: dict[str, list] = {t: [] for t in TABLES}
    with ProcessPoolExecutor(workers) as ex:
        for i, res in enumerate(ex.map(_one, keys, chunksize=4)):
            for k, v in res.items():
                parts[k].append(v)
            if i % 50 == 0:
                log.info("summaries %d/%d", i, len(keys))
    out = {k: pd.concat(v, ignore_index=True) for k, v in parts.items() if v}
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    for k, v in out.items():
        v.to_parquet(SUMMARY_DIR / f"{k}.parquet", index=False)
    return out


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(SUMMARY_DIR / f"{name}.parquet")


def summarize_partial(key: str, lap_index) -> dict[str, pd.DataFrame]:
    """Summaries of a session that was still running: only its finished laps, no
    classification and no fastest-lap telemetry (both exist only after the end)."""
    s = timeline.sessions().set_index("key").loc[key]
    L = data.laps([key])
    L = L.loc[L.index.intersection(lap_index)]
    TS = data.table("track_status"); TS = TS[TS.key == key].iloc[0:0]
    W = data.table("weather"); W = W[W.key == key].iloc[0:0]
    res = summarize(key, L, pd.DataFrame(), TS, W, None, None, "practice" if s.kind == "practice" else "partial")
    res = {k: v for k, v in res.items() if k in ("driver_session", "runs", "session_flags")}
    meta = dict(key=key, year=int(s.year), round=int(s["round"]), session=s.session, kind=s.kind,
                available_utc=s.available_utc)
    return {k: v.assign(**meta) for k, v in res.items()}
