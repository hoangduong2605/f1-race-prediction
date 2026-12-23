"""F1 Race Prediction: Streamlit app.

Reads only precomputed files in predictions/ (written by scripts/predict.py and
f1pred.app_data). It never calls FastF1 or trains a model, so it stays fast and
within the data providers' rate limits.
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "predictions"
CHECKPOINT_LABEL = {"pre_weekend": "Before the weekend (Thursday)",
                    "post_practice": "After practice (Friday)",
                    "post_quali": "After qualifying (Saturday)"}
ORDER = list(CHECKPOINT_LABEL)

FEATURE_LABELS = {
    "elo": "Elo rating (driver + car)", "elo_rank": "Elo rank in the field", "elo_car": "Car Elo rating",
    "elo_driver": "Driver Elo rating", "S_ewm": "Driver form", "S_ewm_rank": "Driver form rank",
    "c_quali_ewm": "Quali pace vs teammate (recent)", "c_race_ewm": "Race pace vs teammate (recent)",
    "team_r_median_corr_pct_ewm": "Team race pace (recent races)",
    "team_r_median_corr_pct_ewm_rank": "Team race pace rank",
    "team_q_best_pct_ewm": "Team qualifying pace (recent)", "team_q_best_pct_ewm_rank": "Team qualifying pace rank",
    "team_corner_z_fast_ewm": "Team speed in fast corners", "team_corner_z_medium_ewm": "Team speed in medium corners",
    "team_corner_z_slow_ewm": "Team speed in slow corners", "team_dnf_f_ewm": "Team retirement rate",
    "gain_rel_ewm": "Places gained on lap 1", "starts": "Career starts", "grid": "Starting grid position",
    "q_position": "Qualifying position", "q_ideal_pct": "Ideal quali lap (gap to best, %)",
    "q_best_pct": "Best quali lap (gap to best, %)", "fp_best_pct": "Best practice lap (gap, %)",
    "fp_team_lr_pct": "Team long-run pace in practice", "fp_corner_z_medium": "Practice speed in medium corners",
    "track_fit_corners": "Car fit to this track's corners", "sc_rate": "Safety car rate",
    "wx_temperature_2m": "Forecast air temperature", "wx_precipitation": "Forecast rain",
}

st.set_page_config(page_title="F1 Race Prediction", page_icon="🏁", layout="wide")


# --------------------------------------------------------------------------- data
@st.cache_data(ttl=600)
def catalogue() -> pd.DataFrame:
    rows = []
    for f in sorted(PRED.glob("*/*/*.json")):
        m = json.loads(f.read_text())["meta"]
        rows.append(dict(year=m["year"], round=m["round"], race_name=m["race_name"], checkpoint=m["checkpoint"],
                         folder=str(f.parent), race_start=m["race_start_utc"]))
    return pd.DataFrame(rows)


@st.cache_data(ttl=600)
def load_prediction(folder: str, cp: str):
    d = Path(folder)
    meta = json.loads((d / f"{cp}.json").read_text())
    return pd.read_csv(d / f"{cp}.csv"), pd.read_csv(d / f"{cp}_shap.csv"), meta["meta"], meta["context"]


@st.cache_data(ttl=600)
def read_csv(name: str) -> pd.DataFrame:
    f = PRED / name
    return pd.read_csv(f) if f.exists() else pd.DataFrame()


def pct(x) -> str:
    return "–" if pd.isna(x) else f"{x:.0%}"


# --------------------------------------------------------------------------- sidebar
cat = catalogue()
st.sidebar.title("🏁 F1 Race Prediction")
if cat.empty:
    st.info("No predictions yet.")
    st.stop()
events = cat.drop_duplicates(["year", "round"]).sort_values(["year", "round"], ascending=False)
labels = [f"{r.year} R{r['round']:02d} · {r.race_name}" for _, r in events.iterrows()]
choice = st.sidebar.selectbox("Race weekend", labels)
ev = events.iloc[labels.index(choice)]
cps = [c for c in ORDER if c in set(cat[(cat.year == ev.year) & (cat["round"] == ev["round"])].checkpoint)]
cp = st.sidebar.radio("Prediction checkpoint", cps, index=len(cps) - 1, format_func=CHECKPOINT_LABEL.get)
st.sidebar.caption("Each checkpoint uses only data known at that moment: history before the weekend, "
                   "then practice, then qualifying and the grid.")

D, SH, meta, ctx = load_prediction(ev.folder, cp)

# --------------------------------------------------------------------------- header
st.title(f"{meta['year']} {meta['race_name']}")
st.caption(f"{CHECKPOINT_LABEL[cp]} · data cut-off {meta['cutoff_utc'][:16].replace('T', ' ')} UTC · "
           f"{meta['n_sims']:,} simulated races · trained on {meta['train_events']} earlier weekends")
if meta.get("backfill"):
    st.info("Backfill: this prediction was generated after the race, for evaluation. The model "
            "was trained only on races before this weekend, and the features use only data known at the cut-off.")
if meta.get("calendar_estimated") or meta.get("provisional_entry_list"):
    st.warning("Provisional: " + "; ".join(t for t, f in (
        ("session times are estimated until the official timetable is published", meta.get("calendar_estimated")),
        ("the line-up is carried over from the last race until the entry list is published",
         meta.get("provisional_entry_list"))) if f) + ".")

tab_pred, tab_form, tab_ctx, tab_tm, tab_why, tab_rec = st.tabs(
    ["Prediction", "Driver form", "Race context", "Teammates", "Why?", "Track record"])

# --------------------------------------------------------------------------- prediction
with tab_pred:
    top = D.nlargest(3, "p_win")
    cols = st.columns(3)
    for c, (_, r) in zip(cols, top.iterrows()):
        c.metric(f"{r.Driver} · {r.Team}", f"{r.p_win:.0%} win")
        c.caption(f"{r.p_podium:.0%} podium · {r.p_top10:.0%} top 10")
    show = D[["pred_rank", "Driver", "Team", "exp_position", "range_low", "range_high",
              "p_win", "p_podium", "p_top10", "p_dnf"] + (["grid"] if "grid" in D else [])].copy()
    show["usual range"] = "P" + show.range_low.astype(str) + "–P" + show.range_high.astype(str)
    show = show.drop(columns=["range_low", "range_high"])
    st.dataframe(
        show, hide_index=True, use_container_width=True, height=36 * (len(show) + 1),
        column_config={
            "pred_rank": st.column_config.NumberColumn("#"),
            "exp_position": st.column_config.NumberColumn("expected position", format="%.1f"),
            "p_win": st.column_config.ProgressColumn("win", format="percent", min_value=0, max_value=1),
            "p_podium": st.column_config.ProgressColumn("podium", format="percent", min_value=0, max_value=1),
            "p_top10": st.column_config.ProgressColumn("top 10", format="percent", min_value=0, max_value=1),
            "p_dnf": st.column_config.NumberColumn("DNF", format="percent"),
        })
    st.caption("Usual range: 10th to 90th percentile of the simulated finishing position.")

# --------------------------------------------------------------------------- form
with tab_form:
    st.markdown("**Form index (0–100)**: where the driver's recent form sits among all F1 driver-weekends "
                "since 2018 (50 = typical). It compares drivers with their teammate and their car, so a "
                "midfield driver can have high form.")
    F = D[["Driver", "Team", "form_index", "form_trend"]].sort_values("form_index", ascending=False)
    st.dataframe(F, hide_index=True, use_container_width=True, column_config={
        "form_index": st.column_config.ProgressColumn("form", format="%.0f", min_value=0, max_value=100),
        "form_trend": st.column_config.NumberColumn("trend (3 events)", format="%+.1f",
                                                    help="Change over the last 3 races of this season")})
    H = read_csv("form_history.csv")
    if len(H):
        pick = st.multiselect("Form over time", sorted(D.Driver), default=list(D.nsmallest(4, "pred_rank").Driver))
        h = H[H.Driver.isin(pick)].copy()
        h["event"] = h.year.astype(str) + " R" + h["round"].astype(str).str.zfill(2)
        st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
            x=alt.X("event_idx:Q", title="race weekend (chronological)"),
            y=alt.Y("form_index:Q", title="form index", scale=alt.Scale(domain=[0, 100])),
            color="Driver:N", tooltip=["Driver", "event", "race_name", "form_index"]), use_container_width=True)

# --------------------------------------------------------------------------- context
with tab_ctx:
    rain = ctx.get("rain", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Safety car", pct(ctx.get("safety_car_probability_model")),
              help="Share of all past races with a safety car, virtual safety car or red flag (used by the simulation).")
    c1.caption(f"This circuit: {pct(ctx.get('sc_rate_this_circuit'))} of {ctx.get('sc_circuit_races', 0)} races")
    c2.metric("Pit stops", ctx.get("pit_stops_expected") or "–",
              help="Average stops per classified driver in the last 4 races here.")
    c3.metric("Overtaking", f"{ctx.get('overtaking_difficulty_pct', '–')} / 100",
              help="Difficulty 0-100: percentile among circuits of the grid-to-finish rank correlation (higher = harder to overtake).")
    c3.caption(f"Grid–finish correlation {ctx.get('grid_finish_corr', '–')}")
    if "forecast_precipitation_mm" in rain:
        c4.metric("Rain", "expected" if rain["rain_expected"] else "not expected",
                  help=f"{rain['source']}, {rain['forecast_lead_days']} day(s) ahead")
        c4.caption(f"{rain['forecast_precipitation_mm']} mm in the race window, {rain['forecast_temperature_c']} °C")
    else:
        c4.metric("Rain (history)", pct(rain.get("rain_climatology")),
                  help="No forecast yet: share of past races here with rain in the race window.")

# --------------------------------------------------------------------------- teammates
with tab_tm:
    T = D[D.teammate.notna() & (D.teammate != "")][["Team", "Driver", "teammate", "p_beat_teammate"]]
    T = T[T.p_beat_teammate >= 0.5].sort_values("p_beat_teammate", ascending=False)
    st.dataframe(T.rename(columns={"Driver": "favourite", "teammate": "against"}), hide_index=True,
                 use_container_width=True, column_config={"p_beat_teammate": st.column_config.ProgressColumn(
                     "P(finishes ahead)", format="percent", min_value=0, max_value=1)})

# --------------------------------------------------------------------------- explanation
with tab_why:
    drv = st.selectbox("Driver", list(D.Driver))
    s = SH[SH.Driver == drv].copy()
    s["direction"] = s.shap.map(lambda v: "moves up" if v > 0 else "moves down")
    s["factor"] = s.feature.map(FEATURE_LABELS).fillna(s.feature)
    st.altair_chart(alt.Chart(s).mark_bar().encode(
        x=alt.X("shap:Q", title="contribution to the ranking score (SHAP)"),
        y=alt.Y("factor:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["moves up", "moves down"], range=["#2a9d8f", "#e76f51"])),
        tooltip=["factor", "feature", "value", "shap"]), use_container_width=True)
    st.caption("The six largest contributions in the LightGBM ranker for this driver.")

# --------------------------------------------------------------------------- track record
with tab_rec:
    sc = read_csv("scores.csv")
    if len(sc):
        st.subheader("Prediction log")
        st.dataframe(sc.sort_values(["year", "round", "checkpoint"], ascending=False), hide_index=True,
                     use_container_width=True)
        st.caption("Rows marked backfill were generated after the race, for evaluation; the others "
                   "were published before the race started.")
    S = read_csv("backtest/summary.csv")
    if len(S):
        st.subheader("Walk-forward backtest: model against simple baselines")
        per = st.radio("Period", sorted(S.period.unique(), reverse=True), horizontal=True)
        st.dataframe(S[S.period == per].drop(columns="period"), hide_index=True, use_container_width=True)
        st.caption("Each race was predicted by a model trained only on earlier races. Baselines: Elo rating "
                   "(before qualifying), starting grid and qualifying order (after qualifying). "
                   "Spearman: rank correlation with the result; winner: share of races where the favourite won.")

st.sidebar.divider()
st.sidebar.caption("Data: FastF1, Jolpica-F1, Open-Meteo, FIA documents. Unofficial, educational project, "
                   "not associated with Formula 1 companies.")
