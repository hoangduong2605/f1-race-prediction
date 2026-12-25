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

UP, DOWN = "#2a9d8f", "#e76f51"  # moves up / moves down the order


def ordinal(n: int) -> str:
    n = int(n)
    return f"{n}{'th' if 11 <= n % 100 <= 13 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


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
           f"{meta['n_sims']:,} simulated races · learned from {meta['train_events']} earlier race weekends")
if meta.get("backfill"):
    st.info("Made after the race, for testing: the model learned only from earlier races and saw only "
            "what was known at this point of the weekend, so it is a fair test, but it was not published in advance.")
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
            "pred_rank": st.column_config.NumberColumn("predicted order"),
            "exp_position": st.column_config.NumberColumn("average finish", format="%.1f",
                                                          help="Average finishing position over all simulated races"),
            "p_win": st.column_config.ProgressColumn("chance to win", format="percent", min_value=0, max_value=1),
            "p_podium": st.column_config.ProgressColumn("chance of a podium", format="percent", min_value=0,
                                                        max_value=1),
            "p_top10": st.column_config.ProgressColumn("chance of points (top 10)", format="percent", min_value=0,
                                                       max_value=1),
            "p_dnf": st.column_config.NumberColumn("chance of retiring", format="percent"),
            "grid": st.column_config.NumberColumn("starting position"),
            "usual range": st.column_config.TextColumn(
                "likely finishing range", help="8 out of 10 simulated races end inside this range"),
        })
    if meta.get("grid_source") == "qualifying order":
        st.caption("Starting positions follow the qualifying order until the official grid (with penalties) "
                   "is published on race day.")
    st.caption(f"How it works: the race is simulated {meta['n_sims']:,} times with the model's view of each "
               "driver's speed, random race events (safety cars, mistakes) and the chance of retiring. "
               "Chances are the share of simulated races in which it happened.")

# --------------------------------------------------------------------------- form
with tab_form:
    st.markdown("**Form score (0–100)** shows how well each driver has driven lately, judged against their "
                "teammate and what their car can do, so a driver in a slow car can still score high. "
                "50 is a typical driver; 80 means better than 8 in 10 driver-weekends since 2018.")
    F = D[["Driver", "Team", "form_index", "form_trend"]].sort_values("form_index", ascending=False)
    st.dataframe(F, hide_index=True, use_container_width=True, column_config={
        "form_index": st.column_config.ProgressColumn("form score", format="%.0f", min_value=0, max_value=100),
        "form_trend": st.column_config.NumberColumn("change over the last 3 races", format="%+.1f",
                                                    help="Positive: getting better this season")})
    H = read_csv("form_history.csv")
    if len(H):
        pick = st.multiselect("Form score over time", sorted(D.Driver), default=list(D.nsmallest(4, "pred_rank").Driver))
        h = H[H.Driver.isin(pick)].copy()
        h["event"] = h.year.astype(str) + " R" + h["round"].astype(str).str.zfill(2)
        st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
            x=alt.X("event_idx:Q", title="race weekend (chronological)"),
            y=alt.Y("form_index:Q", title="form score", scale=alt.Scale(domain=[0, 100])),
            color="Driver:N", tooltip=["Driver", "event", "race_name", "form_index"]), use_container_width=True)

# --------------------------------------------------------------------------- context
with tab_ctx:
    rain = ctx.get("rain", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Chance of a safety car", pct(ctx.get("safety_car_probability_model")),
              help="Share of past races with a safety car, virtual safety car or red flag. The simulation "
                   "mixes the order up more in those races.")
    c1.caption(f"This circuit: {pct(ctx.get('sc_rate_this_circuit'))} of {ctx.get('sc_circuit_races', 0)} races")
    c2.metric("Expected pit stops", ctx.get("pit_stops_expected") or "–",
              help="Average number of stops per driver in the last 4 races here.")
    c3.metric("Overtaking difficulty", f"{ctx.get('overtaking_difficulty_pct', '–')} / 100",
              help="0 = the easiest track to overtake on, 100 = the hardest. It compares tracks by how closely "
                   "the finishing order follows the starting order.")
    c3.caption("Higher means the starting position matters more here.")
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
                     "chance to finish ahead", format="percent", min_value=0, max_value=1)})

# --------------------------------------------------------------------------- explanation
def why_tab() -> None:
    if "places" not in SH:
        st.info("A detailed explanation is not available for this older prediction.")
        return
    names = {r.Driver: f"{r.Driver} · {r.Team} (predicted {ordinal(r.pred_rank)})" for r in D.itertuples()}
    drv = st.selectbox("Driver", list(D.Driver), format_func=names.get)
    r = D.set_index("Driver").loc[drv]
    w = SH[SH.Driver == drv].copy()
    base = float(meta.get("baseline_position", (len(D) + 1) / 2))

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted order", ordinal(r.pred_rank))
    c2.metric("Average finish in the simulations", f"{r.exp_position:.1f}")
    c3.metric("Chance to win", pct(r.p_win))

    st.markdown(f"An average driver in this race would finish around **{ordinal(round(base))}**. "
                f"The bars show what moves **{drv}** up or down from there, in finishing places.")
    g = w.groupby("group", as_index=False).places.sum()
    g = g[g.places.abs() >= 0.05].sort_values("places", ascending=False)
    g["direction"] = g.places.map(lambda v: "moves up" if v > 0 else "moves down")
    g["area"] = [f"{a}  ({v:+.1f})" for a, v in zip(g.group, g.places)]
    g["effect"] = g.places.map(lambda v: f"{v:+.1f} places")
    bars = alt.Chart(g).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("area:N", sort=list(g.area), title=None, axis=alt.Axis(labelLimit=320),
                scale=alt.Scale(paddingInner=0.35)),
        x=alt.X("places:Q", title="finishing places gained (+) or lost (−)"),
        color=alt.Color("direction:N", scale=alt.Scale(domain=["moves up", "moves down"], range=[UP, DOWN]),
                        legend=alt.Legend(title=None, orient="top")),
        tooltip=[alt.Tooltip("group:N", title="area"), alt.Tooltip("effect:N", title="effect")])
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#888").encode(x="x:Q")
    st.altair_chart(bars + rule, height=36 * len(g) + 60, width="stretch")

    st.markdown("**The biggest single reasons**")
    top = w.reindex(w.places.abs().sort_values(ascending=False).index).head(6)
    for t in top.itertuples():
        arrow = "🟢 up" if t.places > 0 else "🟠 down"
        detail = ", ".join(x for x in (t.value_text, t.compare) if isinstance(x, str) and x)
        st.markdown(f"- {arrow} **{t.label}**" + (f": {detail}" if detail else "")
                    + f" → about **{abs(t.places):.1f}** place{'s' if abs(t.places) >= 1.05 else ''} "
                      f"{'gained' if t.places > 0 else 'lost'}")

    with st.expander("All factors in detail"):
        full = w[w.places.abs() >= 0.01].sort_values("places", key=abs, ascending=False)
        st.dataframe(full[["group", "label", "value_text", "compare", "places"]], hide_index=True,
                     use_container_width=True, column_config={
                         "group": "area", "label": "factor", "value_text": "this driver",
                         "compare": "compared with the field",
                         "places": st.column_config.NumberColumn("effect (places)", format="%+.2f")})
    with st.expander("How is this calculated?"):
        st.markdown(
            "The ranking comes from two machine-learning models trained on every race since 2018. "
            "A standard method (SHAP) splits each driver's score into one part per factor; the parts "
            "add up to the score. The score is then converted into finishing places using this race's "
            "simulation, so *+1 place* means the factor moves the driver about one place up the order "
            "compared with an average driver here. Factors that are the same for everyone (track, "
            "weather) matter only through their mix with the others, for example a car that suits "
            "fast corners at a fast track. The places are a straight-line approximation, so they add "
            "up to roughly, not exactly, the average finish above.")


with tab_why:
    why_tab()

# --------------------------------------------------------------------------- track record
RECORD_COLS = {
    "checkpoint": "when", "method": "method", "events": "races", "race_name": "race",
    "backfill": st.column_config.CheckboxColumn("made after the race", help="Generated after the race, for evaluation"),
    "favourite": "favourite", "favourite_p_win": st.column_config.NumberColumn("favourite's chance", format="percent"),
    "actual_winner": "winner",
    "spearman": st.column_config.NumberColumn(
        "order match", format="%.2f", help="How well the predicted order matches the result: 1 = perfect, 0 = no link "
                                         "(Spearman rank correlation)"),
    "ndcg10": st.column_config.NumberColumn(
        "top-10 order quality", format="%.2f", help="1 = the top 10 in exactly the right order (NDCG@10)"),
    "winner": st.column_config.NumberColumn("favourite won", format="percent",
                                            help="Share of races in which the predicted favourite won"),
    "winner_hit": st.column_config.CheckboxColumn("favourite won"),
    "podium_hits": st.column_config.NumberColumn("podium drivers right (of 3)", format="%.1f"),
    "top10_hits": st.column_config.NumberColumn("top-10 drivers right (of 10)", format="%.1f"),
    "mae": st.column_config.NumberColumn("average miss (places)", format="%.1f",
                                         help="Average gap between predicted and real position"),
}

with tab_rec:
    sc = read_csv("scores.csv")
    if len(sc):
        st.subheader("Prediction log")
        st.dataframe(sc.sort_values(["year", "round", "checkpoint"], ascending=False), hide_index=True,
                     use_container_width=True, column_config=RECORD_COLS)
        st.caption("Ticked rows were made after the race, for testing; the others were published before "
                   "the race started.")
    S = read_csv("backtest/summary.csv")
    if len(S):
        st.subheader("Walk-forward backtest: model against simple baselines")
        per = st.radio("Period", sorted(S.period.unique(), reverse=True), horizontal=True)
        T = S[S.period == per].drop(columns="period").copy()
        T["method"] = T.method.map({"model": "this model", "elo": "rating only (Elo)", "grid": "starting grid order",
                                    "quali": "qualifying order"}).fillna(T.method)
        T["checkpoint"] = T.checkpoint.map(CHECKPOINT_LABEL).fillna(T.checkpoint)
        st.dataframe(T, hide_index=True, use_container_width=True, column_config=RECORD_COLS)
        st.caption("Each race was predicted by a model trained only on earlier races, and compared with simple "
                   "rules: a rating built from past results, and after qualifying the starting grid and the "
                   "qualifying order as they are.")

st.sidebar.divider()
st.sidebar.caption("Data: FastF1, Jolpica-F1, Open-Meteo, FIA documents. Unofficial, educational project, "
                   "not associated with Formula 1 companies.")
