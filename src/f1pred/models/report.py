"""Tables and figures for the Gate 2 report (written to reports/phase3/)."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402

from f1pred import timeline  # noqa: E402
from f1pred.models import backtest as B, data, metrics, rankers, walkforward as W  # noqa: E402
from f1pred.paths import ROOT  # noqa: E402

OUT = ROOT / "reports" / "phase3"
CPS = timeline.CHECKPOINTS
LAST4 = [(2026, r) for r in (20, 21, 22, 23)]


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def load(cp: str) -> pd.DataFrame:
    return pd.read_parquet(B.MODELS / f"mc_{cp}.parquet")


def ranking_table(years, label: str) -> str:
    parts = []
    for cp in CPS:
        t = B.evaluate(load(cp), years)
        parts.append(t.assign(checkpoint=cp))
    t = pd.concat(parts)[["checkpoint", "method", "events", "spearman", "ndcg10", "winner", "podium_hits",
                          "top10_hits", "mae"]]
    return f"### {label}\n\n" + md(t)


def paired_table(years) -> str:
    """Model minus baseline per event (Spearman): mean, standard error, events won."""
    rows = []
    for cp in CPS:
        P = load(cp)
        P = P[P.year.isin(years)]
        base = "base_grid" if cp == "post_quali" else "base_elo"
        d = []
        for _, g in P.groupby("event_idx"):
            d.append(metrics.event_metrics(g.pred_rank, g.finish_position)["spearman"]
                     - metrics.event_metrics(g[base], g.finish_position)["spearman"])
        d = np.array(d)
        rows.append(dict(checkpoint=cp, baseline=base.replace("base_", ""), events=len(d),
                         mean_diff=round(d.mean(), 3), std_error=round(d.std(ddof=1) / np.sqrt(len(d)), 3),
                         t=round(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))), 2),
                         model_better=int((d > 0).sum()), baseline_better=int((d < 0).sum())))
    return md(pd.DataFrame(rows))


def isotonic_check() -> str:
    """Decide on calibration inside the validation seasons: fit isotonic on 2023, score 2024."""
    from sklearn.isotonic import IsotonicRegression
    rows = []
    for cp in CPS:
        P = load(cp)
        a, b = P[P.year == 2023], P[P.year == 2024]
        for col, k in B.PROBS:
            ya, yb = (a.finish_position <= k).astype(float), (b.finish_position <= k).astype(float)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(a[col], ya)
            rows.append(dict(checkpoint=cp, target=col, logloss_raw=metrics.prob_metrics(b[col], yb)["logloss"],
                             logloss_isotonic=metrics.prob_metrics(iso.predict(b[col]), yb)["logloss"]))
    return md(pd.DataFrame(rows).round(4))


def calibration_rows(years) -> str:
    rows = []
    for col, k in B.PROBS:
        P = load("post_quali")
        Q = P[P.year.isin(years)]
        c = metrics.calibration_table(Q[col].to_numpy(), (Q.finish_position <= k).astype(float).to_numpy())
        rows.append(c.reset_index().assign(target=col))
    t = pd.concat(rows)
    t["bin"] = t["bin"].astype(str)
    return md(t[["target", "bin", "n", "predicted", "observed"]])


def first5_table() -> str:
    parts = []
    for cp in CPS:
        P = load(cp)
        for y in (2022, 2026):
            Q = P[(P.year == y) & (P["round"] <= 5)]
            t = B.evaluate(Q, (y,)).assign(checkpoint=cp, season=y)
            parts.append(t)
    t = pd.concat(parts)[["season", "checkpoint", "method", "events", "spearman", "ndcg10", "winner", "podium_hits"]]
    return md(t)


def prob_table(years) -> str:
    parts = [B.prob_eval(load(cp), years).assign(checkpoint=cp) for cp in CPS]
    t = pd.concat(parts)[["checkpoint", "target", "calibrated", "brier", "logloss"]]
    return md(t)


def dnf_table(years) -> str:
    rows = []
    for cp in CPS:
        P = load(cp)
        Q = P[P.year.isin(years)]
        y = Q.dnf.astype(float)
        for k in ("logistic", "lgb"):
            rows.append(dict(checkpoint=cp, model=k, **metrics.prob_metrics(Q[f"p_dnf_{k}"], y)))
        rows.append(dict(checkpoint=cp, model="base rate", **metrics.prob_metrics(np.full(len(Q), y.mean()), y)))
    return md(pd.DataFrame(rows).round(4))


def calibration_figure(years) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (col, k) in zip(axes, B.PROBS):
        for cp in CPS:
            P = load(cp)
            Q = P[P.year.isin(years)]
            y = (Q.finish_position <= k).astype(float)
            c = metrics.calibration_table(Q[col].to_numpy(), y.to_numpy())
            ax.plot(c.predicted, c.observed, "o-", label=cp)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set(title=f"{col}, test {years[0]}-{years[-1]}", xlabel="predicted", ylabel="observed")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=110)
    plt.close(fig)


def shap_table(cp: str, n: int = 15) -> pd.DataFrame:
    """Mean |SHAP| of the LightGBM ranker trained before 2026 R20, on the last 4 events."""
    X = data.load(cp)
    cols = data.feature_cols(X)
    e0 = int(X[(X.year == 2026) & (X["round"] == 20)].event_idx.iat[0])
    model = rankers.fit(X[X.event_idx < e0], cols, 2026, B.load_config(cp))
    T = X[(X.event_idx >= e0) & X.year.eq(2026)]
    sv = shap.TreeExplainer(model.lgb_model).shap_values(T[cols].astype(float).to_numpy())
    imp = pd.Series(np.abs(sv).mean(axis=0), index=cols).sort_values(ascending=False)
    return imp.head(n).round(4).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})


def last4_table() -> str:
    rows = []
    for cp in CPS:
        P = load(cp)
        for y, r in LAST4:
            g = P[(P.year == y) & (P["round"] == r)].sort_values("p_win", ascending=False)
            act = g.sort_values("finish_position")
            rows.append(dict(event=f"{y} R{r}", checkpoint=cp,
                             predicted_top3=", ".join(f"{d} {p:.0%}" for d, p in zip(g.Driver[:3], g.p_win[:3])),
                             actual_podium=", ".join(act.Driver[:3]),
                             podium_hits=len(set(g.sort_values("pred_rank").Driver[:3]) & set(act.Driver[:3])),
                             spearman=round(metrics.event_metrics(g.pred_rank, g.finish_position)["spearman"], 2)))
    return md(pd.DataFrame(rows))


def plausibility(years) -> str:
    """Leak test step 4: the pre-weekend model must be clearly weaker than post-quali."""
    s = {cp: B.evaluate(load(cp), years).set_index("method").loc["model"] for cp in CPS}
    ratio = s["pre_weekend"].spearman / s["post_quali"].spearman
    return (f"Spearman pre_weekend {s['pre_weekend'].spearman:.3f}, post_practice {s['post_practice'].spearman:.3f}, "
            f"post_quali {s['post_quali'].spearman:.3f}; ratio pre/post-quali = {ratio:.2f} "
            f"({'OK: clearly lower' if ratio < 0.95 else 'SUSPICIOUS: close to post-quali'})")


def configs() -> str:
    rows = []
    for cp in CPS:
        c = json.loads((B.MODELS / f"config_{cp}.json").read_text())
        mc = json.loads((B.MODELS / f"mc_{cp}.json").read_text())
        cfg = c["config"]
        rows.append(dict(checkpoint=cp, tuned_objective=round(c["best_value"], 4), default_objective=round(c["default_value"], 4),
                         lr=round(cfg["lgb"]["learning_rate"], 3), leaves=cfg["lgb"]["num_leaves"], trees=cfg["n_trees"],
                         decay=round(cfg["decay"], 2), reg_bonus=round(cfg["reg_bonus"], 2), w_lgb=round(cfg["w_lgb"], 2),
                         dnf_model=mc["dnf_model"], sigma=mc["sigma"], sc_boost=mc["sc_boost"], gamma=mc.get("gamma", 0.0)))
    return md(pd.DataFrame(rows))


def write() -> str:
    OUT.mkdir(parents=True, exist_ok=True)
    test, valid = W.TEST_YEARS, W.VALID_YEARS
    calibration_figure(test)
    parts = ["# Phase 3 tables (generated by f1pred.models.report)", "",
             "## Tuned configuration (Optuna on 2023-2024)", configs(), "",
             "## Ranking vs baselines", ranking_table(test, "Test 2025-2026"), "",
             "### Paired difference in Spearman, model minus baseline (test)", paired_table(test), "",
             ranking_table(valid, "Validation 2023-2024 (used for tuning)"), "",
             "## First 5 races after a rules change", first5_table(), "",
             "## Probabilities (test 2025-2026)", prob_table(test), "",
             "### Isotonic calibration, decided on validation (fit 2023, score 2024)", isotonic_check(), "",
             "### Reliability, post_quali, raw Monte Carlo probabilities (test)", calibration_rows(test), "",
             "## DNF model (test 2025-2026)", dnf_table(test), "",
             "## Leak test step 4: plausibility", plausibility(test), ""]
    for cp in ("pre_weekend", "post_quali"):
        parts += [f"### SHAP, {cp} (model trained before 2026 R20)", md(shap_table(cp)), ""]
    parts += ["## Leak test step 5: last 4 events of 2026", last4_table(), ""]
    text = "\n".join(parts)
    (OUT / "tables.md").write_text(text)
    return text
