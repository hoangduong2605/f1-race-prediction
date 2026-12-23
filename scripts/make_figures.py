"""README figures from the walk-forward backtest (predictions/backtest/summary.csv)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"
# default categorical slots 1-3 (validated on the light surface), text inks
SERIES = {"model": "#257de0", "elo": "#f47230", "grid": "#00b894"}
LABEL = {"model": "Model (LambdaRank + XGBoost)", "elo": "Elo rating baseline", "grid": "Starting grid baseline"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
CPS = [("pre_weekend", "Before the weekend"), ("post_practice", "After practice"), ("post_quali", "After qualifying")]


def spearman_dots():
    S = pd.read_csv(ROOT / "predictions" / "backtest" / "summary.csv")
    S = S[S.period == "test 2025-2026"]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    for i, (cp, name) in enumerate(CPS):
        y = len(CPS) - 1 - i
        rows = S[(S.checkpoint == cp) & S.method.isin(SERIES)]
        lo, hi = rows.spearman.min(), rows.spearman.max()
        ax.plot([lo, hi], [y, y], color=GRID, lw=2, zorder=1)
        for _, r in rows.iterrows():
            ax.scatter(r.spearman, y, s=90, color=SERIES[r.method], edgecolor="white", linewidth=2, zorder=3)
            above = r.method == "model"
            ax.annotate(f"{r.spearman:.3f}", (r.spearman, y), xytext=(0, 9 if above else -15),
                        textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(CPS)), [n for _, n in CPS][::-1], color=TEXT)
    ax.set_xlabel("Spearman correlation with the real finishing order (mean of 47 races)", color=TEXT2, fontsize=9)
    ax.set_xlim(0.55, 0.72)
    ax.set_ylim(-0.6, len(CPS) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9, length=0)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=8, label=LABEL[m]) for m, c in SERIES.items()]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False,
              fontsize=8.5, labelcolor=TEXT)
    ax.set_title("Walk-forward test, 2025-2026 seasons", loc="left", fontsize=10, color=TEXT, pad=28)
    fig.tight_layout()
    fig.savefig(OUT / "backtest_spearman.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    spearman_dots()
