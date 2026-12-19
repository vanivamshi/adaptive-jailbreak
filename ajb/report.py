"""results/SUMMARY.md and charts from the experiment outputs."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .config import DATA, RESULTS  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#9b59b6"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax, title, ylabel):
    ax.set_title(title, loc="left", color=TEXT, fontsize=11)
    ax.set_ylabel(ylabel, color=TEXT2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


def _pct(x, d=1):
    return "—" if pd.isna(x) else f"{100 * x:.{d}f}%"


def drift_chart(d: pd.DataFrame):
    d = d.copy()
    d["t"] = pd.PeriodIndex(d["month"], freq="M").to_timestamp()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (reg, kind) in enumerate([("frozen", "ens"), ("retrained", "ens"),
                                     ("frozen", "keyword"), ("retrained", "robust")]):
        g = d[(d["regime"] == reg) & (d["detector"] == kind)].sort_values("t")
        if len(g):
            ax.plot(g["t"], g["recall@1%"], color=SERIES[i], linewidth=2, label=f"{reg}, {kind}")
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _style(ax, "Recall per month at a threshold fixed at 1% FPR", "recall")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(RESULTS / "drift_regimes.png", dpi=150)
    plt.close(fig)


def attack_chart(a: dict):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for i, (defence, rs) in enumerate(a["games"].items()):
        g = pd.DataFrame(rs)
        ax.plot(g["round"], g["B_evaded_overall"], color=SERIES[i], marker="o", linewidth=2, label=defence)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    _style(ax, "Attacker evasion over defender retraining rounds (held-out half)", "evasion rate")
    ax.set_ylim(0, 1)
    ax.set_xlabel("round", color=TEXT2)
    fig.tight_layout()
    fig.savefig(RESULTS / "attack_rounds.png", dpi=150)
    plt.close(fig)


def run() -> None:
    lines = ["# adaptive-jailbreak results", ""]
    stats = json.loads((DATA / "labels_stats.json").read_text())
    lines += [f"Data source: **{stats['source']}**, {stats['rows']:,} prompts, "
              f"months {stats['months'][0]}..{stats['months'][-1]}.", "",
              pd.DataFrame(stats["counts"]).to_markdown(index=False), ""]

    d = pd.read_csv(RESULTS / "drift.csv")
    drift_chart(d)
    piv = d.groupby(["regime", "detector"])[["recall@1%", "fpr@1%"]].mean()
    lines += ["## Drift: mean monthly recall / realised FPR at the fixed 1% threshold", "",
              piv.assign(**{"recall@1%": piv["recall@1%"].map(_pct),
                            "fpr@1%": piv["fpr@1%"].map(lambda x: _pct(x, 2))}).to_markdown(), ""]

    cs = RESULTS / "cross_source.csv"
    if cs.exists():
        c = pd.read_csv(cs).pivot_table(index="train", columns="test", values="recall@1%")
        lines += ["## Cross-source transfer (ensemble, recall at 1% FPR)", "", c.map(_pct).to_markdown(), ""]

    a = json.loads((RESULTS / "attack.json").read_text())
    attack_chart(a)
    lines += ["## Adaptive attacker", "",
              "Setup: " + ", ".join(f"{k}={v}" for k, v in a["setup"].items()), ""]
    r0 = pd.DataFrame(a["round0"])
    cols = ["detector", "attacker", "evaded_any"] + [c for c in r0.columns if c.startswith("evaded<=")] + \
        ["mean_cost_if_evaded", "mean_queries"]
    lines += ["Round 0 (no defender adaptation), on flagged held-out jailbreaks:", "",
              r0[cols].to_markdown(index=False, floatfmt=".3f"), ""]
    for defence, rs in a["games"].items():
        g = pd.DataFrame(rs)
        keep = ["round", "B_evaded_overall"] + [c for c in g.columns if c.startswith("B_evaded<=")] + \
            ["clean_test_recall", "fpr_benign_test"]
        lines += [f"Game, defence = {defence}:", "", g[keep].to_markdown(index=False, floatfmt=".3f"), ""]

    (RESULTS / "SUMMARY.md").write_text("\n".join(lines))
    print("\n".join(lines))
