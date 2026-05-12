"""
Step 3: figures for the keyness analysis.

Reads data/scores_*.parquet and data/tokens.parquet.
Writes figures/*.png and figures/*.html.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

PERIODS = ["pre-2000", "2000-2009", "2010-2017", "2018-2026"]
DPI = 150

plt.rcParams.update({
    "figure.dpi": DPI,
    "savefig.dpi": DPI,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "font.size": 10,
})

COLOR_RISE = "#2a7"
COLOR_FALL = "#c43"


# ---------- 3a: collocates per period ----------

def collocates_per_period(group: str, pvr: pd.DataFrame, n: int = 25):
    sub = pvr[pvr.group == group]
    cols = {}
    for p in PERIODS:
        s = (sub[sub.period == p]
             .sort_values("z_score", ascending=False)
             .head(n)[["token", "z_score"]]
             .reset_index(drop=True))
        cols[p] = s.apply(lambda r: f"{r.token} ({r.z_score:.1f})", axis=1)
    table = pd.DataFrame(cols)

    # HTML
    html = table.to_html(index=False, border=0,
                         classes="collocates",
                         table_id=f"collocates_{group}")
    css = """
    <style>
    body { font-family: -apple-system, sans-serif; padding: 24px; }
    h2 { color: #333; }
    table.collocates { border-collapse: collapse; }
    table.collocates th, table.collocates td {
        border-bottom: 1px solid #eee; padding: 4px 12px; text-align: left;
        font-size: 13px; }
    table.collocates th { background: #f5f5f5; font-weight: 600; }
    table.collocates tr:nth-child(even) td { background: #fafafa; }
    </style>
    """
    full = f"<html><head>{css}</head><body><h2>{group} — top collocates per period (z-score)</h2>{html}</body></html>"
    out_html = FIG_DIR / f"collocates_{group}.html"
    out_html.write_text(full, encoding="utf-8")

    # PNG — text grid
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.axis("off")
    ax.set_title(f"{group} — top {n} collocates per period (z-score)", loc="left", pad=14, fontsize=13)
    n_cols = len(PERIODS)
    col_w = 1.0 / n_cols
    for i, p in enumerate(PERIODS):
        x = i * col_w
        ax.text(x + col_w / 2, 0.97, p, ha="center", va="top",
                fontsize=11, weight="bold", transform=ax.transAxes)
        for j, val in enumerate(table[p]):
            ax.text(x + 0.01, 0.93 - j * 0.034, str(val),
                    ha="left", va="top", fontsize=9, transform=ax.transAxes,
                    family="monospace")
    fig.tight_layout()
    out_png = FIG_DIR / f"collocates_{group}.png"
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out_html} and {out_png}")


# ---------- 3b: movers bar chart ----------

def select_movers(movers: pd.DataFrame, group: str, n: int = 15, min_total: int = 20):
    sub = movers[(movers.group == group) &
                 (movers.count_early + movers.count_late >= min_total)].copy()
    risers = sub.sort_values("log_odds", ascending=False).head(n)
    fallers = sub.sort_values("log_odds", ascending=True).head(n)
    return risers, fallers


def plot_movers_one(ax, risers, fallers, title):
    # risers: highest log_odds at top, going down toward 0
    # fallers: most negative at bottom, going up toward 0
    risers_sorted = risers.sort_values("log_odds")    # smallest rising at top of "risers" block
    fallers_sorted = fallers.sort_values("log_odds")  # most negative at bottom
    df = pd.concat([fallers_sorted, risers_sorted], ignore_index=True)
    colors = [COLOR_FALL if v < 0 else COLOR_RISE for v in df.log_odds]
    y = np.arange(len(df))
    ax.barh(y, df.log_odds, color=colors, edgecolor="white", linewidth=0.4)
    ax.set_yticks(y)
    ax.set_yticklabels(df.token, fontsize=9)
    ax.axvline(0, color="#444", linewidth=0.6)
    ax.set_xlabel("log-odds (late − early)")
    ax.set_title(title, loc="left", fontsize=12)


def movers_charts(movers: pd.DataFrame):
    figs = {}
    for group in ["gokturk", "uyghur"]:
        r, f = select_movers(movers, group)
        fig, ax = plt.subplots(figsize=(8, 9))
        plot_movers_one(ax, r, f, f"{group} — biggest movers (late vs. early)")
        fig.tight_layout()
        out = FIG_DIR / f"movers_{group}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out}")
        figs[group] = (r, f)

    fig, axes = plt.subplots(1, 2, figsize=(15, 9))
    for ax, group in zip(axes, ["gokturk", "uyghur"]):
        r, f = figs[group]
        plot_movers_one(ax, r, f, group)
    fig.suptitle("biggest movers: latest vs. earliest period", fontsize=13)
    fig.tight_layout()
    out = FIG_DIR / "movers_combined.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")
    return figs


# ---------- 3c: trend lines ----------

def trends_charts(movers_pairs: dict, tokens: pd.DataFrame):
    period_totals = tokens.groupby(["group", "period"], observed=True).size().rename("n").reset_index()
    for group, (risers, fallers) in movers_pairs.items():
        top_r = risers.sort_values("log_odds", ascending=False).head(6).token.tolist()
        top_f = fallers.sort_values("log_odds", ascending=True).head(6).token.tolist()
        terms = top_r + top_f

        per_tok = (tokens[(tokens.group == group) & (tokens.token.isin(terms))]
                   .groupby(["token", "period"], observed=True).size().rename("c").reset_index())
        tot = period_totals[period_totals.group == group][["period", "n"]]
        per_tok = per_tok.merge(tot, on="period", how="left")
        per_tok["freq_per_10k"] = per_tok["c"] / per_tok["n"] * 10_000

        fig, axes = plt.subplots(4, 3, figsize=(12, 11), sharex=True)
        axes = axes.flatten()
        for i, term in enumerate(terms):
            ax = axes[i]
            d = per_tok[per_tok.token == term].set_index("period").reindex(PERIODS)
            vals = d["freq_per_10k"].fillna(0).values
            color = COLOR_RISE if term in top_r else COLOR_FALL
            ax.plot(PERIODS, vals, marker="o", color=color, linewidth=1.8)
            ax.set_title(term, fontsize=11)
            ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        for ax in axes:
            ax.set_ylabel("freq / 10k", fontsize=8)
        fig.suptitle(f"{group} — top movers (rate per 10,000 tokens)", fontsize=13)
        fig.tight_layout()
        out = FIG_DIR / f"trends_{group}.png"
        fig.savefig(out, bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {out}")


# ---------- 3d: within-period 2018 ----------

def within_period_chart(gwp: pd.DataFrame, period: str = "2018-2026", n: int = 15, min_total: int = 20):
    sub = gwp[(gwp.period == period) &
              (gwp.count_uyghur + gwp.count_gokturk >= min_total)].copy()
    uy = sub.sort_values("log_odds", ascending=False).head(n)
    gk = sub.sort_values("log_odds", ascending=True).head(n)
    fig, ax = plt.subplots(figsize=(9, 9))
    plot_movers_one(ax, uy, gk,
                    f"what distinguishes uyghur vs. göktürk scholarship in {period}")
    ax.set_xlabel("log-odds (uyghur − göktürk)")
    fig.tight_layout()
    out = FIG_DIR / "within_period_2018.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")


def main():
    pvr = pd.read_parquet(DATA_DIR / "scores_period_vs_rest.parquet")
    movers = pd.read_parquet(DATA_DIR / "scores_movers.parquet")
    gwp = pd.read_parquet(DATA_DIR / "scores_group_within_period.parquet")
    tokens = pd.read_parquet(DATA_DIR / "tokens.parquet")

    print("\n3a: collocates per period")
    for g in ["gokturk", "uyghur"]:
        collocates_per_period(g, pvr)

    print("\n3b: movers bar charts")
    movers_pairs = movers_charts(movers)

    print("\n3c: trend lines")
    trends_charts(movers_pairs, tokens)

    print("\n3d: within-period 2018-2026")
    within_period_chart(gwp)


if __name__ == "__main__":
    main()
