"""
Step 2: log-odds keyness with informative Dirichlet prior
(Monroe, Colaresi & Quinn 2008).

Inputs:  data/tokens.parquet
Outputs: data/scores_period_vs_rest.parquet
         data/scores_movers.parquet
         data/scores_group_within_period.parquet
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path("data")
PERIODS = ["pre-2000", "2000-2009", "2010-2017", "2018-2026"]
PRIOR_SCALE = 0.01           # α_0 = PRIOR_SCALE * total background tokens
MIN_TOTAL_COUNT = 10          # filter token if count_a + count_b < this
FILTER_TERMS_FILE = DATA_DIR / "filter_terms_to_exclude.json"


def expand_pattern(pat: str) -> list[str]:
    """Expand a filter pattern into single tokens for exclusion.
    Splits on whitespace/hyphens and resolves [xy] alternations."""
    # resolve character-class alternations: ka[sş]gar -> [kasgar, kaşgar]
    if "[" in pat:
        m = re.search(r"\[([^\]]+)\]", pat)
        if m:
            variants = [pat.replace(m.group(0), c) for c in m.group(1)]
        else:
            variants = [pat]
    else:
        variants = [pat]
    tokens: list[str] = []
    for v in variants:
        for piece in re.split(r"[\s\-]+", v.lower()):
            piece = piece.strip()
            if piece:
                tokens.append(piece)
    return tokens


def load_excluded_tokens() -> dict[str, set[str]]:
    if not FILTER_TERMS_FILE.exists():
        return {"uyghur": set(), "gokturk": set()}
    raw = json.loads(FILTER_TERMS_FILE.read_text())
    out = {}
    for grp, patterns in raw.items():
        toks: set[str] = set()
        for p in patterns:
            toks.update(expand_pattern(p))
        out[grp] = toks
    return out


EXCLUDED = load_excluded_tokens()
print(f"loaded exclusion tokens: gokturk={len(EXCLUDED.get('gokturk', set()))}, "
      f"uyghur={len(EXCLUDED.get('uyghur', set()))}")


def log_odds(counts_a: pd.Series, counts_b: pd.Series, prior: pd.Series) -> pd.DataFrame:
    """Vectorized log-odds with informative Dirichlet prior.

    Returns rows for the union of the three indices.
    """
    idx = counts_a.index.union(counts_b.index).union(prior.index)
    a = counts_a.reindex(idx, fill_value=0).to_numpy(dtype=float)
    b = counts_b.reindex(idx, fill_value=0).to_numpy(dtype=float)
    p = prior.reindex(idx, fill_value=0.0).to_numpy(dtype=float)
    n_a, n_b, a0 = a.sum(), b.sum(), p.sum()

    # add a tiny epsilon to prior to avoid log(0) on tokens with zero prior weight
    p = np.where(p == 0, 1e-9, p)

    num_a = (a + p) / (n_a + a0 - a - p)
    num_b = (b + p) / (n_b + a0 - b - p)
    delta = np.log(num_a) - np.log(num_b)
    var = 1.0 / (a + p) + 1.0 / (b + p)
    z = delta / np.sqrt(var)

    return pd.DataFrame({
        "token": idx,
        "count_a": a.astype(int),
        "count_b": b.astype(int),
        "log_odds": delta,
        "z_score": z,
    })


def counts(series: pd.Series) -> pd.Series:
    return series.value_counts()


def apply_min_filter(df: pd.DataFrame) -> pd.DataFrame:
    return df[df.count_a + df.count_b >= MIN_TOTAL_COUNT].copy()


def drop_excluded(df: pd.DataFrame, *groups: str) -> pd.DataFrame:
    excluded: set[str] = set()
    for g in groups:
        excluded |= EXCLUDED.get(g, set())
    if not excluded:
        return df
    return df[~df["token"].isin(excluded)]


def score_period_vs_rest(tokens: pd.DataFrame) -> pd.DataFrame:
    out = []
    for group, g_df in tokens.groupby("group"):
        g_df = drop_excluded(g_df, group)
        bg = counts(g_df["token"])
        prior = bg * PRIOR_SCALE
        for period in PERIODS:
            in_p = counts(g_df.loc[g_df.period == period, "token"])
            out_p = counts(g_df.loc[g_df.period != period, "token"])
            if in_p.empty or out_p.empty:
                continue
            res = log_odds(in_p, out_p, prior)
            res = apply_min_filter(res)
            res["group"] = group
            res["period"] = period
            res = res.rename(columns={"count_a": "count_in_period",
                                       "count_b": "count_in_rest"})
            out.append(res)
    return pd.concat(out, ignore_index=True)


def score_movers(tokens: pd.DataFrame) -> pd.DataFrame:
    """Earliest period (with non-trivial count) vs. latest period, per group."""
    out = []
    for group, g_df in tokens.groupby("group"):
        g_df = drop_excluded(g_df, group)
        bg = counts(g_df["token"])
        prior = bg * PRIOR_SCALE
        per_period = g_df.groupby("period", observed=True).size()
        # pick the earliest period with at least 1000 tokens; fall back to first available
        candidates = [p for p in PERIODS if per_period.get(p, 0) >= 1000]
        if not candidates:
            candidates = [p for p in PERIODS if p in per_period.index]
        early = candidates[0]
        late = "2018-2026"
        print(f"  [{group}] early={early}, late={late}")
        ce = counts(g_df.loc[g_df.period == early, "token"])
        cl = counts(g_df.loc[g_df.period == late, "token"])
        # A = late, B = early → positive log_odds = rising
        res = log_odds(cl, ce, prior)
        res = apply_min_filter(res)
        res["group"] = group
        res["early_period"] = early
        res["late_period"] = late
        res = res.rename(columns={"count_a": "count_late", "count_b": "count_early"})
        out.append(res)
    return pd.concat(out, ignore_index=True)


def score_group_within_period(tokens: pd.DataFrame) -> pd.DataFrame:
    out = []
    for period in PERIODS:
        p_df = tokens[tokens.period == period]
        if p_df.empty:
            continue
        p_df = drop_excluded(p_df, "uyghur", "gokturk")
        bg = counts(p_df["token"])
        prior = bg * PRIOR_SCALE
        cu = counts(p_df.loc[p_df.group == "uyghur", "token"])
        cg = counts(p_df.loc[p_df.group == "gokturk", "token"])
        if cu.empty or cg.empty:
            continue
        # A = uyghur, B = gokturk → positive log_odds = more uyghur-distinctive
        res = log_odds(cu, cg, prior)
        res = apply_min_filter(res)
        res["period"] = period
        res = res.rename(columns={"count_a": "count_uyghur", "count_b": "count_gokturk"})
        out.append(res)
    return pd.concat(out, ignore_index=True)


def sanity_print(name: str, df: pd.DataFrame, group_cols: list[str]):
    print(f"\n--- {name} sanity (top 10 by z_score, first slice) ---")
    first = df.groupby(group_cols, observed=True).head(0).index  # placeholder
    keys = df[group_cols].drop_duplicates().iloc[0].to_dict()
    mask = pd.Series(True, index=df.index)
    for k, v in keys.items():
        mask &= df[k] == v
    sub = df[mask].sort_values("z_score", ascending=False).head(10)
    print(f"  slice = {keys}")
    print(sub[group_cols + ["token", "log_odds", "z_score"] +
              [c for c in sub.columns if c.startswith("count_")]].to_string(index=False))


def main():
    tokens = pd.read_parquet(DATA_DIR / "tokens.parquet")
    print(f"loaded {len(tokens):,} tokens")

    print("\nscoring period vs rest…")
    pvr = score_period_vs_rest(tokens)
    pvr.to_parquet(DATA_DIR / "scores_period_vs_rest.parquet", index=False)
    print(f"  wrote {len(pvr):,} rows -> scores_period_vs_rest.parquet")
    sanity_print("period_vs_rest", pvr, ["group", "period"])

    print("\nscoring earliest vs latest (movers)…")
    movers = score_movers(tokens)
    movers.to_parquet(DATA_DIR / "scores_movers.parquet", index=False)
    print(f"  wrote {len(movers):,} rows -> scores_movers.parquet")
    sanity_print("movers", movers, ["group"])

    print("\nscoring uyghur vs gokturk within period…")
    gwp = score_group_within_period(tokens)
    gwp.to_parquet(DATA_DIR / "scores_group_within_period.parquet", index=False)
    print(f"  wrote {len(gwp):,} rows -> scores_group_within_period.parquet")
    sanity_print("group_within_period", gwp, ["period"])


if __name__ == "__main__":
    main()
