"""
Step 4: KWIC (keyword-in-context) examples for top movers.

Inputs:  data/abstracts.parquet, data/scores_movers.parquet
Output:  kwic_examples.md
"""

from __future__ import annotations

import random
import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
OUT_MD = Path("kwic_examples.md")

WORD_RE = re.compile(r"\b[\wÀ-ɏЀ-ӿ؀-ۿ]+\b", re.UNICODE)
SEED = 42
WINDOW = 8
N_PER_PERIOD = 2
TOP_N = 5
MIN_TOTAL = 20


def tokenize_for_kwic(text: str) -> list[str]:
    return WORD_RE.findall(text)


def kwic(abstracts: pd.DataFrame, token: str, group: str, period: str,
        n: int = N_PER_PERIOD, window: int = WINDOW, rng: random.Random | None = None) -> list[dict]:
    rng = rng or random.Random(SEED)
    sub = abstracts[(abstracts.group == group) & (abstracts.period == period)]
    target = token.lower()
    hits = []
    for _, row in sub.iterrows():
        toks = tokenize_for_kwic(row.abstract)
        toks_low = [t.lower() for t in toks]
        for i, t in enumerate(toks_low):
            if t == target:
                lo = max(0, i - window)
                hi = min(len(toks), i + window + 1)
                left = " ".join(toks[lo:i])
                hit = toks[i]
                right = " ".join(toks[i + 1:hi])
                hits.append({
                    "paper_id": row.paper_id,
                    "year": row.year,
                    "title": row.title,
                    "venue": row.venue,
                    "left": left,
                    "hit": hit,
                    "right": right,
                })
    if not hits:
        return []
    rng.shuffle(hits)
    return hits[:n]


def pick_top_movers(movers: pd.DataFrame, group: str, top_n: int = TOP_N) -> tuple[list, list]:
    sub = movers[(movers.group == group) &
                 (movers.count_early + movers.count_late >= MIN_TOTAL)]
    risers = sub.sort_values("log_odds", ascending=False).head(top_n)["token"].tolist()
    fallers = sub.sort_values("log_odds", ascending=True).head(top_n)["token"].tolist()
    early = sub["early_period"].iloc[0]
    late = sub["late_period"].iloc[0]
    return risers, fallers, early, late


def render_hit(h: dict) -> str:
    venue = f" — {h['venue']}" if h.get("venue") else ""
    citation = f"({int(h['year'])}) *{h['title']}*{venue}"
    line = f"… {h['left']} **{h['hit']}** {h['right']} …"
    return f"- {citation}\n  > {line}"


def render_section(group: str, token: str, direction: str,
                   early: str, late: str, abstracts: pd.DataFrame) -> str:
    rng = random.Random(hash((group, token)) & 0xFFFFFFFF)
    parts = [f"## {group} — **{token}** ({direction})"]
    for period, label in [(early, f"Early period ({early})"),
                          (late, f"Late period ({late})")]:
        parts.append(f"### {label}")
        hits = kwic(abstracts, token, group, period, rng=rng)
        if not hits:
            parts.append("- _(no hits in this period)_")
        else:
            for h in hits:
                parts.append(render_hit(h))
        parts.append("")
    return "\n".join(parts)


def main():
    abstracts = pd.read_parquet(DATA_DIR / "abstracts.parquet")
    movers = pd.read_parquet(DATA_DIR / "scores_movers.parquet")

    out = ["# KWIC examples — top movers between earliest and latest periods",
           "",
           "Generated from `data/abstracts.parquet`. Token matched as a whole",
           f"word (case-insensitive). Each entry: up to {N_PER_PERIOD} contexts per period, ",
           f"window of ±{WINDOW} tokens.",
           ""]

    for group in ["gokturk", "uyghur"]:
        risers, fallers, early, late = pick_top_movers(movers, group)
        out.append(f"# {group.upper()}\n")
        for token in risers:
            out.append(render_section(group, token, "riser ⬆", early, late, abstracts))
        for token in fallers:
            out.append(render_section(group, token, "faller ⬇", early, late, abstracts))

    OUT_MD.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {OUT_MD} ({OUT_MD.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
