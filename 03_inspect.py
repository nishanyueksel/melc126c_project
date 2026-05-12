"""
Step 0: inspect the corpus before building the analysis pipeline.

Prints schema, period × group counts, abstract coverage, and a noise probe
flagging likely off-target records (satellite imagery, ML papers, etc.).
Read-only — produces console output, no files written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data")
FILES = {
    "gokturk": DATA_DIR / "gokturk_works.jsonl",
    "uyghur": DATA_DIR / "uyghur_works.jsonl",
}

PERIOD_BINS = [-float("inf"), 2000, 2010, 2018, float("inf")]
PERIOD_LABELS = ["pre-2000", "2000-2009", "2010-2017", "2018-2026"]

NOISE_PATTERNS = [
    "satellite", "landsat", "imagery", "random forest", "neural network",
    "convolutional", "deep learning", " cnn ", "remote sensing",
    "face recognition", "cotton", "xinjiang province",
    "machine learning", "image classification", "yolo",
]


def load_group(name: str, path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            w = json.loads(line)
            rows.append({
                "id": w.get("id"),
                "group": name,
                "title": w.get("title") or "",
                "abstract": w.get("abstract") or "",
                "year": w.get("publication_year"),
                "venue": w.get("venue"),
                "type": w.get("type"),
            })
    return pd.DataFrame(rows)


def assign_period(years: pd.Series) -> pd.Series:
    return pd.cut(years, bins=PERIOD_BINS, labels=PERIOD_LABELS, right=False)


def schema_summary(df: pd.DataFrame, path: Path):
    print(f"\n--- schema sample from {path.name} ---")
    sample = json.loads(open(path).readline())
    for k in sorted(sample):
        v = sample[k]
        tname = type(v).__name__
        s = str(v)
        if len(s) > 100:
            s = s[:100] + "…"
        print(f"  {k:<20} {tname:<8} {s}")
    print(f"  group field present: {'group' in sample} ({sample.get('group')!r})")
    print(f"  period field present: {'period' in sample}")
    print(f"  abstract field name: 'abstract'  (len in sample: {len(sample.get('abstract') or '')})")


def noise_probe(df: pd.DataFrame) -> pd.Series:
    blob = (df["title"].fillna("") + " " + df["abstract"].fillna("")).str.lower()
    hits = pd.Series(False, index=df.index)
    per_pattern = {}
    for pat in NOISE_PATTERNS:
        m = blob.str.contains(pat, regex=False)
        per_pattern[pat] = int(m.sum())
        hits |= m
    return hits, per_pattern


def main():
    frames = []
    for name, path in FILES.items():
        schema_summary(None, path)
        df = load_group(name, path)
        df["period"] = assign_period(df["year"])
        df["has_abstract"] = df["abstract"].str.len() > 50
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    print("\n=== TOTAL RECORDS ===")
    print(all_df.groupby("group").size().to_string())

    print("\n=== USABLE ABSTRACTS (>50 chars) PER GROUP × PERIOD ===")
    usable = all_df[all_df.has_abstract]
    pivot = usable.pivot_table(index="period", columns="group",
                                values="id", aggfunc="count", fill_value=0,
                                observed=False)
    print(pivot.to_string())

    print("\n=== MISSING YEAR ===")
    print(all_df[all_df.year.isna()].groupby("group").size().to_string())

    print("\n=== NOISE PROBE (off-target patterns) ===")
    for name in FILES:
        sub = all_df[all_df.group == name]
        hits, per_pattern = noise_probe(sub)
        n_noise = int(hits.sum())
        print(f"\n[{name}]  total={len(sub)}  flagged={n_noise} ({n_noise/len(sub):.1%})")
        for pat, c in sorted(per_pattern.items(), key=lambda kv: -kv[1]):
            if c:
                print(f"  {c:>4}  {pat!r}")
        if n_noise:
            print(f"\n  sample flagged titles ({name}):")
            for t in sub.loc[hits, "title"].head(5).tolist():
                print(f"    - {t[:140]}")

    print("\n=== STOP ===")
    print("Review the schema + noise counts above. Confirm before running 04_preprocess.py.")


if __name__ == "__main__":
    main()
