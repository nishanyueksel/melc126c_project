"""
Corpus diagnostic: year distribution + abstract coverage per group.
Run this before deciding periodization bins.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path("data")
GROUPS = {
    "gokturk": DATA_DIR / "gokturk_works.jsonl",
    "uyghur": DATA_DIR / "uyghur_works.jsonl",
}


def load_group(path: Path) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            w = json.loads(line)
            rows.append({
                "id": w.get("id"),
                "year": w.get("publication_year"),
                "has_abstract": bool(w.get("abstract") and len(w["abstract"]) > 50),
                "abstract_len": len(w.get("abstract") or ""),
            })
    return pd.DataFrame(rows)


def summarize(name: str, df: pd.DataFrame):
    print(f"\n=== {name.upper()} ===")
    print(f"Total records: {len(df)}")
    print(f"With usable abstract (>50 chars): {df.has_abstract.sum()} "
          f"({df.has_abstract.mean():.1%})")
    with_year = df[df.year.notna()]
    print(f"Year range: {with_year.year.min():.0f} – {with_year.year.max():.0f} "
          f"({len(df) - len(with_year)} missing)")

    # Decade buckets — usable papers with known year only
    usable = df[df.has_abstract & df.year.notna()].copy()
    usable["decade"] = (usable.year // 10 * 10).astype(int)
    by_decade = usable.groupby("decade").size()
    print("\nUsable papers by decade:")
    for decade, count in by_decade.items():
        bar = "█" * min(count, 60)
        print(f"  {decade}s  {count:>4}  {bar}")

    return usable


def plot_distributions(dfs: dict):
    _, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, (name, df) in zip(axes, dfs.items()):
        usable = df[df.has_abstract & df.year.notna()]
        ax.hist(usable.year, bins=range(1950, 2027, 2), edgecolor="white")
        ax.set_title(f"{name} — papers with usable abstracts")
        ax.set_ylabel("count")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].set_xlabel("publication year")
    plt.tight_layout()
    plt.savefig("data/year_distribution.png", dpi=120)
    print("\nSaved year_distribution.png")


def coverage_table(dfs: dict):
    cuts = [1990, 2000, 2010, 2020]
    print("\n=== CUMULATIVE COVERAGE (usable abstracts only) ===")
    print(f"{'cutoff':<10}" + "".join(f"{name:<12}" for name in dfs))
    for cut in cuts:
        row = f"<{cut}".ljust(10)
        for _, df in dfs.items():
            usable = df[df.has_abstract & df.year.notna()]
            pct = (usable.year < cut).mean()
            n = (usable.year < cut).sum()
            row += f"{n} ({pct:.0%})".ljust(12)
        print(row)


if __name__ == "__main__":
    dfs = {name: load_group(path) for name, path in GROUPS.items()}
    for name, df in dfs.items():
        summarize(name, df)
    coverage_table(dfs)
    plot_distributions(dfs)
