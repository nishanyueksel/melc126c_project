"""
Step 1: tokenize abstracts with spaCy, lemmatize, filter, and write parquet.

Inputs:  data/{group}_works_filtered.jsonl
Outputs: data/tokens.parquet     (long: paper_id, group, period, year, token, position)
         data/abstracts.parquet  (one row per paper, for KWIC + figure look-ups)
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import spacy
from langdetect import DetectorFactory, detect

DetectorFactory.seed = 42

DATA_DIR = Path("data")
GROUPS = ["gokturk", "uyghur"]

PERIOD_BINS = [-float("inf"), 2000, 2010, 2018, float("inf")]
PERIOD_LABELS = ["pre-2000", "2000-2009", "2010-2017", "2018-2026"]

ANCHOR_TERMS = {
    "uyghur", "uighur", "uigur", "uyghurs", "uighurs", "uigurs",
    "gokturk", "göktürk", "gökturk", "goktürk", "kok", "kök",
    "türk", "turk", "türks", "turks", "old", "orkhon",
    "khaganate", "khaganates", "kaghan", "qaghan", "khagan",
    "khagans", "qaghans", "kaghans",
}


def assign_period(years: pd.Series) -> pd.Series:
    return pd.cut(years, bins=PERIOD_BINS, labels=PERIOD_LABELS, right=False)


INPUT_CANDIDATES = ["{group}_clean_v2.jsonl", "{group}_works_filtered.jsonl"]


def resolve_input(group: str) -> Path:
    for tpl in INPUT_CANDIDATES:
        p = DATA_DIR / tpl.format(group=group)
        if p.exists():
            return p
    raise FileNotFoundError(f"no input file for {group} in {INPUT_CANDIDATES}")


def load_filtered() -> pd.DataFrame:
    rows = []
    for g in GROUPS:
        path = resolve_input(g)
        print(f"  reading {path}")
        with open(path) as f:
            for line in f:
                w = json.loads(line)
                rows.append({
                    "paper_id": w.get("id"),
                    "group": g,
                    "year": w.get("publication_year"),
                    "title": w.get("title") or "",
                    "abstract": w.get("abstract") or "",
                    "venue": w.get("venue"),
                })
    df = pd.DataFrame(rows)
    df = df[df.year.notna() & (df.abstract.str.len() > 50)].reset_index(drop=True)
    df["year"] = df["year"].astype(int)
    df["period"] = assign_period(df["year"]).astype(str)
    return df


def detect_safe(text: str) -> str:
    try:
        return detect(text)
    except Exception:
        return "und"


def filter_english(df: pd.DataFrame) -> pd.DataFrame:
    print(f"detecting language for {len(df)} abstracts…")
    df = df.copy()
    df["lang"] = df["abstract"].map(detect_safe)
    before = df.groupby(["group", "period"], observed=False).size().unstack("group").fillna(0).astype(int)
    en = df[df["lang"] == "en"].drop(columns=["lang"]).reset_index(drop=True)
    after = en.groupby(["group", "period"], observed=False).size().unstack("group").fillna(0).astype(int)
    print("\nbefore language filter (papers per group × period):")
    print(before.to_string())
    print("\nafter language filter (English only):")
    print(after.to_string())
    print(f"\ndropped {len(df) - len(en)} non-English abstracts "
          f"({(len(df) - len(en)) / len(df):.1%})")
    print("\nlanguage breakdown of dropped:")
    print(df[df["lang"] != "en"].groupby(["group", "lang"]).size().unstack("group", fill_value=0).to_string())
    return en


def tokenize(df: pd.DataFrame) -> pd.DataFrame:
    print(f"loading spaCy model (tagger + lemmatizer only)…")
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    print(f"tokenizing {len(df)} abstracts…")

    rows = []
    abstracts = df["abstract"].tolist()
    meta = df[["paper_id", "group", "period", "year"]].to_dict("records")

    for i, doc in enumerate(nlp.pipe(abstracts, batch_size=64)):
        m = meta[i]
        pos = 0
        for tok in doc:
            if tok.is_stop or tok.is_punct or tok.is_space:
                continue
            if tok.is_digit or tok.like_num or not tok.is_alpha:
                continue
            lemma = tok.lemma_.lower()
            if len(lemma) < 3 or lemma in ANCHOR_TERMS:
                continue
            rows.append({
                "paper_id": m["paper_id"],
                "group": m["group"],
                "period": m["period"],
                "year": m["year"],
                "token": lemma,
                "position": pos,
            })
            pos += 1
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(df)} abstracts done, {len(rows):,} tokens so far")
    return pd.DataFrame(rows)


def main():
    print("loading filtered corpus…")
    df = load_filtered()
    print(f"loaded {len(df)} papers ({df.groupby('group').size().to_dict()})")

    df = filter_english(df)
    print(f"\nproceeding with {len(df)} English papers")

    tokens = tokenize(df)
    print(f"\ntotal tokens: {len(tokens):,}")

    tokens_path = DATA_DIR / "tokens.parquet"
    abstracts_path = DATA_DIR / "abstracts.parquet"
    tokens.to_parquet(tokens_path, engine="pyarrow", index=False)
    df[["paper_id", "group", "period", "year", "title", "abstract", "venue"]].to_parquet(
        abstracts_path, engine="pyarrow", index=False
    )
    print(f"wrote {tokens_path} and {abstracts_path}")

    print("\n=== TOKENS PER GROUP × PERIOD ===")
    print(tokens.pivot_table(index="period", columns="group",
                              values="token", aggfunc="count", fill_value=0,
                              observed=False).to_string())

    print("\n=== VOCAB SIZE PER GROUP × PERIOD ===")
    vocab = tokens.groupby(["group", "period"], observed=False)["token"].nunique().unstack("group")
    print(vocab.to_string())

    print("\n=== MEAN TOKENS PER ABSTRACT ===")
    per_paper = tokens.groupby(["paper_id", "group", "period"], observed=False).size().reset_index(name="n")
    print(per_paper.groupby(["group", "period"], observed=False)["n"].mean().round(1).unstack("group").to_string())

    print("\n=== TOKEN HEAD ===")
    print(tokens.head(10).to_string())


if __name__ == "__main__":
    main()
