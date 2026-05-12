"""
Filter the raw OpenAlex corpus to drop off-target records (satellite imagery,
NLP/ML papers, contemporary medical/agricultural studies that don't engage
with the historical subject).

Rule: drop a record if it matches >=1 NOISE_PATTERN AND 0 HISTORICAL_ANCHORS.
Records with any historical anchor are kept regardless.

Inputs:  data/{group}_works.jsonl
Outputs: data/{group}_works_filtered.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

DATA_DIR = Path("data")
GROUPS = ["gokturk", "uyghur"]

NOISE_PATTERNS = [
    "satellite", "landsat", "imagery", "random forest", "neural network",
    "convolutional", "deep learning", " cnn ", "remote sensing",
    "face recognition", "cotton", "xinjiang province",
    "machine learning", "image classification", "yolo",
    "speech recognition", "text detection", "text recognition",
    "sentiment analysis", "blood lipid", "diabetes", "hypertension",
]

HISTORICAL_ANCHORS = [
    "khaganate", "qaghan", "kaghan", "khagan", "manichaean", "manichaeism",
    "orkhon", "karabalghasun", "ordu-baliq", "tang dynasty", "bögü",
    "ouïgour", "medieval", "9th century", "8th century", "10th century",
    "7th century", "6th century", "steppe", "nomad", "old turkic",
    "runic", "yenisei", "buddhist", "tocharian", "mongolia",
    "kara-balghasun", "kül tegin", "kultegin", "kul tegin", "bilge",
    "tonyukuk", "uigur kingdom", "uyghur kingdom", "kocho", "qocho",
    "karakhoja", "turfan", "dunhuang", "sogdian", "chaghatai",
    "chagatay", "chagatai", "karluk", "qarluq", "yuan dynasty",
    "song dynasty", "sui dynasty", "manuscript", "inscription",
    "stele", "epigraphy", "philology", "archaeolog",
]


def is_off_target(title: str, abstract: str) -> bool:
    blob = f"{title}\n{abstract}".lower()
    noise = sum(1 for p in NOISE_PATTERNS if p in blob)
    anchor = sum(1 for p in HISTORICAL_ANCHORS if p in blob)
    return noise >= 1 and anchor == 0


def filter_group(name: str) -> tuple[int, int]:
    src = DATA_DIR / f"{name}_works.jsonl"
    dst = DATA_DIR / f"{name}_works_filtered.jsonl"
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    kept = dropped = 0
    samples_dropped = []
    with open(src) as fin, open(tmp, "w", encoding="utf-8") as fout:
        for line in fin:
            w = json.loads(line)
            title = w.get("title") or ""
            abstract = w.get("abstract") or ""
            if is_off_target(title, abstract):
                dropped += 1
                if len(samples_dropped) < 5:
                    samples_dropped.append(title[:120])
                continue
            fout.write(line if line.endswith("\n") else line + "\n")
            kept += 1
    tmp.replace(dst)
    print(f"\n[{name}] kept={kept}  dropped={dropped}  ({dropped/(kept+dropped):.1%})")
    print("  sample dropped titles:")
    for t in samples_dropped:
        print(f"    - {t}")
    return kept, dropped


def main():
    print(f"NOISE_PATTERNS={len(NOISE_PATTERNS)}  HISTORICAL_ANCHORS={len(HISTORICAL_ANCHORS)}")
    print("rule: drop if noise>=1 AND anchors==0")
    for g in GROUPS:
        filter_group(g)


if __name__ == "__main__":
    main()
