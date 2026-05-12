# MELC 126 Final Project — Göktürks vs. Uyghurs in scholarship (1960s–2025)

Computational text analysis of how scholarly framing of two Turkic groups —
the **Göktürks** (Türk Khaganate, 6th–8th c.) and the **(historical) Uyghurs**
(Uyghur Khaganate and successor polities) — has shifted over time.

The pipeline runs in numbered stages. This repo currently contains stage 1.

## Stages

### `01_fetch_corpus.py` — corpus discovery

Queries OpenAlex for works whose title or abstract mentions either group, captures
metadata + reconstructed abstracts, and writes one JSONL file per group:

- `data/gokturk_works.jsonl`
- `data/uyghur_works.jsonl`

The Uyghur query applies a heuristic filter to drop works that are clearly about
contemporary Xinjiang politics (Xinjiang / human rights / PRC / internment etc.)
without any historical anchors. Göktürk results are not filtered.

After running, the script prints totals, a per-decade year distribution, and the
top 10 venues per group — used to decide cutoffs before stage 2.

## Running

```bash
source melc-env/bin/activate
pip install -r requirements.txt
python 01_fetch_corpus.py
```

The OpenAlex polite pool is identified via `nishan@berkeley.edu` (no auth needed).

## Layout

```
.
├── 01_fetch_corpus.py
├── requirements.txt
├── data/                  # JSONL outputs
└── melc-env/              # local venv (not tracked)
```
