"""
Stage 1: Fetch OpenAlex corpus for Göktürk and Uyghur scholarly works.

Outputs:
    data/gokturk_works.jsonl
    data/uyghur_works.jsonl

Run:
    python 01_fetch_corpus.py
"""

from __future__ import annotations

import json
import logging
import time
from collections import Counter
from pathlib import Path
from typing import Iterator

import requests

MAILTO = "nishan@berkeley.edu"
USER_AGENT = f"melc126-corpus/0.1 (mailto:{MAILTO})"
BASE = "https://api.openalex.org/works"
OUT_DIR = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)

GOKTURK_TERMS = ["Göktürk", "Kök Türk", "Türk Khaganate", "Old Turks", "Gokturk"]
UYGHUR_TERMS = ["Uyghur", "Uighur", "Uigur", "Uyghur Khaganate"]

MODERN_SIGNALS = [
    "xinjiang", "human rights", "prc", "internment", "re-education",
    "reeducation", "crackdown", "genocide", "communist party", "ccp",
]
HISTORICAL_ANCHORS = [
    "khaganate", "qaghan", "kaghan", "khagan", "manichaean", "manichaeism",
    "orkhon", "karabalghasun", "ordu-baliq", "tang dynasty", "bögü",
    "ouïgour", "medieval", "9th century", "8th century", "10th century",
    "steppe", "nomad", "turkic", "old turkic", "runic", "yenisei",
    "buddhist", "tocharian", "mongolia", "kara-balghasun",
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("corpus")


def reconstruct_abstract(idx: dict | None) -> str:
    if not idx:
        return ""
    pairs = sorted((p, w) for w, ps in idx.items() for p in ps)
    return " ".join(w for _, w in pairs)


def build_search_clause(terms: list[str]) -> str:
    return " OR ".join(f'"{t}"' for t in terms)


def request_with_retry(params: dict, max_attempts: int = 5) -> dict:
    headers = {"User-Agent": USER_AGENT}
    delay = 1.0
    for attempt in range(1, max_attempts + 1):
        try:
            r = requests.get(BASE, params=params, headers=headers, timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                log.warning("HTTP %s on attempt %d; sleeping %.1fs", r.status_code, attempt, delay)
                time.sleep(delay)
                delay *= 2
                continue
            r.raise_for_status()
        except requests.RequestException as e:
            log.warning("request error attempt %d: %s; sleeping %.1fs", attempt, e, delay)
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"OpenAlex request failed after {max_attempts} attempts")


def fetch_group(name: str, terms: list[str]) -> Iterator[dict]:
    search_clause = build_search_clause(terms)
    filter_str = f"title_and_abstract.search:{search_clause},type:article|book-chapter"
    cursor: str | None = "*"
    page = 0
    seen_total = 0
    total_count: int | None = None

    while cursor:
        page += 1
        params = {
            "filter": filter_str,
            "per-page": 200,
            "cursor": cursor,
            "mailto": MAILTO,
        }
        data = request_with_retry(params)
        meta = data.get("meta", {})
        results = data.get("results", [])
        if total_count is None:
            total_count = meta.get("count")
            log.info("[%s] total matching works: %s", name, total_count)
        seen_total += len(results)
        log.info(
            "[%s] page %d: %d results (cumulative %d / %s)",
            name, page, len(results), seen_total, total_count,
        )
        for w in results:
            yield w
        cursor = meta.get("next_cursor")
        if not results:
            break
        time.sleep(0.2)


def matched_terms(text: str, terms: list[str]) -> list[str]:
    low = text.lower()
    return [t for t in terms if t.lower() in low]


def is_modern_xinjiang(title: str, abstract: str) -> bool:
    blob = f"{title}\n{abstract}".lower()
    modern_hits = sum(1 for s in MODERN_SIGNALS if s in blob)
    historical_hits = sum(1 for s in HISTORICAL_ANCHORS if s in blob)
    return modern_hits >= 1 and historical_hits == 0


def extract_authors(work: dict) -> list[str]:
    out = []
    for a in work.get("authorships", []) or []:
        author = a.get("author") or {}
        name = author.get("display_name")
        if name:
            out.append(name)
    return out


def extract_venue(work: dict) -> str | None:
    hv = work.get("host_venue") or {}
    name = hv.get("display_name")
    if name:
        return name
    primary = work.get("primary_location") or {}
    src = primary.get("source") or {}
    return src.get("display_name")


def extract_concepts(work: dict) -> list[dict]:
    return [
        {"display_name": c.get("display_name"), "score": c.get("score")}
        for c in (work.get("concepts") or [])
    ]


def extract_oa_url(work: dict) -> str | None:
    best = work.get("best_oa_location") or {}
    url = best.get("url") or best.get("pdf_url")
    if url:
        return url
    oa = work.get("open_access") or {}
    return oa.get("oa_url")


def extract(work: dict, group: str, terms: list[str]) -> dict:
    title = work.get("title") or ""
    abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
    return {
        "id": work.get("id"),
        "doi": work.get("doi"),
        "title": title,
        "abstract": abstract,
        "publication_year": work.get("publication_year"),
        "authors": extract_authors(work),
        "venue": extract_venue(work),
        "concepts": extract_concepts(work),
        "oa_url": extract_oa_url(work),
        "cited_by_count": work.get("cited_by_count"),
        "type": work.get("type"),
        "group": group,
        "matched_terms": matched_terms(f"{title}\n{abstract}", terms),
    }


def write_jsonl(records: list[dict], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(path)


def collect(group: str, terms: list[str], filter_modern: bool) -> list[dict]:
    seen: set[str] = set()
    records: list[dict] = []
    dropped_modern = 0
    for w in fetch_group(group, terms):
        wid = w.get("id")
        if not wid or wid in seen:
            continue
        seen.add(wid)
        rec = extract(w, group, terms)
        if filter_modern and is_modern_xinjiang(rec["title"], rec["abstract"]):
            dropped_modern += 1
            log.debug("[%s] dropped modern: %s", group, rec["title"][:120])
            continue
        records.append(rec)
    if filter_modern:
        log.info("[%s] dropped %d works as modern-Xinjiang", group, dropped_modern)
    return records


def summarize(group: str, records: list[dict]) -> None:
    n = len(records)
    print(f"\n=== {group} ===")
    print(f"total works: {n}")

    years = [r["publication_year"] for r in records if r.get("publication_year")]
    decades: Counter = Counter((y // 10) * 10 for y in years)
    if decades:
        print("year distribution (per decade):")
        for d in sorted(decades):
            print(f"  {d}s  {decades[d]:>5}")

    venues = Counter(r["venue"] for r in records if r.get("venue"))
    print("top 10 venues:")
    for v, c in venues.most_common(10):
        print(f"  {c:>4}  {v}")


def main() -> None:
    log.info("starting corpus fetch (mailto=%s)", MAILTO)

    gokturk = collect("gokturk", GOKTURK_TERMS, filter_modern=False)
    write_jsonl(gokturk, OUT_DIR / "gokturk_works.jsonl")
    log.info("wrote %d Göktürk records", len(gokturk))

    uyghur = collect("uyghur", UYGHUR_TERMS, filter_modern=True)
    write_jsonl(uyghur, OUT_DIR / "uyghur_works.jsonl")
    log.info("wrote %d Uyghur records (post-filter)", len(uyghur))

    summarize("Göktürk", gokturk)
    summarize("Uyghur (historical-leaning)", uyghur)


if __name__ == "__main__":
    main()
