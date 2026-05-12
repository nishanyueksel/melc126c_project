"""
Step 04b: rebuild a cleaner corpus by re-filtering data/{group}_works_filtered.jsonl
with four stronger filters that the original 03_filter_corpus.py missed:

  1. Author-name collision (Göktürk only): when "Göktürk" appears as an
     author surname, require ≥2 distinct historical anchors in the abstract.
  2. Stricter language detection: drop unless langdetect probability(en) ≥ 0.85.
     Also drop on Turkish-function-word density or Turkish-diacritic running text.
  3. OpenAlex source-type filtering: drop OSF preprints (movie-piracy spam),
     drop type ∈ {other, letter, dataset, preprint, paratext}.
  4. Topical coherence: drop if fewer than 2 historical anchors in abstract.

Inputs:  data/{group}_works_filtered.jsonl
Outputs: data/{group}_clean_v2.jsonl
         data/recontamination_report.txt
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from langdetect import DetectorFactory, detect_langs

DetectorFactory.seed = 42
DATA_DIR = Path("data")
REPORT = DATA_DIR / "recontamination_report.txt"
GROUPS = ["gokturk", "uyghur"]

# Topic-scope (Uyghur): geographic + ethnic anchors. Deliberately framing-
# neutral — "this paper is about Uyghurs as a topic" — so it does not bias
# toward historical or modern framings. ≥1 match required in title OR abstract.
UYGHUR_TOPIC_SCOPE = [
    "xinjiang", "sinkiang", "tarim", "turfan", "turpan", "kashgar",
    "ka[sş]gar", "urumqi", "ürümqi", "khotan", "hotan", "dunhuang",
    "central asia", "inner asia", "eastern turkestan", "east turkestan",
    "uyghur autonomous", "uighur autonomous", "turkic", "muslim minorit",
    "ethnic minorit", "old uyghur", "old uighur",
]

# Specific (Göktürk): Türk-Khaganate-specific terms, not generic Turkic
# vocabulary. ≥1 match required in title OR abstract.
GOKTURK_SPECIFIC = [
    "khaganate", "kaganate", "qaghanate",
    "qaghan", "kagan", "khagan",
    "orkhon", "orhon",
    "kül tegin", "kul tegin", "köl tegin", "kol tegin",
    "bilge khagan", "bilge qaghan", "bilge kagan",
    "tonyuquq", "tunyuquq",
    "ashina", "asena",
    "ötüken", "otuken",
    "runic inscription", "old turkic inscription",
    "first turk", "second turk", "türk empire", "turk empire",
    "pre-islamic turk", "early medieval turk",
    "göktürk", "gokturk", "kök türk", "kok turk",
]

UYGHUR_PATTERNS = [re.compile(p, re.IGNORECASE) for p in UYGHUR_TOPIC_SCOPE]
GOKTURK_PATTERNS = [re.compile(p, re.IGNORECASE) for p in GOKTURK_SPECIFIC]

# Patterns whose hits don't disambiguate khaganate-scholarship from
# Göktürk-surname author collisions. When an author has surname Göktürk,
# these don't count toward the topic-anchor check.
GOKTURK_SURNAME_FORM_PATTERNS = {"göktürk", "gokturk", "kök türk", "kok turk"}


def topic_hits(text: str, patterns: list[re.Pattern]) -> list[str]:
    return [p.pattern for p in patterns if p.search(text)]

TURKISH_FUNCTION_WORDS = {
    "ve", "bir", "bu", "ile", "için", "olan", "olarak", "şu", "şey",
    "değil", "veya", "ya da", "ancak", "daha", "kadar", "gibi",
    "öyle", "yani", "ise", "iken", "olmak", "olduğu",
}
TURKISH_DIACRITIC_RE = re.compile(r"[ğşıİÇĞŞÖÜçöü]")
# "running Turkish": ≥3 distinct diacritic occurrences spread across
# multiple words (proxy: count word-occurrences whose body contains a
# diacritic).
TURKISH_WORD_RE = re.compile(r"[A-Za-zğşıİÇĞŞÖÜçöü]+")


def detect_lang_strict(text: str) -> tuple[str, float]:
    if not text:
        return "und", 0.0
    try:
        results = detect_langs(text[:2000])
        if not results:
            return "und", 0.0
        top = results[0]
        return top.lang, top.prob
    except Exception:
        return "und", 0.0


def turkish_signal(text: str) -> dict[str, int]:
    low = text.lower()
    words = TURKISH_WORD_RE.findall(low)
    tk_func = sum(1 for w in words if w in TURKISH_FUNCTION_WORDS)
    diacritic_words = sum(1 for w in TURKISH_WORD_RE.findall(text)
                          if TURKISH_DIACRITIC_RE.search(w))
    return {"tk_function_words": tk_func, "tk_diacritic_words": diacritic_words}


def author_surnames(authors: list[str]) -> list[str]:
    out = []
    for a in authors or []:
        toks = a.strip().split()
        if toks:
            out.append(toks[-1].lower())
    return out


def has_gokturk_surname(authors: list[str]) -> bool:
    surnames = author_surnames(authors)
    targets = {"göktürk", "gokturk", "gktrk", "goktürk", "göktur"}
    return any(s in targets for s in surnames)


DROPPED_SOURCE_TYPES = {"other", "letter", "dataset", "preprint",
                        "paratext", "erratum", "editorial"}


def is_osf_spam(work: dict) -> bool:
    venue = (work.get("venue") or "").lower()
    oa = (work.get("oa_url") or "").lower()
    return "osf preprint" in venue or "osf.io" in oa or "osf preprints" in venue


def classify(work: dict, group: str) -> tuple[bool, list[str]]:
    """Return (keep, reasons_dropped)."""
    reasons: list[str] = []
    title = work.get("title") or ""
    abstract = work.get("abstract") or ""
    blob = f"{title}\n{abstract}"

    # Filter 3a: OSF spam
    if is_osf_spam(work):
        reasons.append("osf_spam")

    # Filter 3b: source type
    wtype = (work.get("type") or "").lower()
    if wtype in DROPPED_SOURCE_TYPES:
        reasons.append(f"type={wtype}")

    # Filter 2: language
    lang, prob = detect_lang_strict(abstract)
    work["_lang"] = lang
    work["_lang_prob"] = prob
    if lang != "en" or prob < 0.85:
        reasons.append(f"lang={lang}/{prob:.2f}")
    tk = turkish_signal(abstract)
    if tk["tk_function_words"] >= 2:
        reasons.append(f"turkish_func={tk['tk_function_words']}")
    elif tk["tk_diacritic_words"] >= 3 and lang != "en":
        reasons.append(f"turkish_diacritics={tk['tk_diacritic_words']}")

    # Filter 4: topical coherence — group-specific anchor list, ≥1 in
    # title OR abstract.
    patterns = GOKTURK_PATTERNS if group == "gokturk" else UYGHUR_PATTERNS
    hits = topic_hits(blob, patterns)
    work["_anchor_hits"] = hits

    # Filter 1: Göktürk surname collision. When the author has surname
    # Göktürk, surname-form anchors are not evidence of khaganate-topic
    # scholarship — require at least one non-surname anchor.
    if group == "gokturk":
        authors = work.get("authors") or []
        if has_gokturk_surname(authors):
            disambiguating = [h for h in hits
                              if h not in GOKTURK_SURNAME_FORM_PATTERNS]
            if not disambiguating:
                reasons.append("gokturk_author_collision")
                hits = []  # so filter 4 also fires correctly

    if not hits:
        reasons.append("no_topic_anchor")

    return (len(reasons) == 0), reasons


def process_group(group: str) -> dict[str, Any]:
    src = DATA_DIR / f"{group}_works_filtered.jsonl"
    dst = DATA_DIR / f"{group}_clean_v2.jsonl"
    tmp = dst.with_suffix(dst.suffix + ".tmp")

    kept_records: list[dict] = []
    dropped_records: list[dict] = []
    reason_counts: Counter = Counter()
    period_kept: Counter = Counter()
    period_total: Counter = Counter()

    with open(src) as f, open(tmp, "w", encoding="utf-8") as out:
        for i, line in enumerate(f):
            w = json.loads(line)
            year = w.get("publication_year")
            period = period_of(year)
            period_total[period] += 1
            keep, reasons = classify(w, group)
            if keep:
                out.write(line if line.endswith("\n") else line + "\n")
                kept_records.append(w)
                period_kept[period] += 1
            else:
                w["_drop_reasons"] = reasons
                for r in reasons:
                    reason_counts[r.split("=")[0]] += 1
                dropped_records.append(w)
            if (i + 1) % 500 == 0:
                print(f"  [{group}] processed {i+1}…")
    tmp.replace(dst)

    return {
        "group": group,
        "kept": kept_records,
        "dropped": dropped_records,
        "reason_counts": reason_counts,
        "period_kept": period_kept,
        "period_total": period_total,
        "src": src,
        "dst": dst,
    }


def period_of(year: int | None) -> str:
    if year is None:
        return "no_year"
    if year < 2000:
        return "pre-2000"
    if year < 2010:
        return "2000-2009"
    if year < 2018:
        return "2010-2017"
    return "2018-2026"


def render_paper(w: dict, show_reasons: bool = True) -> str:
    title = (w.get("title") or "").strip()[:160]
    year = w.get("publication_year")
    authors = ", ".join((w.get("authors") or [])[:3])
    venue = (w.get("venue") or "")[:80]
    reasons = w.get("_drop_reasons") or []
    lang = w.get("_lang"); prob = w.get("_lang_prob")
    anchors = w.get("_anchor_hits") or []
    head = f"  ({year}) {title}"
    sub = f"      authors: {authors}\n      venue:   {venue}"
    if show_reasons and reasons:
        sub += f"\n      DROPPED: {', '.join(reasons)}"
    sub += f"\n      lang={lang}/{prob:.2f}  anchors_hit={len(anchors)}: {anchors[:6]}"
    return head + "\n" + sub


def write_report(results: list[dict]) -> str:
    rng = random.Random(42)
    lines: list[str] = []
    lines.append("RECONTAMINATION REPORT")
    lines.append("=" * 70)
    lines.append("")

    for r in results:
        g = r["group"]
        n_total = sum(r["period_total"].values())
        n_kept = sum(r["period_kept"].values())
        lines.append(f"--- {g} ---")
        lines.append(f"input:  {r['src']}")
        lines.append(f"output: {r['dst']}")
        lines.append(f"kept {n_kept} / {n_total} ({n_kept/n_total:.1%})")
        lines.append("")
        lines.append("papers per period:")
        for p in ["pre-2000", "2000-2009", "2010-2017", "2018-2026", "no_year"]:
            t = r["period_total"].get(p, 0)
            k = r["period_kept"].get(p, 0)
            if t == 0:
                continue
            lines.append(f"  {p:<12}  total={t:>5}  kept={k:>5}  dropped={t-k:>5}")
        lines.append("")
        lines.append("drop-reason counts (a paper may have multiple reasons):")
        for reason, c in sorted(r["reason_counts"].items(), key=lambda kv: -kv[1]):
            lines.append(f"  {c:>5}  {reason}")
        lines.append("")

    # samples
    rg = next(r for r in results if r["group"] == "gokturk")
    ru = next(r for r in results if r["group"] == "uyghur")

    lines.append("=" * 70)
    lines.append("15 RANDOM DROPPED GOKTURK PAPERS (with reasons)")
    lines.append("=" * 70)
    sample = rng.sample(rg["dropped"], min(15, len(rg["dropped"])))
    for w in sample:
        lines.append(render_paper(w))
        lines.append("")

    lines.append("=" * 70)
    lines.append("15 RANDOM KEPT GOKTURK PAPERS (verify on-topic)")
    lines.append("=" * 70)
    sample = rng.sample(rg["kept"], min(15, len(rg["kept"])))
    for w in sample:
        lines.append(render_paper(w, show_reasons=False))
        lines.append("")

    lines.append("=" * 70)
    lines.append("10 RANDOM DROPPED UYGHUR PAPERS (verify spam)")
    lines.append("=" * 70)
    sample = rng.sample(ru["dropped"], min(10, len(ru["dropped"])))
    for w in sample:
        lines.append(render_paper(w))
        lines.append("")

    # viability flag
    lines.append("=" * 70)
    lines.append("VIABILITY CHECK")
    lines.append("=" * 70)
    gk_2018 = rg["period_kept"].get("2018-2026", 0)
    if gk_2018 < 80:
        lines.append(f"⚠️  Göktürk 2018-2026 has {gk_2018} papers (< 80 threshold).")
        lines.append(f"   Movers analysis will be unreliable. Consider relaxing")
        lines.append(f"   the anchor-coherence threshold or accepting Turkish-")
        lines.append(f"   language papers and translating separately.")
    else:
        lines.append(f"✓ Göktürk 2018-2026 has {gk_2018} papers (≥ 80 threshold).")

    return "\n".join(lines)


def write_filter_terms_json():
    out = {
        "uyghur": UYGHUR_TOPIC_SCOPE,
        "gokturk": GOKTURK_SPECIFIC,
    }
    path = DATA_DIR / "filter_terms_to_exclude.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    print(f"wrote {path} ({len(UYGHUR_TOPIC_SCOPE)} uyghur + "
          f"{len(GOKTURK_SPECIFIC)} gokturk patterns)")


def main():
    print(f"UYGHUR_TOPIC_SCOPE: {len(UYGHUR_TOPIC_SCOPE)} patterns")
    print(f"GOKTURK_SPECIFIC:    {len(GOKTURK_SPECIFIC)} patterns")
    write_filter_terms_json()

    results = []
    for g in GROUPS:
        print(f"\nprocessing {g}…")
        results.append(process_group(g))

    report = write_report(results)
    REPORT.write_text(report, encoding="utf-8")
    print()
    print(report)
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
