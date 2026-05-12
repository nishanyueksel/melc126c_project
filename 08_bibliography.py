"""
Generate a bibliography for the final filtered corpus.

Reads data/{group}_clean_v2.jsonl for both groups.
Outputs:
  bibliography_full.csv  — sortable, all columns
  bibliography.bib       — BibTeX
  venue_distribution.txt — top 20 venues per group
"""

from __future__ import annotations

import csv
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

DATA_DIR = Path("data")
GROUPS = ["gokturk", "uyghur"]
PERIODS = ["pre-2000", "2000-2009", "2010-2017", "2018-2026"]


def assign_period(year: int | None) -> str:
    if year is None:
        return "no_year"
    if year < 2000:
        return "pre-2000"
    if year < 2010:
        return "2000-2009"
    if year < 2018:
        return "2010-2017"
    return "2018-2026"


def format_authors(authors: list[str]) -> str:
    authors = authors or []
    if not authors:
        return ""
    if len(authors) > 3:
        return f"{authors[0]} et al."
    return ", ".join(authors)


def first_author_lastname(authors: list[str]) -> str:
    for a in authors or []:
        parts = a.strip().split()
        if parts:
            return parts[-1]
    return "anon"


def clean_doi(doi: str | None) -> str:
    if not doi:
        return ""
    return doi.replace("https://doi.org/", "").strip()


def slugify(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^A-Za-z0-9]+", "", s).lower()
    return s


def bibtex_key(authors: list[str], year: int | None, title: str) -> str:
    last = slugify(first_author_lastname(authors))[:20] or "anon"
    yr = str(year) if year else "nd"
    words = re.findall(r"[A-Za-zÀ-ÿ]+", title)
    skip = {"the", "a", "an", "of", "on", "in", "and", "for", "to", "from"}
    word = next((slugify(w) for w in words if slugify(w) and w.lower() not in skip), "")
    word = word[:15] or "untitled"
    return f"{last}{yr}{word}"


def bibtex_escape(s: str) -> str:
    if not s:
        return ""
    # decode HTML entities for &amp; etc., then escape BibTeX special chars
    s = s.replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    s = s.replace("&#039;", "'").replace("&quot;", '"').replace("&nbsp;", " ")
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("\\", "\\textbackslash{}").replace("{", "\\{").replace("}", "\\}")
    s = s.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
    s = s.replace("_", "\\_").replace("$", "\\$").replace("^", "\\^{}")
    s = s.replace("~", "\\~{}")
    return s


def to_bibtex(rec: dict, key: str) -> str:
    fields = []
    if rec.get("authors_full"):
        fields.append(f"  author    = {{{bibtex_escape(rec['authors_full'])}}}")
    if rec.get("title"):
        fields.append(f"  title     = {{{bibtex_escape(rec['title'])}}}")
    if rec.get("year"):
        fields.append(f"  year      = {{{rec['year']}}}")
    if rec.get("venue"):
        fields.append(f"  journal   = {{{bibtex_escape(rec['venue'])}}}")
    if rec.get("doi"):
        fields.append(f"  doi       = {{{rec['doi']}}}")
    if rec.get("openalex_id"):
        fields.append(f"  url       = {{{rec['openalex_id']}}}")
    if rec.get("group"):
        fields.append(f"  keywords  = {{{rec['group']}}}")
    return f"@article{{{key},\n" + ",\n".join(fields) + "\n}\n"


def authors_bibtex(authors: list[str]) -> str:
    return " and ".join(a.strip() for a in (authors or []) if a)


def load_corpus() -> list[dict]:
    records: list[dict] = []
    for g in GROUPS:
        path = DATA_DIR / f"{g}_clean_v2.jsonl"
        with open(path) as f:
            for line in f:
                w = json.loads(line)
                year = w.get("publication_year")
                authors = w.get("authors") or []
                records.append({
                    "group": g,
                    "period": assign_period(year),
                    "year": year,
                    "title": (w.get("title") or "").strip(),
                    "first_author": authors[0] if authors else "",
                    "authors_short": format_authors(authors),
                    "authors_full": authors_bibtex(authors),
                    "n_authors": len(authors),
                    "venue": (w.get("venue") or "").strip(),
                    "doi": clean_doi(w.get("doi")),
                    "openalex_id": w.get("id") or "",
                    "type": w.get("type") or "",
                    "cited_by_count": w.get("cited_by_count") or 0,
                })
    return records


def write_csv(records: list[dict], path: Path):
    # sort: group, period, first author surname, year, title
    def sort_key(r):
        last = slugify(first_author_lastname(r.get("authors_full", "").split(" and ")))
        try:
            p_idx = PERIODS.index(r["period"])
        except ValueError:
            p_idx = len(PERIODS)
        return (r["group"], p_idx, last, r.get("year") or 0, r["title"].lower())

    records_sorted = sorted(records, key=sort_key)
    cols = ["group", "period", "year", "first_author", "authors_short",
            "n_authors", "title", "venue", "doi", "openalex_id", "type",
            "cited_by_count"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in records_sorted:
            writer.writerow(r)
    print(f"wrote {path} ({len(records_sorted)} rows)")


def write_bibtex(records: list[dict], path: Path):
    # sort: group, period, first author, year
    def sort_key(r):
        last = slugify(first_author_lastname(r.get("authors_full", "").split(" and ")))
        try:
            p_idx = PERIODS.index(r["period"])
        except ValueError:
            p_idx = len(PERIODS)
        return (r["group"], p_idx, last, r.get("year") or 0)

    records_sorted = sorted(records, key=sort_key)
    used_keys: dict[str, int] = {}
    with path.open("w", encoding="utf-8") as f:
        current = None
        for r in records_sorted:
            section = (r["group"], r["period"])
            if section != current:
                f.write(f"\n% =========================================\n")
                f.write(f"% {r['group'].upper()} — {r['period']}\n")
                f.write(f"% =========================================\n\n")
                current = section
            base_key = bibtex_key(
                r["authors_full"].split(" and ") if r["authors_full"] else [],
                r["year"], r["title"])
            used_keys[base_key] = used_keys.get(base_key, 0) + 1
            key = base_key if used_keys[base_key] == 1 else f"{base_key}{chr(ord('a') + used_keys[base_key] - 2)}"
            f.write(to_bibtex(r, key))
    print(f"wrote {path} ({len(records_sorted)} entries)")


def print_counts(records: list[dict]):
    by_group: dict[str, Counter] = {g: Counter() for g in GROUPS}
    for r in records:
        by_group[r["group"]][r["period"]] += 1
    label = {"gokturk": "Göktürk", "uyghur": "Uyghur"}
    print()
    for g in GROUPS:
        counts = by_group[g]
        total = sum(counts.values())
        parts = []
        for p in PERIODS:
            parts.append(f"{p}: {counts.get(p, 0)}")
        if counts.get("no_year"):
            parts.append(f"no_year: {counts['no_year']}")
        print(f"{label[g]} corpus: {total} papers ({', '.join(parts)})")


def write_venue_distribution(records: list[dict], path: Path):
    lines: list[str] = []
    for g in GROUPS:
        venues = Counter(r["venue"] for r in records if r["group"] == g and r["venue"])
        total_with_venue = sum(venues.values())
        n_with = sum(1 for r in records if r["group"] == g and r["venue"])
        n_total = sum(1 for r in records if r["group"] == g)
        label = {"gokturk": "Göktürk", "uyghur": "Uyghur"}[g]
        lines.append("=" * 72)
        lines.append(f"{label.upper()} — top 20 venues")
        lines.append(f"  papers with venue: {n_with}/{n_total} "
                     f"({n_with / n_total:.1%}); unique venues: {len(venues)}")
        lines.append("=" * 72)
        for venue, c in venues.most_common(20):
            pct = c / total_with_venue
            lines.append(f"  {c:>4}  {pct:5.1%}  {venue}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {path}")
    print("\n" + "\n".join(lines))


def main():
    records = load_corpus()
    print(f"loaded {len(records)} records from clean_v2 files")

    write_csv(records, Path("bibliography_full.csv"))
    write_bibtex(records, Path("bibliography.bib"))
    print_counts(records)
    write_venue_distribution(records, Path("venue_distribution.txt"))


if __name__ == "__main__":
    main()
