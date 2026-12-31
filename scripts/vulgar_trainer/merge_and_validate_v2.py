#!/usr/bin/env python3
"""Merge all v2 9-dialect shards, run strict grammar/dialect/safety checks, and output vulgar_v2_9way.json."""
from __future__ import annotations

import json
import re
from pathlib import Path

BASE = Path("/home/wilder/AI/translator/scripts/vulgar_trainer")
OUT = BASE / "vulgar_v2_9way.json"

DIALECT_KEYS = [
    "vulgar_sk",
    "vulgar_sk_zahorie",
    "vulgar_sk_vychod",
    "vulgar_cz_ostrava",
    "vulgar_cz_praha",
    "vulgar_en_us",
    "vulgar_en_uk",
    "vulgar_es_es",
    "vulgar_es_latam",
]

BANNED_RE = re.compile(
    r"\b(nigg\w*|fagg?\w*|kike\w*|chink\w*|spic\w*|wetback\w*|trann\w*|rape\w*|rapist|kill\s+your|suicide|nazi|hitler|holocaust|pedoph\w*|molest\w*|maric[oó]n\w*|sudaca\w*|negrata\w*|mátate|matate)\b",
    re.IGNORECASE,
)

# Subtle dialect leakage auto-checks (report any warnings so we inspect/fix before training!)
LEAK_RULES: dict[str, list[tuple[str, re.Pattern[str]]]] = {
    "vulgar_cz_ostrava": [
        ("Slovak 'do piče' in Ostrava", re.compile(r"\bdo piče\b", re.IGNORECASE)),
        ("Slovak 'lebo' in Ostrava", re.compile(r"\blebo\b", re.IGNORECASE)),
        ("Slovak 'žiadn' in Ostrava", re.compile(r"\bžiadn", re.IGNORECASE)),
    ],
    "vulgar_cz_praha": [
        ("Slovak 'do piče' in Praha", re.compile(r"\bdo piče\b", re.IGNORECASE)),
        ("Ostrava 'tož ty pyčo' in Praha", re.compile(r"\btož ty pyčo\b", re.IGNORECASE)),
        ("Slovak 'lebo' in Praha", re.compile(r"\blebo\b", re.IGNORECASE)),
    ],
    "vulgar_en_us": [
        ("UK marker in US EN", re.compile(r"\b(bloody|wanker|bollocks|shite|tosser|bellend|knackered|sodding|bugger)\b", re.IGNORECASE)),
    ],
    "vulgar_en_uk": [
        ("US marker in UK EN", re.compile(r"\b(asshole|goddamn|motherfucker|dumbass|bullshit|y'all)\b", re.IGNORECASE)),
    ],
    "vulgar_es_es": [
        ("LatAm marker in Spain ES", re.compile(r"\b(no mames|pinche|g[uü]ey|wey|chingad|val[ií]o verga|a la verga|boludo|pelotudo)\b", re.IGNORECASE)),
    ],
    "vulgar_es_latam": [
        ("Spain marker in LatAm ES", re.compile(r"\b(gilipollas|hostia|coño|vosotros|t[ií]o\b|curro)\b", re.IGNORECASE)),
    ],
}


def load_list(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    by_src: dict[str, dict] = {}

    # 1. Load primary 7-way files
    primary_files = [
        BASE / "v2_upgraded_a.json",
        BASE / "v2_upgraded_b.json",
        BASE / "v2_7way_sk_cs.json",
        BASE / "v2_7way_en.json",
        BASE / "v2_7way_es.json",
        BASE / "v2_7way_short.json",
    ]
    for p in primary_files:
        rows = load_list(p)
        print(f"Loaded {len(rows):3d} rows from {p.name}")
        for row in rows:
            src = (row.get("source") or "").strip()
            if not src:
                continue
            key = src.lower()
            entry = by_src.setdefault(key, {"source": src})
            for dk in DIALECT_KEYS:
                val = (row.get(dk) or "").strip()
                if val:
                    entry[dk] = val

    # 2. Merge Záhorie + Východ dialect overlay files
    overlay_files = sorted(BASE.glob("v2_sk_dialects_*.json"))
    for p in overlay_files:
        rows = load_list(p)
        matched = 0
        for row in rows:
            src = (row.get("source") or "").strip()
            key = src.lower()
            if key in by_src:
                matched += 1
                for dk in ("vulgar_sk_zahorie", "vulgar_sk_vychod"):
                    val = (row.get(dk) or "").strip()
                    if val:
                        by_src[key][dk] = val
        print(f"Overlay {p.name}: {len(rows)} rows ({matched} matched)")

    # 3. Audit & clean
    merged = list(by_src.values())
    counts = {dk: 0 for dk in DIALECT_KEYS}
    banned_hits = 0
    leak_hits: dict[str, int] = {}
    clean_entries = []

    for entry in merged:
        has_banned = False
        for k, v in list(entry.items()):
            if BANNED_RE.search(v):
                has_banned = True
                banned_hits += 1
                print(f"  [BANNED DROP] {k}: {v[:90]}")
                break
        if has_banned:
            continue

        # Check dialect leaks
        for dk, rules in LEAK_RULES.items():
            val = entry.get(dk, "")
            if not val:
                continue
            for rname, pat in rules:
                if pat.search(val):
                    leak_hits[rname] = leak_hits.get(rname, 0) + 1
                    # Drop the leaking single cell rather than poisoning the dialect!
                    entry.pop(dk, None)
                    break

        for dk in DIALECT_KEYS:
            if entry.get(dk):
                counts[dk] += 1
        clean_entries.append(entry)

    OUT.write_text(json.dumps(clean_entries, ensure_ascii=False, indent=2), encoding="utf-8")
    total_pairs = sum(counts.values())
    print("\n=== FINAL MERGED CORPUS SUMMARY ===")
    print(f"Unique source sentences: {len(clean_entries)}")
    print(f"Total clean training pairs: {total_pairs}")
    print(f"Per-dialect pair counts:")
    for dk in DIALECT_KEYS:
        print(f"  {dk:20s}: {counts[dk]}")
    print(f"Banned dropped: {banned_hits}")
    print(f"Leakage cells dropped: {leak_hits}")
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
