"""Check only OLD synthetic histories for the proposed round-three domain concepts.

This is an exclusion/provenance audit, never training input. No benchmark is loaded.
Keyword absence is useful evidence, not a claim of complete semantic non-overlap.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
RAW = HERE / "runs/librarian-data/raw"
OUT = HERE / "runs/librarian-round3/domain-concept-audit.json"
PATTERNS = {
    "botanical_seed_bank": r"seed[\s-]*bank|종자\s*은행|종자\s*보존고",
    "underwater_archaeology": r"underwater\s+archaeolog|해저\s*고고|수중\s*고고",
    "satellite_ground_station": r"ground[\s-]+station|지상국|위성\s*(?:관제|수신)",
    "medieval_manuscript_digitization": r"medieval\s+(?:manuscript|document)|중세\s*(?:필사|사본)|manuscript\s+digitiz",
    "apiary": r"apiary|bee[\s-]*hive|양봉|벌통",
    "snow_observatory": r"snow\s+observator|적설\s*(?:관측|센서)|설원\s*관측",
    "community_radio_archive": r"radio\s+archiv|라디오\s*아카이브|tape\s+restor|테이프\s*복원",
    "coral_nursery": r"coral\s+(?:nursery|propag|tank)|산호\s*(?:양식|보육|증식)",
}


def run():
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    files = sorted(RAW.glob("*.json"))
    if len(files) != 250:
        raise RuntimeError("EXPECTED_250_OLD_SYNTHETIC_HISTORIES")
    compiled = {name: re.compile(pattern, re.I) for name, pattern in PATTERNS.items()}
    hits = {name: [] for name in compiled}
    hashes = {}
    for path in files:
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        content = raw.decode("utf-8")
        for name, pattern in compiled.items():
            found = sorted(set(m.group().lower() for m in pattern.finditer(content)))
            if found:
                hits[name].append({"old_history": path.name, "matched_concepts": found})
    result = {"source": str(RAW), "old_histories": len(files), "patterns": PATTERNS,
              "hits": hits, "old_history_sha256": hashes,
              "new_training_examples_generated": 0, "benchmarks_loaded": False,
              "scope": "Bilingual concept/metadata exclusion audit only; absence does not prove semantic absence"}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"old_histories": len(files), "hit_histories_by_concept": {k: len(v) for k, v in hits.items()},
                      "benchmarks_loaded": False}, ensure_ascii=False))


if __name__ == "__main__":
    run()
