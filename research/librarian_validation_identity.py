"""Identify fresh synthetic validation without reading external benchmarks."""
import hashlib
import json


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def validation_identity(groups):
    dev = [g for g in groups if g["split"] == "dev"]
    if not dev:
        raise RuntimeError("NEW_SYNTHETIC_VALIDATION_EMPTY")
    dev_runs = {g["run"] for g in dev}
    dev_domains = {g["domain"] for g in dev}
    if any(g["split"] != "dev" and (g["run"] in dev_runs or g["domain"] in dev_domains)
           for g in groups):
        raise RuntimeError("NEW_VALIDATION_MUST_BE_DISJOINT_FROM_OTHER_SPLITS")
    counts = {str(top): sum(g["top"] == top for g in dev) for top in (10, 30)}
    questions = [{(g["run"], g["qid"].rsplit("-top", 1)[0])
                  for g in dev if g["top"] == top} for top in (10, 30)]
    if not counts["10"] or questions[0] != questions[1] or any(
            counts[str(top)] != len(questions[i]) for i, top in enumerate((10, 30))):
        raise RuntimeError("PAIRED_TOP10_TOP30_VALIDATION_REQUIRED")
    return {"split": "dev", "validation_groups_sha256": digest(dev),
            "run_ids": sorted(dev_runs), "domains": sorted(dev_domains),
            "groups_by_top": counts, "histories": len(dev_runs)}
