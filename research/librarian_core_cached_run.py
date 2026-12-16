"""Resume the unchanged Rust packet/reader/judge protocol with exact-input call reuse.

The coordinator's resource-policy amendment is recorded beside Step A's manifest.
Only identical prompts/models/settings reuse a response; cache hits are not Codex calls.
"""
import librarian_core_gap_eval as core
from librarian_call_cache import ExactCache, ROOT
import librarian_gap_eval as common


if __name__ == "__main__":
    cache = ExactCache()
    cache.seed_longmemeval(ROOT / "step-a")
    cache.seed_longmemeval(ROOT / "step-a-python")
    common.call_codex = cache.call
    core.main()
