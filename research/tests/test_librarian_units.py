"""Exchange boundaries and token budgets are part of the storage contract."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from librarian_units import build_units, build_prepared_units, prepare, prepared_pair


class CharacterTokenizer:
    def pieces(self, text):
        return list(text)


def test_exchange_boundaries_links_and_explicit_metadata():
    history = {"sessions": [{"date": "2026-01-01", "app": "codex", "project_folder": "demo",
        "turns": [{"role": "assistant", "text": "orphan"},
                  {"role": "user", "text": "Change timeout"},
                  {"role": "assistant", "text": "Did: edited src/retry.rs\nSet 18 seconds."},
                  {"role": "user", "text": "thanks"}]},
        {"date": "2026-01-03", "turns": [{"role": "user", "text": "new question"},
                                            {"role": "assistant", "text": "new answer"}]}]}
    units, refs = build_units(history, "fictional")
    assert len(units) == 3
    assert refs[(0, 1)] == refs[(0, 2)]
    assert (0, 0) not in refs
    assert units[0]["header"]["files_changed"] == ["src/retry.rs"]
    assert units[1]["assistant"] == ""
    assert units[1]["next_id"] == units[2]["id"]
    assert units[2]["previous_id"] == units[1]["id"]
    assert units[0]["previous_id"] is None and units[2]["next_id"] is None
    assert units[2]["header"]["project_folder"] == "unknown"
    assert build_units(history, "fictional") == (units, refs)


def test_prepared_text_keeps_both_speakers_and_pair_budget():
    unit = {"header_text": "Date: 2026-01-01 App: codex Project: demo",
            "user": "User request " * 30, "assistant": "Applied value " * 30}
    tok = CharacterTokenizer()
    text = prepare(unit, tok)
    assert len(tok.pieces(text)) <= 96
    assert "User:" in text and "Assistant:" in text and "Applied" in text
    a, b = prepared_pair("question" * 50, text, tok)
    assert len(tok.pieces(a)) + len(tok.pieces(b)) + 4 <= 128
    assert (a, b) == prepared_pair("question" * 50, text, tok)


def test_neural_work_is_gated_before_import(tmp_path, monkeypatch):
    import builtins
    from types import SimpleNamespace
    import pytest
    import librarian_units_fit as fit
    monkeypatch.setattr(fit, "GATE", tmp_path / "absent-stage5-done")
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] not in ("torch", "transformers", "onnxruntime")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    for stage in (fit.train, fit.export, fit.evaluate, fit.speed):
        with pytest.raises(RuntimeError, match="STAGE5_DONE_REQUIRED"):
            stage(SimpleNamespace())
    with pytest.raises(RuntimeError, match="STAGE5_DONE_REQUIRED"):
        fit.Runtime(tmp_path / "missing.onnx")


def test_did_keeps_reads_but_only_marks_explicit_changes():
    history = {"sessions": [{"date": "2026-01-02", "turns": [
        {"role": "user", "text": "fix"},
        {"role": "assistant", "text": "Did: read docs/guide.md\nDid: edited C:\\demo\\src\\retry.rs"}]}]}
    units, _ = build_units(history, "fictional")
    assert units[0]["header"]["files_changed"] == ["C:\\demo\\src\\retry.rs"]
    assert "Did: read docs/guide.md" in units[0]["header_text"]


def test_short_request_lends_unused_space_to_the_answer():
    unit = {"header_text": "D", "user": "ok", "assistant": "Please keep result. Applied delta 19"}
    text = prepare(unit, CharacterTokenizer(), budget=62)
    assert "delta 19" in text and len(text) <= 62


def test_complete_reference_builder_includes_ready_text():
    history = {"sessions": [{"date": "2026-01-02", "app": "codex", "project_folder": "demo",
        "turns": [{"role": "user", "text": "Fix retry"},
                  {"role": "assistant", "text": "Applied delta 19"}]}]}
    units, refs = build_prepared_units(history, "fictional", CharacterTokenizer())
    assert refs[(0, 0)] == refs[(0, 1)] == units[0]["id"]
    assert "Date:" in units[0]["prepared_text"]
    assert "User:" in units[0]["prepared_text"] and "Assistant:" in units[0]["prepared_text"]
    assert len(units[0]["prepared_text"]) <= 96
    assert len(units[0]["prepared_save_text"]) <= 62


def test_majority_predictions_expose_binary_and_fourway_difference():
    from librarian_units_fit import save_metrics
    from librarian_units_data import LABELS
    rows = [{"language": "Korean", "label": label} for label in LABELS]
    result = save_metrics(rows, ["unrelated"] * 4, "unrelated")["all"]
    assert result["accuracy"] == result["majority_baseline"] == 0.25
    assert result["per_relation"]["newer_value"]["one_vs_rest_accuracy"] == 0.75
    assert result["per_relation"]["newer_value"]["accuracy"] == 0.0
    assert result["per_relation"]["unrelated"]["one_vs_rest_accuracy"] == 0.25
    assert result["per_relation"]["unrelated"]["accuracy"] == 1.0
    assert result["per_relation"]["unrelated"]["binary_majority_baseline"] == 0.75


def test_information_loss_is_kept_in_evaluation_denominators():
    from librarian_units_data import curate_labels
    primary = {"bad_questions": [0], "bad_pairs": [1], "corrections": []}
    visibility = {"bad_questions": [2], "bad_pairs": [3],
                  "insufficient_questions": [4], "insufficient_pairs": [5]}
    training = curate_labels(primary, visibility, "train")
    assert training["bad_questions"] == [0, 2, 4]
    assert training["bad_pairs"] == [1, 3, 5]
    for split in ("dev", "test", "unseen", "old_heldout", "probe"):
        evaluation = curate_labels(primary, visibility, split)
        assert evaluation["bad_questions"] == [0, 2]
        assert evaluation["bad_pairs"] == [1, 3]
        assert evaluation["insufficient_questions"] == [4]
        assert evaluation["insufficient_pairs"] == [5]
