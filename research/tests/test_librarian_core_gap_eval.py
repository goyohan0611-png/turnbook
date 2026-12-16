"""Rust packet attribution and exact parity must not falsely authorize cached answers."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import threading

SPEC = importlib.util.spec_from_file_location(
    "librarian_core_gap_eval", Path(__file__).resolve().parents[1] / "librarian_core_gap_eval.py")
CORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CORE)


def test_failed_rust_embed_never_populates_cache_or_leaks_raw_error(tmp_path):
    live = SimpleNamespace(ask=Mock(side_effect=TimeoutError("RAW_ERROR_MUST_NOT_PERSIST")),
                           alive=lambda: True, process=SimpleNamespace(poll=lambda: None))
    embedder = SimpleNamespace(_keep=Mock())
    try:
        CORE.keep_core_vectors(live, embedder, [" public sample "], tmp_path, "qid")
    except RuntimeError as error:
        assert str(error) == "CORE_EMBED_RPC_FAILED:TimeoutError"
    else:
        raise AssertionError("Core failures must fail the measurement")
    embedder._keep.assert_not_called()
    log = (tmp_path / "core-embedding-failures.jsonl").read_text(encoding="utf-8")
    assert "TimeoutError" in log
    assert "RAW_ERROR_MUST_NOT_PERSIST" not in log


def test_old_python_loader_finishes_before_core_model_cleanup():
    from turnbook.local_embedder import LocalEmbedder
    holding, release, cleared = threading.Event(), threading.Event(), threading.Event()

    def old_loader():
        with LocalEmbedder._loading:
            holding.set()
            assert release.wait(5)
            LocalEmbedder._model = object()
            LocalEmbedder._loaded.set()

    def cleanup():
        CORE.clear_python_models()
        cleared.set()

    loader = threading.Thread(target=old_loader)
    loader.start()
    assert holding.wait(5)
    cleaner = threading.Thread(target=cleanup)
    cleaner.start()
    assert not cleared.is_set()
    release.set()
    loader.join(5)
    cleaner.join(5)
    assert cleared.is_set()
    assert LocalEmbedder._model is None
    assert not LocalEmbedder._loaded.is_set()


def section(number, body):
    return ("[CONVERSATION_TURN | EPISODE | global | 2026-01-01T00:00:00] user conversation turn\n"
            + body + f"\nSource: longmemeval / s0000:{number}")


def test_real_footer_wins_over_source_text_inside_conversation():
    text = section(4, "Example\nSource: longmemeval / s9999:99\nactual detail")
    result = CORE.packet_metadata(text, {"s0000::4"}, ids=["s0000::4"], chars=30000)
    assert result["selected_ids"] == ["s0000::4"]
    assert result["answer_in_packet"] is True
    assert result["all_answer_turns_in_packet"] is True


def test_truncated_gold_and_missing_second_gold_are_distinguished():
    result = CORE.packet_metadata(section(4, "partial…[TRUNCATED]"), {"s0000::4", "s0000::5"})
    assert result["answer_in_packet"] is True
    assert result["all_answer_turns_in_packet"] is False
    assert result["answer_truncated"] is True


def test_core_structured_ids_must_match_rendered_packet():
    try:
        CORE.packet_metadata(section(4, "answer"), {"s0000::4"}, ids=["s0000::5"])
    except RuntimeError as error:
        assert str(error) == "CORE_STRUCTURED_IDS_AND_PACKET_FOOTERS_DISAGREE"
    else:
        raise AssertionError("Rendered evidence must bind the same source IDs as the core")


def test_exact_full_hook_input_required_for_parity():
    text = section(4, "answer")
    core = {"question_id": "q", "packets": {
        "brain_context": {"context": text, "selected_ids": ["s0000::4"]},
        "hook": {"context": "Turnbook memory: header\n\nNow: 2026-01-01\n\n" + text,
                 "selected_ids": ["s0000::4"]}}}
    python = {"packets": {"brain_context": core["packets"]["brain_context"],
                           "hook": {"context": "Turnbook memory: header\n\nNow: 2026-01-02\n\n" + text,
                                    "selected_ids": ["s0000::4"]}}}
    result = CORE.compare_packets(core, python)
    assert result["arms"]["brain_context"]["same"] is True
    assert result["arms"]["hook"]["same"] is False
    assert result["both_sizes_same"] is False
