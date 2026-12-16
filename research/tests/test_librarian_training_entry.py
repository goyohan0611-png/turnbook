"""Explicit training authorization and small-batch invariants; no models or paid calls."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import librarian_training_entry as entry
import librarian_round3_export as exporting
import librarian_fit_pipeline as pipeline


def authorization_fixture(tmp_path):
    root = tmp_path / "research/runs/new-training"
    entry.common.write_json(root / "protocol.json", {"training": "synthetic only"})
    entry.common.write_json(root / "evaluation-stop.json", {"complete": False})
    source = root / "training-authorization.json"
    auth = {"status": "authorized", "scope": "new_synthetic_small_reranker_training_only",
            "external_e2e_allowed": False, "original_A_gate_satisfied": False,
            "protocol_sha256": entry.common.sha(root / "protocol.json"),
            "evaluation_stop_sha256": entry.common.sha(root / "evaluation-stop.json"),
            "base_model_files_sha256": {},
            "model_output": "research/runs/librarian-model/new",
            "onnx_output": "research/runs/librarian-model/new-onnx"}
    entry.common.write_json(source, auth)
    return source, auth


def test_training_authorization_replaces_gate_without_claiming_A_complete(tmp_path):
    source, auth = authorization_fixture(tmp_path)
    with patch.object(entry, "HERE", tmp_path / "research"), patch.object(entry.common, "ROOT", tmp_path):
        result, root = entry.authorized(source)
        assert result["original_A_gate_satisfied"] is False
        assert json.loads((root / "evaluation-stop.json").read_text())["complete"] is False
        auth["original_A_gate_satisfied"] = True
        entry.common.write_json(source, auth)
        try:
            entry.authorized(source)
        except RuntimeError as error:
            assert "EXPLICIT_SYNTHETIC_ONLY_TRAINING_AUTHORIZATION_REQUIRED" in str(error)
        else:
            raise AssertionError("The user switch cannot fabricate a passed evaluation gate")


def test_training_authorization_rejects_changed_protocol_and_output_escape(tmp_path):
    source, auth = authorization_fixture(tmp_path)
    with patch.object(entry, "HERE", tmp_path / "research"), patch.object(entry.common, "ROOT", tmp_path):
        auth["model_output"] = "elsewhere"
        entry.common.write_json(source, auth)
        try:
            entry.authorized(source)
        except RuntimeError as error:
            assert "MODEL_OUTPUT_OUTSIDE" in str(error)
        else:
            raise AssertionError("Only isolated research model outputs are allowed")
        auth["model_output"] = "research/runs/librarian-model/new"
        entry.common.write_json(source, auth)
        entry.common.write_json(source.parent / "protocol.json", {"changed": True})
        try:
            entry.authorized(source)
        except RuntimeError as error:
            assert "AUTHORIZED_PROTOCOL_CHANGED" in str(error)
        else:
            raise AssertionError("Do not silently alter the frozen protocol")


def test_int8_validation_batches_never_exceed_four_and_preserve_order():
    batches = []
    class Tokenizer:
        def encode_batch(self, pairs):
            batches.append(len(pairs))
            return [SimpleNamespace(ids=[int(pair[0])], attention_mask=[1], type_ids=[0]) for pair in pairs]
    class Session:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]
        def run(self, outputs, feed):
            return [feed["input_ids"]]
    with patch.object(exporting, "INFERENCE_BATCH", 4):
        values = exporting.scores(Session(), Tokenizer(), [(str(i), "text") for i in range(10)])
    assert batches == [4, 4, 2]
    assert list(values) == list(range(10))


def test_cost_includes_old_failed_and_new_attempts(tmp_path):
    auth = {"preflight_calls": 2, "call_accounting_roots": ["old", "new"],
            "prior_interrupted_call_count": 0, "codex_call_limit_including_prior_attempts": 6000}
    for folder, status in (("old", "failed"), ("new", "ok")):
        entry.common.append(tmp_path / folder / "calls.jsonl", {"status": "started"})
        entry.common.append(tmp_path / folder / "calls.jsonl", {"status": status})
    with patch.object(pipeline.common, "ROOT", tmp_path):
        result = pipeline.cost(auth)
    assert result["actual_attempts_including_preflight"] == 4
    assert result["successful_including_preflight"] == 3
    assert result["failed"] == 1


def test_service_ram_probe_loads_embedder_and_both_rank_sizes_without_budget_claim(tmp_path):
    from contextlib import contextmanager
    import os
    import psutil
    import librarian_core_gap_eval as harness
    import librarian_training_ram as ram
    root = tmp_path / "run"
    binary = tmp_path / "fixed-core.exe"
    binary.write_bytes(b"fake")
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.int8.onnx").write_bytes(b"fake-model")
    groups = [{"split": "dev", "top": top, "query": "new fictional query",
               "candidates": [{"text": "fictional candidate"}] * top} for top in (10, 30)]
    path = root / "data/groups.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(g) + "\n" for g in groups), encoding="utf-8")
    operations = []
    class Live:
        process = SimpleNamespace(pid=psutil.Process().pid)
        def ask(self, **kwargs):
            operations.append((kwargs["op"], len(kwargs.get("texts", []))))
            return {"vectors": [[1., 2.]]} if kwargs["op"] == "embed" else {"scores": [1.] * len(kwargs["texts"])}
    @contextmanager
    def fake_core(*args):
        yield Live()
    auth = {"service_probe_binary": "fixed-core.exe", "service_probe_binary_sha256": entry.common.sha(binary)}
    with patch.object(entry.common, "ROOT", tmp_path), patch.object(harness, "live_core", fake_core), \
            patch.dict(os.environ, os.environ.copy()):
        ram.service_ram(root, model, auth)
    result = entry.read(root / "ram-service.json")
    assert operations == [("embed", 1), ("rank", 10), ("rank", 30)]
    assert result["embedding_dimensions"] == 2
    assert result["deployment_total_ram_budget_passed"] is False
    assert result["full_product_background_service_measured"] is False
