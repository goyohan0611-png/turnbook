"""Run fixed-pool dense retrieval and a local partial fine-tune of multilingual E5 small."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import math
import os
import random
import re
import shutil
import sys
import time

from prepare import read, write
from sources import BASE, E5, LOCAL, sha256
import numpy as np

SEED = 1107
MODES = ("question", "context", "standalone")
RUN = LOCAL / "run-seed-1107"
GEMMA = "onnx-community/embeddinggemma-300m-ONNX"
GEMMA_REV = "5090578d9565bb06545b4552f76e6bc2c93e4a66"
QUOTED = re.compile(r"‘([^’]+)’")


def query_text(row, mode):
    question, history = row["question"], row["history"]
    if mode == "question" or not history:
        return question
    if mode == "context":
        return "\n".join([*history, question])
    lang = row["direction"].split("-")[0]
    last_turn = history[-1]
    quoted = QUOTED.findall(last_turn)
    if quoted:
        subject = " / ".join(quoted)
    elif history[0].startswith("Article: "):
        subject = history[0].removeprefix("Article: ")
    else:
        subject = re.sub(r"^(?:No, I meant |아니, )|(?: 말한 거였어)[.!?]*$", "", last_turn).strip(
            ". !?"
        )
    if lang == "ko":
        if re.search(r"왜.*멈췄", question):
            return f"{subject} 임무 종료 이유"
        stripped = re.sub(r"^(?:아|근데|음|아니)[ ,]+", "", question, count=1)
        replaced = stripped.replace("그거", subject, 1)
    else:
        if re.search(r"why did that thing stop", question, re.I):
            return f"{subject} mission end reason"
        stripped = re.sub(r"^(?:oh|well|wait)[ ,]+", "", question, flags=re.I)
        replaced = re.sub(
            r"\b(?:he|she|it|they|that thing)\b", lambda _: subject, stripped, count=1, flags=re.I
        )
    return replaced if replaced != stripped else f"{subject} {stripped}"


def document_text(row):
    if row["kind"].startswith("nasa_"):
        return row["text"]
    return f"{row['title']}\n{row['text']}"


def split_batches(rows, size):
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


class E5Encoder:
    def __init__(self, threads, max_length):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        from transformers import AutoModel, AutoTokenizer
        import torch

        self.torch = torch
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
        self.model = AutoModel.from_pretrained(BASE, add_pooling_layer=False, local_files_only=True)
        self.max_length = max_length

    def forward(self, texts, max_length=None, *, normalize=True):
        inputs = self.tokenizer(
            texts,
            max_length=max_length or self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        hidden = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.torch.nn.functional.normalize(pooled, dim=-1) if normalize else pooled

    def encode(self, texts, query=False, *, normalize=True):
        prefix = "query: " if query else "passage: "
        self.model.eval()
        vectors = {}
        with self.torch.inference_mode():
            unique = sorted(set(texts), key=lambda t: (len(t), t))
            for chunk in split_batches(unique, 12):
                found = self.forward([prefix + t for t in chunk], normalize=normalize).cpu().numpy()
                vectors.update(zip(chunk, found))
        return np.stack([vectors[t] for t in texts])


class GemmaEncoder:
    def __init__(self, snapshot, threads, staging):
        from tokenizers import Tokenizer
        import onnxruntime as ort

        self.tokenizer_path = snapshot / "tokenizer.json"
        self.model_path = snapshot / "onnx" / "model_q4.onnx"
        self.weight_path = self.model_path.with_suffix(".onnx_data")
        if not all(
            path.is_file() for path in (self.tokenizer_path, self.model_path, self.weight_path)
        ):
            raise FileNotFoundError(f"Incomplete installed Gemma Q4 snapshot at {snapshot}")
        # ONNX Runtime rejects symlinks whose external weights resolve outside its model folder.
        # Stage copies under the run directory so the installed files can be opened read-only.
        for path in (self.model_path, self.weight_path):
            shutil.copyfile(path, staging / path.name)
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.enable_truncation(256)
        self.tokenizer.enable_padding()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.enable_cpu_mem_arena = False
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(staging / self.model_path.name), options, providers=["CPUExecutionProvider"]
        )
        self.version = ort.__version__
        self.inputs = {row.name for row in self.session.get_inputs()}
        self.has_pooled = any(
            row.name == "sentence_embedding" for row in self.session.get_outputs()
        )

    def encode(self, texts, query=False):
        prefix = "task: search result | query: " if query else "title: none | text: "
        unique = sorted(set(texts), key=lambda t: (len(t), t))
        vectors = {}
        for chunk in split_batches(unique, 12):
            encoded = self.tokenizer.encode_batch([prefix + t for t in chunk])
            ids = np.array([t.ids for t in encoded], dtype=np.int64)
            mask = np.array([t.attention_mask for t in encoded], dtype=np.int64)
            feed = dict(input_ids=ids, attention_mask=mask)
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            if self.has_pooled:
                (pooled,) = self.session.run(["sentence_embedding"], feed)
            else:
                hidden = self.session.run(None, feed)[0]
                weights = mask[..., None].astype(np.float32)
                pooled = (hidden * weights).sum(1) / weights.sum(1).clip(min=1e-9)
            pooled = pooled.astype(np.float32)
            pooled /= np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-12)
            vectors.update(zip(chunk, pooled))
        return np.stack([vectors[t] for t in texts])

    def files(self):
        return {
            name: sha256(path)
            for name, path in (
                ("tokenizer.json", self.tokenizer_path),
                ("model_q4.onnx", self.model_path),
                ("model_q4.onnx_data", self.weight_path),
            )
        }


def metrics(rows):
    count = len(rows)
    result = {"n": count}
    for cutoff in (10, 30):
        result[f"recall@{cutoff}"] = (
            sum(sum(r <= cutoff for r in row["ranks"].values()) / len(row["ranks"]) for row in rows)
            / count
        )
        result[f"hit@{cutoff}"] = sum(min(row["ranks"].values()) <= cutoff for row in rows) / count
    result["mrr@10"] = sum(1 / r for row in rows if (r := min(row["ranks"].values())) <= 10) / count
    result["hit@1"] = sum(min(row["ranks"].values()) == 1 for row in rows) / count
    return result


def evaluate(model, data, run, label, metadata):
    start = time.perf_counter()
    ids = list(data["docs"])
    passages = model.encode([document_text(data["docs"][id_]) for id_ in ids])
    pools = {
        lang: np.array([i for i, id_ in enumerate(ids) if data["docs"][id_]["lang"] == lang])
        for lang in ("ko", "en")
    }
    result = {
        "model": label,
        "metadata": metadata,
        "pools": {k: len(v) for k, v in pools.items()},
        "modes": {},
    }
    for mode in MODES:
        print(f"Evaluating {label} {mode}", flush=True)
        texts = [query_text(row, mode) for row in data["queries"]]
        vectors = model.encode(texts, query=True)
        scores = vectors @ passages.T
        details = []
        grouped = defaultdict(list)
        for request, text, similarities in zip(data["queries"], texts, scores):
            pool = pools[request["direction"].split("-")[1]]
            order = pool[np.argsort(-similarities[pool], kind="stable")]
            ranking = {ids[i]: j for j, i in enumerate(order, 1)}
            top = [dict(id=ids[i], score=float(similarities[i])) for i in order[:30]]
            row = dict(
                id=request["id"],
                direction=request["direction"],
                kind=request["kind"],
                status=request["status"],
                input=text,
                top=top,
                ranks={id_: ranking[id_] for id_ in request["positive"]},
                score_gap=float(similarities[order[0]] - similarities[order[1]]),
            )
            details.append(row)
            if request["status"] == "answerable":
                for key in ("all", row["direction"], f"{row['kind']}/{row['direction']}"):
                    grouped[key].append(row)
        summary = {key: metrics(rows) for key, rows in sorted(grouped.items())}
        result["modes"][mode] = summary
        write(run / f"{label}-{mode}-ranks.json", details)
    result["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    write(run / f"{label}.json", result)
    return result


def train(model, part, checkpoint, args):
    from safetensors.torch import save_file

    torch = model.torch
    model.model.requires_grad_(False)
    model.model.encoder.layer[-2:].requires_grad_(True)
    parameters = {name: p for name, p in model.model.named_parameters() if p.requires_grad}
    before = {name: p.detach().clone() for name, p in parameters.items()}
    # Disable dropout in every layer, including the frozen stack, while retaining autograd.
    model.model.eval()
    optimizer = torch.optim.AdamW(parameters.values(), lr=args.learning_rate)
    rng = random.Random(SEED)
    examples = part["queries"][:]
    docs = part["docs"]
    evidence = []
    checkpoint.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    with (checkpoint.parent / "train-steps.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(examples)
            for batch in split_batches(examples, args.batch_size):
                query_inputs = ["query: " + query_text(row, "context") for row in batch]
                positives = [rng.choice(row["positive"]) for row in batch]
                negatives = [rng.choice(row["negative"]) for row in batch]
                passage_inputs = [
                    "passage: " + document_text(docs[id_]) for id_ in positives + negatives
                ]
                q = model.forward(query_inputs, args.train_length)
                pos, neg = model.forward(passage_inputs, args.train_length).chunk(2)
                pos_cos = (q * pos).sum(-1)
                neg_cos = (q * neg).sum(-1)
                logits = torch.stack((pos_cos, neg_cos), dim=1) / args.temperature
                loss = torch.nn.functional.cross_entropy(
                    logits, torch.zeros(len(batch), dtype=torch.long)
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(parameters.values(), 1.0)
                optimizer.step()
                row = dict(
                    step=len(evidence) + 1,
                    epoch=epoch,
                    n=len(batch),
                    loss=float(loss.detach()),
                    gradient_norm=float(gradient),
                    train_pair_accuracy=float((pos_cos > neg_cos).float().mean()),
                    time_seconds=round(time.perf_counter() - start, 3),
                )
                evidence.append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if row["step"] % 10 == 0 or row["step"] == 1:
                    print(f"Training {row}", flush=True)
    assert len(evidence) == args.epochs * math.ceil(len(examples) / args.batch_size)
    assert all(
        math.isfinite(row["loss"]) and math.isfinite(row["gradient_norm"]) for row in evidence
    )
    changed_count = sum(
        int(torch.count_nonzero(p.detach() != before[name])) for name, p in parameters.items()
    )
    l2_change = math.sqrt(
        sum(float((p.detach() - before[name]).square().sum()) for name, p in parameters.items())
    )
    assert changed_count > 0 and l2_change > 0
    weights = checkpoint / "encoder-last-two.safetensors"
    save_file(
        {name: p.detach().contiguous() for name, p in parameters.items()},
        weights,
        metadata={
            "base_repo": "intfloat/multilingual-e5-small",
            "base_revision": E5,
            "seed": str(SEED),
        },
    )
    summary = dict(
        model="intfloat/multilingual-e5-small",
        revision=E5,
        base_sha256=sha256(BASE / "model.safetensors"),
        checkpoint_sha256=sha256(weights),
        seed=SEED,
        config={key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()},
        optimization_seconds=round(time.perf_counter() - start, 3),
        steps=len(evidence),
        samples_per_epoch=len(examples),
        trainable_parameters=sum(p.numel() for p in parameters.values()),
        changed_parameters=changed_count,
        l2_parameter_change=l2_change,
        epochs=[],
    )
    for epoch in range(1, args.epochs + 1):
        rows = [row for row in evidence if row["epoch"] == epoch]
        n = sum(row["n"] for row in rows)
        summary["epochs"].append(
            dict(
                epoch=epoch,
                n=n,
                mean_loss=sum(row["loss"] * row["n"] for row in rows) / n,
                pair_accuracy=sum(row["train_pair_accuracy"] * row["n"] for row in rows) / n,
            )
        )
    write(checkpoint / "training.json", summary)
    return summary


def apply_checkpoint(model, checkpoint):
    from safetensors.torch import load_file

    metadata = read(checkpoint / "training.json")
    weights = checkpoint / "encoder-last-two.safetensors"
    assert metadata["revision"] == E5 and sha256(weights) == metadata["checkpoint_sha256"]
    assert sha256(BASE / "model.safetensors") == metadata["base_sha256"]
    state = load_file(weights)
    expected = {
        key
        for key in model.model.state_dict()
        if key.startswith(("encoder.layer.10.", "encoder.layer.11."))
    }
    assert set(state) == expected
    incompatible = model.model.load_state_dict(state, strict=False)
    assert not incompatible.unexpected_keys and expected.isdisjoint(incompatible.missing_keys)
    return metadata


def run_experiment(args):
    import transformers

    run = Path(args.output) if args.output else RUN
    run.mkdir(parents=True, exist_ok=True)
    checkpoint = run / "checkpoint"
    if checkpoint.exists():
        raise FileExistsError(f"Preserve the completed checkpoint at {checkpoint} before rerunning")
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    data_dir = args.data_dir
    data = read(data_dir / "eval.json")
    model = E5Encoder(args.threads, args.eval_length)
    meta = dict(
        base="intfloat/multilingual-e5-small",
        revision=E5,
        torch=model.torch.__version__,
        transformers=transformers.__version__,
        device="cpu",
        max_length=args.eval_length,
        threads=args.threads,
        seed=SEED,
        eval_sha256=sha256(data_dir / "eval.json"),
        train_sha256=sha256(data_dir / "train.json"),
    )
    evaluate(model, data, run, "e5-base", meta)
    summary = train(model, read(data_dir / "train.json"), checkpoint, args)
    # Reload the serialized parameters for scoring, with explicit base/weight hash checks.
    apply_checkpoint(model, checkpoint)
    evaluate(
        model, data, run, "e5-tuned", dict(meta, checkpoint_sha256=summary["checkpoint_sha256"])
    )
    write(
        run / "execution.json",
        dict(
            started_utc=started,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            elapsed_seconds=round(time.perf_counter() - start, 3),
            argv=sys.argv,
            **meta,
        ),
    )


def run_gemma(args):
    run = Path(args.output) if args.output else RUN
    run.mkdir(parents=True, exist_ok=True)
    snapshot = (
        Path(args.snapshot)
        if args.snapshot
        else (
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / f"models--{GEMMA.replace('/', '--')}"
            / "snapshots"
            / GEMMA_REV
        )
    )
    start = time.perf_counter()
    with TemporaryDirectory(prefix="gemma-stage-", dir=run) as staging:
        model = GemmaEncoder(snapshot, args.threads, Path(staging))
        try:
            metadata = dict(
                revision=snapshot.name,
                model=GEMMA,
                onnxruntime=model.version,
                max_length=256,
                device="cpu",
                threads=args.threads,
                eval_sha256=sha256(args.data_dir / "eval.json"),
                files=model.files(),
                argv=sys.argv,
            )
            print("Loaded installed Gemma Q4 via worktree-local copies", flush=True)
            result = evaluate(model, read(args.data_dir / "eval.json"), run, "gemma-q4", metadata)
        finally:
            del model
    result["command_elapsed_seconds"] = round(time.perf_counter() - start, 3)
    write(run / "gemma-q4.json", result)


def verify_checkpoint(args):
    run = Path(args.output) if args.output else RUN
    expected = read(run / "e5-tuned.json")
    passed = run / "checkpoint"
    model = E5Encoder(args.threads, expected["metadata"]["max_length"])
    metadata = apply_checkpoint(model, passed)
    trial = run / "checkpoint-verification"
    trial.mkdir(exist_ok=True)
    start = time.perf_counter()
    data = args.data_dir / "eval.json"
    assert sha256(data) == expected["metadata"]["eval_sha256"], "evaluation inputs changed"
    actual = evaluate(model, read(data), trial, "e5-reloaded", expected["metadata"])
    assert actual["modes"] == expected["modes"]
    comparisons = {}
    for mode in MODES:
        got_rows = read(trial / f"e5-reloaded-{mode}-ranks.json")
        expected_rows = read(run / f"e5-tuned-{mode}-ranks.json")
        assert len(got_rows) == len(expected_rows)
        max_score_error = 0.0
        for got, want in zip(got_rows, expected_rows):
            assert got["id"] == want["id"] and got["ranks"] == want["ranks"]
            assert [x["id"] for x in got["top"]] == [x["id"] for x in want["top"]]
            for left, right in zip(got["top"], want["top"]):
                max_score_error = max(max_score_error, abs(left["score"] - right["score"]))
        comparisons[mode] = dict(queries=len(got_rows), max_score_error=max_score_error)
    result = dict(
        checkpoint_sha256=metadata["checkpoint_sha256"],
        compared=comparisons,
        elapsed_seconds=round(time.perf_counter() - start, 3),
        argv=sys.argv,
    )
    write(trial / "verification.json", result)
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    e5 = stages.add_parser("e5")
    e5.add_argument("--epochs", type=int, default=2)
    e5.add_argument("--batch-size", type=int, default=6)
    e5.add_argument("--learning-rate", type=float, default=3e-5)
    e5.add_argument("--temperature", type=float, default=0.07)
    e5.add_argument("--train-length", type=int, default=144)
    e5.add_argument("--eval-length", type=int, default=192)
    gemma = stages.add_parser("gemma")
    gemma.add_argument("--snapshot", help="Path to the existing model snapshot, opened read-only")
    verify = stages.add_parser("verify")
    for stage in (e5, gemma, verify):
        stage.add_argument("--threads", type=int, default=4)
        stage.add_argument("--output", help="Run directory, defaults to local/run-seed-1107")
        stage.add_argument("--data-dir", type=Path, default=LOCAL, help="prepared dataset directory")
    args = parser.parse_args()
    {"e5": run_experiment, "gemma": run_gemma, "verify": verify_checkpoint}[args.stage](args)


if __name__ == "__main__":
    main()
