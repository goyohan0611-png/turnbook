"""Reuse only byte-identical Codex prompts with the same model and CLI settings.

The cache changes evaluation cost, never candidates, training, model selection or labels.
It is deliberately single-writer: every research stage runs sequentially.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import librarian_gap_eval as common

ROOT = common.HERE / "runs/librarian-round3"


def reader_prompt(date, question, context):
    return (common.answer_prompt() + '\n\nReply with one JSON object {"answer":"...",'
            '"abstained":true|false} and nothing else. Do not call tools.\n\n'
            + json.dumps({"question_date": date, "question": question,
                          "evidence_passages": context}, ensure_ascii=False))


def key(prompt, model):
    payload = {"prompt": prompt, "model": model, "reasoning_effort": "low",
               "ephemeral": True, "ignore_user_config": True, "schema": 1}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True)
                          .encode("utf-8")).hexdigest()


class ExactCache:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.path = self.root / "exact-call-cache.jsonl"
        self.entries = {r["key"]: r for r in common.read_jsonl(self.path)}
        self.underlying = common.call_codex

    def add(self, prompt, model, reply, source):
        digest = key(prompt, model)
        if digest not in self.entries:
            entry = {"key": digest, "model": model, "reply": reply, "source": source}
            common.append(self.path, entry)
            self.entries[digest] = entry

    def seed_longmemeval(self, directory):
        """Recover exact input from stored packets/answers, not a semantic similarity."""
        from official_judge_v073 import get_anscheck_prompt
        directory = Path(directory)
        answers = {(a["question_id"], a["arm"]): a for a in
                   common.read_jsonl(directory / "answers.jsonl")}
        judged = {(a["question_id"], a["arm"]): a for a in
                  common.read_jsonl(directory / "judged.jsonl")}
        for packet_path in (directory / "packets").glob("*.json"):
            record = json.loads(packet_path.read_text(encoding="utf-8"))
            for arm, packet in record["packets"].items():
                pair = record["question_id"], arm
                if pair not in answers:
                    continue
                answer = answers[pair]
                source = {"directory": str(directory), "question_id": pair[0], "arm": arm}
                self.add(reader_prompt(record["question_date"], record["question"],
                                       packet["context"]), answer["model"],
                         json.dumps({"answer": answer["answer"],
                                     "abstained": answer.get("abstained")}, ensure_ascii=False), source)
                if pair in judged:
                    kind = record["type"] + ("_abs" if record["abstention"] else "")
                    prompt = get_anscheck_prompt(kind, record["question"], record["gold_answer"],
                                                 answer["answer"])
                    self.add(prompt, judged[pair]["model"],
                             "yes" if judged[pair]["label"] else "no", source)

    def call(self, prompt, model, out, role, qid, arm):
        digest = key(prompt, model)
        if digest in self.entries:
            hit = self.entries[digest]
            common.append(out / "cache-hits.jsonl", {"key": digest, "role": role,
                          "question_id": qid, "arm": arm, "source": hit["source"]})
            return hit["reply"]
        reply = self.underlying(prompt, model, out, role, qid, arm)
        self.add(prompt, model, reply, {"directory": str(out), "question_id": qid, "arm": arm})
        return reply
