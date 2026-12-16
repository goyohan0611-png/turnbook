"""Deterministic, rebuildable librarian exchange units; no generative model.

Metadata comes only from explicit session/turn fields and literal Did: lines. An
assistant message without a preceding user is not silently attached to another
exchange. Context links span sessions within one history, never other histories.
Prepared text is question independent; pair truncation includes four XLM-R tokens.
Use build_prepared_units(history, history_id, tokenizer) for the complete reference output.
"""
from __future__ import annotations

import hashlib
import json
import re

VERSION = "exchange-v1"
FILE = re.compile(r"(?<!\w)(?:[A-Za-z]:[/\\]|/)?(?:[\w.@-]+[/\\])*[\w.@-]+\.(?:rs|py|tsx?|jsx?|json|toml|md|sql|ya?ml|css|html|sh|cpp|h)(?!\w)")
CHANGED = re.compile(r"\b(?:edit(?:ed)?|modif(?:y|ied)|add(?:ed)?|creat(?:e|ed)|chang(?:e|ed)|"
                     r"delet(?:e|ed)|renam(?:e|ed)|updat(?:e|ed)|fix(?:ed)?|patch(?:ed)?)\b|"
                     r"수정|추가|생성|변경|삭제", re.I)


def build_units(history, history_id):
    units, references = [], {}
    for s, session in enumerate(history["sessions"]):
        turns = session["turns"]
        t = 0
        while t < len(turns):
            user = turns[t]
            if user["role"] != "user":
                t += 1
                continue
            refs = [[s, t]]
            assistant = {}
            if t + 1 < len(turns) and turns[t + 1]["role"] == "assistant":
                assistant = turns[t + 1]
                refs.append([s, t + 1])
            uid = f"{history_id}:s{s}:u{t}"
            did = [line.strip() for line in assistant.get("text", "").splitlines()
                   if line.strip().startswith("Did:")]
            files = sorted(set(session.get("files_changed", []) + user.get("files_changed", [])
                               + assistant.get("files_changed", [])
                               + [m.group(0) for line in did if CHANGED.search(line)
                                  for m in FILE.finditer(line)]))
            header = {"date": session["date"],
                      "app": user.get("app", session.get("app", history.get("app", "unknown"))),
                      "project_folder": user.get("project_folder", session.get("project_folder",
                                                history.get("project_folder", "unknown"))),
                      "files_changed": files, "did": did}
            lines = [f"Date: {header['date']}", f"App: {header['app']}",
                     f"Project: {header['project_folder']}"]
            if files:
                lines.append("Files: " + ", ".join(files))
            lines.extend(did)
            unit = {"id": uid, "history": history_id, "refs": refs, "header": header,
                    "header_text": "\n".join(lines), "user": user["text"],
                    "assistant": assistant.get("text", ""), "previous_id": None, "next_id": None,
                    "version": VERSION}
            unit["text"] = unit["header_text"] + "\nUser: " + unit["user"] + "\nAssistant: " + unit["assistant"]
            unit["source_sha256"] = hashlib.sha256(json.dumps(unit, sort_keys=True,
                                         ensure_ascii=False).encode()).hexdigest()
            units.append(unit)
            for ref in refs:
                references[tuple(ref)] = uid
            t += len(refs)
    for i, unit in enumerate(units):
        unit["previous_id"] = units[i - 1]["id"] if i else None
        unit["next_id"] = units[i + 1]["id"] if i + 1 < len(units) else None
    return units, references


def clip(text, tokenizer, budget):
    """Character-prefix clipping measured by the actual tokenizer, with no decode drift."""
    if len(tokenizer.pieces(text)) <= budget:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(tokenizer.pieces(text[:mid])) <= budget:
            lo = mid
        else:
            hi = mid - 1
    result = text[:lo]
    while len(tokenizer.pieces(result)) > budget:
        result = result[:-1]
    return result


def prepare(unit, tokenizer, budget=96):
    # Give both speakers space: a long user request cannot erase the assistant's work.
    header = clip(unit["header_text"], tokenizer, max(10, min(20, budget // 5)))
    available = max(0, budget - len(tokenizer.pieces(header + "\nUser: \nAssistant: ")))
    user_budget = min(len(tokenizer.pieces(unit["user"])), available // 2)
    assistant_budget = min(len(tokenizer.pieces(unit["assistant"])), available - user_budget)
    user_budget = min(len(tokenizer.pieces(unit["user"])), available - assistant_budget)
    while True:
        text = header + "\nUser: " + clip(unit["user"], tokenizer, user_budget)
        text += "\nAssistant: " + clip(unit["assistant"], tokenizer, assistant_budget)
        if len(tokenizer.pieces(text)) <= budget:
            return text
        if user_budget > assistant_budget:
            user_budget -= 1
        elif assistant_budget:
            assistant_budget -= 1
        else:
            return clip(text, tokenizer, budget)


def prepared_pair(first, second, tokenizer, maximum=128):
    """Stable text pair with actual pair tokens <=128, including special tokens."""
    first, second = str(first), str(second)
    budget = maximum - 4
    a, b = len(tokenizer.pieces(first)), len(tokenizer.pieces(second))
    while a + b > budget:
        if a > b:
            a -= 1
        else:
            b -= 1
    return clip(first, tokenizer, a), clip(second, tokenizer, b)


def build_prepared_units(history, history_id, tokenizer):
    """Build metadata, exchange links, and both ready-to-score text variants in one call."""
    units, references = build_units(history, history_id)
    for unit in units:
        unit["prepared_text"] = prepare(unit, tokenizer, budget=96)
        unit["prepared_save_text"] = prepare(unit, tokenizer, budget=62)
    return units, references
