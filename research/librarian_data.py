"""Synthetic training data for the librarian (docs/design/librarian.md). Never a user's memory.

Each Codex run (isolated: --ephemeral --ignore-user-config, read-only, no tools needed) writes
one invented person's history in one domain and language: dated sessions of chat turns, some with
the agent's work (files edited, commits, decisions), and questions over it, each naming the turns
that answer it and hard negatives (same topic, wrong turn). Kinds: direct, vague ("그때 하던 거"),
dated, changed value, across sessions, code/work, other language than the history.

    python research/librarian_data.py generate [--runs 60] [--jobs 3]
    python research/librarian_data.py pairs          # -> pairs.jsonl (query, text, label, ...)
Output: runs/librarian-data/raw/<n>.json, pairs.jsonl; split by run (train / dev / test).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import random
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
OUT = HERE / "runs/librarian-data"
DOMAINS = [
    "daily life (meals, errands, home)", "a software project: a web app with an AI agent's "
    "code changes, file names, commits and design decisions", "a small company's sales and "
    "customer support", "health and exercise", "travel planning", "family and pets",
    "study and exams", "personal finance and shopping", "a hardware or kiosk installation "
    "business", "a research project with experiments and results", "hobbies (music, games)",
    "moving house and renovation", "a mobile game in development (engine, bugs, releases)",
    "job search and career", "event planning (wedding, party)", "a data pipeline and its bugs",
]
LANGUAGES = ["Korean", "English", "Korean with English technical terms"]
HELD_OUT = {"a mobile game in development (engine, bugs, releases)",
            "event planning (wedding, party)"}           # test only, never trained on
PROMPT = """Invent one person's chat history with AI assistants, for training a memory search
model. Domain: {domain}. Language of the history: {language}. Make it realistic: casual phrasing,
typos sometimes, short replies like "ㅇㅋ"/"ok" too, details that change over time (a plan that
moves, a value updated), dates that matter, several threads interleaved.

Write {sessions} sessions, oldest first, each with a date (YYYY-MM-DD, spread over months) and
6-14 turns (role user or assistant; an assistant turn may start with "Did:" lines listing files it
edited, commands it ran or commits it made). Then write 24 questions the person might ask later,
each answered by specific turns:
- kinds (use each at least twice): direct, vague (no keywords, like "그때 하던 거 어떻게 됐지?" or
  "that thing we were fixing"), dated ("last month", "before the move"), changed (asks the current
  value of something that changed; the answer is the latest turn, the old value's turn is a hard
  negative), multi (needs 2-3 turns from different sessions), work (a file, a fix, a decision),
  crosslang (asked in the other language: English if the history is Korean, else Korean);
- answers: the [session, turn] pairs (0-based) whose text holds the answer;
- hard_negatives: 2-4 [session, turn] pairs on the same topic that do NOT answer it.

Reply with one JSON object only, no prose, no code fence:
{{"sessions": [{{"date": "...", "turns": [{{"role": "user", "text": "..."}}]}}],
  "questions": [{{"q": "...", "kind": "...", "answers": [[0, 3]], "hard_negatives": [[0, 5]]}}]}}"""


def spec(n):
    rng = random.Random(n)
    return {"domain": DOMAINS[n % len(DOMAINS)], "language": LANGUAGES[(n // len(DOMAINS))
                                                                       % len(LANGUAGES)],
            "sessions": rng.randint(6, 10)}


def generate(args):
    from state_layer_eval import codex
    raw = OUT / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = [n for n in range(args.runs) if not (raw / f"{n}.json").exists()]

    def work(n):
        try:
            reply = codex(PROMPT.format(**spec(n)), effort="medium")
            data = json.loads(re.search(r"\{.*\}", reply, re.S)[0])
            check(data)
        except Exception as error:
            print(n, "failed:", str(error)[:200], flush=True)
            return
        (raw / f"{n}.json").write_text(json.dumps({**spec(n), **data}, ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
        print(n, len(data["sessions"]), "sessions", len(data["questions"]), "questions",
              flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(work, todo))


def check(data):
    sessions = data["sessions"]
    for q in data["questions"]:
        for s, t in q["answers"] + q.get("hard_negatives", []):
            sessions[s]["turns"][t]["text"]          # every reference names a real turn
        if not q["answers"]:
            raise ValueError("a question without an answer")


AUDIT = """Check labels of a memory-search training set. For each question below: the turns marked
as answers must really hold its answer (for "changed" questions: the latest value), and no turn
marked as a hard negative may answer it. Reply with one JSON object only, no prose:
{"bad": [question numbers whose labels are wrong]}

"""


def audit(args):
    """A second reading of every history's labels (Codex, isolated); a question it finds wrong
    is left out of the pairs. runs/librarian-data/audit/<n>.json = {"bad": [...]}"""
    from state_layer_eval import codex
    folder = OUT / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted((OUT / "raw").glob("*.json"), key=lambda p: int(p.stem))
            if not (folder / p.name).exists()]

    def work(path):
        data = json.loads(path.read_text(encoding="utf-8"))
        turn = lambda ref: "[{}] {}: {}".format(                              # noqa: E731
            data["sessions"][ref[0]]["date"], data["sessions"][ref[0]]["turns"][ref[1]]["role"],
            data["sessions"][ref[0]]["turns"][ref[1]]["text"][:600])
        nl = chr(10)
        text = (nl + nl).join(
            f"#{i} ({q.get('kind')}) Q: {q['q']}{nl}ANSWERS:{nl}"
            + nl.join(turn(a) for a in q["answers"]) + f"{nl}HARD NEGATIVES:{nl}"
            + nl.join(turn(h) for h in q.get("hard_negatives", []))
            for i, q in enumerate(data["questions"]))
        try:
            reply = codex(AUDIT + text, effort="medium")
            bad = json.loads(re.search(r"\{.*\}", reply, re.S)[0])["bad"]
        except Exception as error:
            print(path.stem, "audit failed:", str(error)[:200], flush=True)
            return
        (folder / path.name).write_text(json.dumps({"bad": bad}), encoding="utf-8")
        print(path.stem, len(bad), "bad of", len(data["questions"]), flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(work, todo))


def pairs(args):
    """One row per (question, turn): the answers 1, the hard negatives and 6 random turns 0.
    Split by run, so a history is never in two splits: n % 10 == 0 test, == 1 dev. Whole domains
    are never trained on (HELD_OUT: does it work where it has seen nothing like it?)."""
    rows = []
    for path in sorted((OUT / "raw").glob("*.json"), key=lambda p: int(p.stem)):
        data, n = json.loads(path.read_text(encoding="utf-8")), int(path.stem)
        split = ("unseen" if data["domain"] in HELD_OUT else "test" if n % 10 == 0
                 else "dev" if n % 10 == 1 else "train")
        turns = {(s, t): f"[{session['date']}] {turn['role']}: {turn['text']}"
                 for s, session in enumerate(data["sessions"])
                 for t, turn in enumerate(session["turns"])}
        rng = random.Random(n)
        checked = OUT / "audit" / path.name
        bad = (set(json.loads(checked.read_text(encoding="utf-8"))["bad"])
               if checked.exists() else set())
        for i, q in enumerate(data["questions"]):
            if i in bad:
                continue                        # the audit found its labels wrong
            answers = {tuple(a) for a in q["answers"]}
            hard = {tuple(h) for h in q.get("hard_negatives", [])} - answers
            # 2 random turns: 6 tripled training time on a CPU for little (the hard ones teach)
            easy = rng.sample(sorted(set(turns) - answers - hard), min(2, len(turns)))
            for ref, label in [*((a, 1) for a in answers), *((h, 0) for h in hard),
                               *((e, 0) for e in easy)]:
                rows.append({"run": n, "split": split, "language": data["language"],
                             "kind": q.get("kind"), "qid": f"{n}-{i}", "query": q["q"],
                             "text": turns[ref], "label": label})
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                             for r in rows), encoding="utf-8")
    by = {}
    for r in rows:
        by.setdefault(r["split"], [0, 0])[r["label"]] += 1
    print({k: {"negatives": v[0], "positives": v[1]} for k, v in by.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["generate", "audit", "pairs"])
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--jobs", type=int, default=3)
    arguments = parser.parse_args()
    globals()[arguments.stage](arguments)
