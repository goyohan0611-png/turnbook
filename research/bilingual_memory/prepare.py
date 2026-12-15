"""Build fixed public-data train and evaluation files with article-level separation."""

from collections import Counter
from urllib.parse import quote
import argparse
import json
import random
import re

from sources import DATA, LOCAL, ROOT, sha256

SEED = 1107
CANARD_SIZE = {"eval": 24, "train": 40}
LANGS = ("ko", "en")
CANARD_REFERENT = re.compile(
    r"\b(he|she|it|they|his|her|its|their|them|there|that|this|those|then)\b", re.I
)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def clean(text):
    return " ".join(text.split())


def title_key(title):
    return " ".join(WORD.findall(title.casefold()))


def wiki_url(lang, title):
    return f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"


def doc(id_, lang, title, text, group, source, kind):
    return dict(
        id=id_, lang=lang, title=title, text=clean(text), group=group, source=source, kind=kind
    )


def query(
    id_,
    lang,
    target,
    question,
    history,
    context_type,
    group,
    positive=(),
    negative=(),
    reference=None,
    status="answerable",
):
    return dict(
        id=id_,
        direction=f"{lang}-{target}",
        question=question,
        history=history,
        kind=context_type,
        group=group,
        positive=list(positive),
        negative=list(negative),
        reference=reference,
        status=status,
    )


def miracl_edit(question, positives, lang):
    for item in sorted(positives, key=lambda row: len(row["title"]), reverse=True):
        name = re.sub(r"\s*\([^()]+\)$", "", item["title"]).strip()
        if len(name) < 2:
            continue
        pattern = rf"\b{re.escape(name)}\b" if lang == "en" else re.escape(name)
        match = re.search(pattern, question, re.I)
        if match:
            start, end = match.span()
            if lang == "ko":
                pronoun = "그거"
                if question[end : end + 1] in ("은", "이", "을", "과") or question[end:].startswith(
                    "으로"
                ):
                    alternations = {"은": "는", "이": "가", "을": "를", "과": "와", "으": ""}
                    question = question[:end] + alternations[question[end]] + question[end + 1 :]
                history = [f"아까 나온 ‘{name}’ 얘기를 좀 더 해 보자."]
            else:
                pronoun = "it"
                history = [f"Let's get back to ‘{name}’ for a second."]
            return clean(question[:start] + pronoun + question[end:]), history
    return question, []


def add_miracl(sample, data, heldout_titles):
    dropped = Counter()
    eval_docs = {
        (row["lang"], item["docid"].split("#")[0])
        for row in sample
        if row["split"] == "dev"
        for label in ("positives", "negatives")
        for item in row[label]
    }
    heldout_titles.update(
        title_key(item["title"])
        for row in sample
        if row["split"] == "dev"
        for label in ("positives", "negatives")
        for item in row[label]
    )
    eval_questions = {title_key(row["query"]) for row in sample if row["split"] == "dev"}
    for row in sample:
        split = "eval" if row["split"] == "dev" else "train"
        lang = row["lang"]
        if split == "train" and (
            title_key(row["query"]) in eval_questions
            or any(
                (lang, p["docid"].split("#")[0]) in eval_docs
                or title_key(p["title"]) in heldout_titles
                for p in row["positives"]
            )
        ):
            dropped[f"{split}-{lang}-heldout_positive"] += 1
            continue
        negatives = [
            item
            for item in row["negatives"]
            if split == "eval"
            or (
                (lang, item["docid"].split("#")[0]) not in eval_docs
                and title_key(item["title"]) not in heldout_titles
            )
        ]
        if not row["positives"] or not negatives:
            dropped[f"{split}-{lang}-missing_judgments"] += 1
            continue
        id_ = f"miracl:{lang}:{row['query_id']}"
        question, history = miracl_edit(row["query"], row["positives"], lang)
        doc_ids = []
        for collection in (row["positives"], negatives):
            ids = []
            for item in collection:
                document_id = f"miracl:{lang}:{item['docid']}"
                group = f"wiki:{lang}:{title_key(item['title'])}"
                data[split]["docs"][document_id] = doc(
                    document_id,
                    lang,
                    item["title"],
                    item["text"],
                    group,
                    wiki_url(lang, item["title"]),
                    "miracl",
                )
                ids.append(document_id)
            doc_ids.append(ids)
        kind = "miracl_ellipsis" if history else "miracl_standalone"
        data[split]["queries"].append(
            query(id_, lang, lang, question, history, kind, id_, *doc_ids, reference=row["query"])
        )
    return dict(dropped)


def canard_rows(split, rng, heldout_titles, mission_titles):
    source_split = "test" if split == "eval" else "train"
    items = read(DATA / f"canard-{source_split}.json")
    quac = read(DATA / f"quac-{source_split}.json")["data"]
    dialogs = {
        paragraph["id"]: (article, paragraph)
        for article in quac
        for paragraph in article["paragraphs"]
    }
    rng.shuffle(items)
    used_titles = set()
    selected = []
    for row in items:
        dialog = row["QuAC_dialog_id"]
        if (
            dialog not in dialogs
            or len(row["History"]) < 4
            or not CANARD_REFERENT.search(row["Question"])
        ):
            continue
        article, paragraph = dialogs[dialog]
        title = title_key(article["title"])
        if (
            title in used_titles
            or title in mission_titles
            or (split == "train" and title in heldout_titles)
        ):
            continue
        turn = int(row["Question_no"]) - 1
        qa = paragraph["qas"][turn]
        if title_key(row["Question"]) != title_key(qa["question"]):
            continue
        answer = qa["orig_answer"]
        if answer["text"] == "CANNOTANSWER" or not 0 <= answer["answer_start"] < 450:
            continue
        start = answer["answer_start"]
        text = paragraph["context"].removesuffix("CANNOTANSWER").rstrip()
        if (
            text[start : start + len(answer["text"])] != answer["text"]
            or start + len(answer["text"]) > 650
        ):
            continue
        if re.search(re.escape(article["title"]), row["Question"], re.I):
            continue
        candidate = doc(
            f"quac:{dialog}",
            "en",
            article["title"],
            text,
            f"wiki:en:{title}",
            wiki_url("en", article["title"]),
            "quac",
        )
        candidate.update(section=article["section_title"])
        history = [f"Article: {row['History'][0]}", *map(clean, row["History"][-2:])]
        req = query(
            f"canard:{dialog}:{turn}",
            "en",
            "en",
            clean(row["Question"]),
            history,
            "canard",
            dialog,
            [candidate["id"]],
            reference=clean(row["Rewrite"]),
        )
        req.update(answer_start=start, answer_end=start + len(answer["text"]))
        selected.append((req, candidate))
        used_titles.add(title)
        if len(selected) == CANARD_SIZE[split]:
            break
    if len(selected) != CANARD_SIZE[split]:
        raise RuntimeError(f"Only joined {len(selected)} CANARD {source_split} rows")
    return selected


def add_canard(data, evaluation, training):
    for split, rows in (("eval", evaluation), ("train", training)):
        for req, candidate in rows:
            data[split]["docs"][candidate["id"]] = candidate
        for req, candidate in rows:
            terms = set(WORD.findall((req["reference"] + " " + candidate["section"]).casefold()))
            candidates = [
                d
                for d in data[split]["docs"].values()
                if d["lang"] == "en" and d["group"] != candidate["group"]
            ]
            candidates.sort(
                key=lambda d: (-len(terms & set(WORD.findall(d["text"][:600].casefold()))), d["id"])
            )
            req["negative"] = [item["id"] for item in candidates[:4]]
            data[split]["queries"].append(req)


NASA_TRAIN_QUESTIONS = {
    "ko": ["근데 그건 왜 끝났어?", "그때 왜 더 못 했던 거야?", "그거 결국 무슨 일로 접었더라?"],
    "en": [
        "What made it stop in the end?",
        "Wait, why did they call it off?",
        "What happened that made it end?",
    ],
}
NASA_EVAL_QUESTION = {
    "ko": "아 그때 그거 왜 멈췄지?",
    "en": "Oh, why did that thing stop back then?",
}


def add_nasa(data, missions):
    by_id = {row["id"]: row for row in missions}
    for i, row in enumerate(missions):
        split, name = row["split"], row["id"]
        group = f"nasa:{name}"
        neighbor = by_id[row["near"]]
        assert neighbor["split"] == split
        for lang in LANGS:
            id_ = f"{group}:{lang}"
            data[split]["docs"][id_] = doc(
                id_,
                lang,
                row[lang],
                row[f"{lang}_evidence"],
                group,
                row["source"],
                "nasa_summary_ko_translation" if lang == "ko" else "nasa_summary_en",
            )
        for origin in LANGS:
            clue = row[f"{origin}_clue"]
            title = row[origin]
            near_title = neighbor[origin]
            if split == "train":
                prompts = [
                    ("nasa_synthetic_named", NASA_TRAIN_QUESTIONS[origin][i % 3]),
                    ("nasa_synthetic_clue", NASA_TRAIN_QUESTIONS[origin][(i + 1) % 3]),
                ]
            else:
                prompts = [
                    (kind, NASA_EVAL_QUESTION[origin])
                    for kind in ("nasa_synthetic_named", "nasa_synthetic_clue")
                ]
            for kind, question in prompts:
                if origin == "ko":
                    subject = (
                        f"‘{title}’ 말이야. {clue} 기억나?"
                        if kind.endswith("named")
                        else f"아니, {clue} 말한 거였어."
                    )
                    history = [f"아까는 ‘{near_title}’ 얘기했잖아.", subject]
                    reference = f"{title} 임무 종료 이유"
                else:
                    subject = (
                        f"I meant ‘{title}’, {clue}."
                        if kind.endswith("named")
                        else f"No, I meant {clue}."
                    )
                    history = [f"We were talking about ‘{near_title}’ earlier.", subject]
                    reference = f"Why did the {title} mission end?"
                for target in LANGS:
                    data[split]["queries"].append(
                        query(
                            f"{group}:{origin}-{target}:{kind}",
                            origin,
                            target,
                            question,
                            history,
                            kind,
                            group,
                            [f"{group}:{target}"],
                            [f"nasa:{row['near']}:{target}"],
                            reference,
                        )
                    )
    for origin in LANGS:
        if origin == "ko":
            ambiguous = "오늘 ‘인사이트’랑 ‘오퍼튜니티’ 둘 다 얘기했지."
            absent = ["얘기하던 주제가 바뀌었어.", "응, 지난달에 멈춘 그거 말이야."]
            missing = ["별을 보던 다른 탐사선 말이야.", "기록에 없는 가상 임무 ‘제피르-12’ 얘기야."]
        else:
            ambiguous = "We talked about both ‘InSight’ and ‘Opportunity’ today."
            absent = ["We switched topics.", "Right, the thing that stopped last month."]
            missing = [
                "I mean the other telescope.",
                "It's the fictional ‘Zephyr-12’ mission that isn't in these records.",
            ]
        for target in LANGS:
            for case, history, possible in (
                ("ambiguous", [ambiguous], ["insight", "opportunity"]),
                ("no_referent", absent, []),
                ("no_evidence", missing, []),
            ):
                group = f"diagnostic:{case}"
                ids = [f"nasa:{which}:{target}" for which in possible]
                data["eval"]["queries"].append(
                    query(
                        f"{group}:{origin}-{target}",
                        origin,
                        target,
                        NASA_EVAL_QUESTION[origin],
                        history,
                        "nasa_synthetic_diagnostic",
                        group,
                        ids,
                        status=case,
                    )
                )


def check_splits(data):
    train, evaluation = data["train"], data["eval"]
    for part in (train, evaluation):
        ids = set(part["docs"])
        assert len({row["id"] for row in part["queries"]}) == len(part["queries"])
        for row in part["queries"]:
            positive, negative = set(row["positive"]), set(row["negative"])
            assert not positive & negative and (positive | negative) <= ids, row["id"]
            if row["status"] == "answerable":
                assert positive and negative
            for item in positive | negative:
                assert part["docs"][item]["lang"] == row["direction"].split("-")[1]
    assert not train["docs"].keys() & evaluation["docs"].keys()
    assert not {d["group"] for d in train["docs"].values()} & {
        d["group"] for d in evaluation["docs"].values()
    }
    assert not {d["text"] for d in train["docs"].values()} & {
        d["text"] for d in evaluation["docs"].values()
    }
    assert not {q["group"] for q in train["queries"]} & {q["group"] for q in evaluation["queries"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", help="use only the included NASA fixtures")
    args = parser.parse_args()
    output = LOCAL / "synthetic" if args.synthetic else LOCAL
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    mission_path = ROOT / "nasa_examples.jsonl"
    missions = [json.loads(line) for line in mission_path.read_text(encoding="utf-8").splitlines()]
    mission_titles = {title_key(row[lang]) for row in missions for lang in LANGS}
    data = {split: dict(docs={}, queries=[]) for split in ("train", "eval")}
    dropped = []
    if not args.synthetic:
        canard_eval = canard_rows("eval", rng, set(), mission_titles)
        heldout_titles = {title_key(row["title"]) for _, row in canard_eval}
        heldout_titles.update(
            title_key(row[lang]) for row in missions if row["split"] == "eval" for lang in LANGS
        )
        dropped = add_miracl(read(LOCAL / "miracl-sample.json"), data, heldout_titles)
        canard_train = canard_rows("train", rng, heldout_titles, mission_titles)
        add_canard(data, canard_eval, canard_train)
    add_nasa(data, missions)
    check_splits(data)
    meta = dict(seed=SEED, nasa_sha256=sha256(mission_path), miracl_dropped=dropped, splits={})
    for split, part in data.items():
        part["docs"] = dict(sorted(part["docs"].items()))
        path = output / f"{split}.json"
        write(path, part)
        counts = Counter(f"{x['kind']}/{x['direction']}/{x['status']}" for x in part["queries"])
        docs = Counter(f"{x['kind']}/{x['lang']}" for x in part["docs"].values())
        meta["splits"][split] = dict(
            queries=sum(counts.values()),
            passages=sum(docs.values()),
            query_counts=dict(sorted(counts.items())),
            passage_counts=dict(sorted(docs.items())),
            sha256=sha256(path),
        )
    write(output / "dataset.json", meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
