"""An experimental context packer for already retrieved Turnbook results."""

from collections import Counter
from math import log1p
import re
import unicodedata

from turnbook.context_packet import build_context_pack

WINDOW_CHARS = 660
END_OF_UNIT = re.compile(r"\r?\n+|(?<=[.!?。！？])(?=[ \t]+)")
TOKEN = re.compile(r"[a-z0-9]+|[가-힣]+")
OMISSION = "[…]"
TURN_ID_LABEL = "\nTurn ID: "
STOP = frozenset((
    "a an and are as at be by can could did do for from had has have how i in is it me my "
    "of on or our said so than that the then there this to us was we were what when where "
    "which who why will with would you your remind tell remember "
    "그 그거 뭐 전에 예전에 저번 아까 그때 지난 우리 내가 네가 제가 뭘 어디 어떻게 "
    "했지 했었지 했던 거 그건 다시 이야기 알려줘 기억 말이야 라고 했었나"
).split())
CONTEXT_CUE = re.compile(
    r"\b(?:before|after|formerly|instead|replac\w+|correction|previously|until|since|"
    r"unless|except|not|never|wasn't|isn't|only)\b|"
    r"기존|이전|이후|정정|변경|수정|대신|원래|현재|처음|당시|부터|까지|"
    r"않[았는은게다]|아니|아닌|안\s|없[었는음다]|"
    r"\b\d{4}[-./]\d{1,2}[-./]\d{1,2}\b|\d{1,2}\s*월\s*\d{1,2}\s*일",
    re.I,
)


def features(text):
    """Exact tokens plus Hangul bigrams for common inflection and spacing changes."""
    tokens = set(TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())) - STOP
    literal = {token for token in tokens if len(token) > 1 or token.isdigit()}
    hangul_pairs = {
        "~" + token[i : i + 2]
        for token in literal if "가" <= token[0] <= "힣"
        for i in range(len(token) - 1)
    }
    return literal | hangul_pairs


def units(text):
    """Return complete sentence or line bounds without normalizing any source text."""
    start = 0
    for boundary in END_OF_UNIT.finditer(text):
        if text[start : boundary.start()].strip():
            yield start, boundary.start()
        start = boundary.end()
    if text[start:].strip():
        yield start, len(text)


def choose_window(text, weights, limit):
    if len(text) <= limit:
        return 0, len(text)
    spans = list(units(text))
    if not spans:
        return 0, len(text)
    hits = [features(text[start:end]) & weights.keys() for start, end in spans]
    anchors = []
    for i, (start, end) in enumerate(spans):
        nearby = set().union(*hits[max(0, i - 1) : i + 2])
        score = sum(weights[t] for t in sorted(hits[i]))
        score += 0.25 * sum(weights[t] for t in sorted(nearby - hits[i]))
        if end - start > limit:
            score *= limit / (end - start)
        anchors.append(score)
    center = max(range(len(spans)), key=anchors.__getitem__)

    # Preserve adjacent dates, negation, and revisions even when they extend a long sentence.
    left, right = max(0, center - 1), min(len(spans) - 1, center + 1)
    required_left = left if CONTEXT_CUE.search(text[slice(*spans[left])]) else center
    required_right = right if CONTEXT_CUE.search(text[slice(*spans[right])]) else center
    expanded_limit = max(limit, spans[required_right][1] - spans[required_left][0])
    options = []
    for first in range(max(0, center - 2), required_left + 1):
        for last in range(required_right, min(len(spans), center + 3)):
            start, end = spans[first][0], spans[last][1]
            if end - start <= expanded_limit:
                immediate = int(first < center) + int(last > center)
                overlap = set().union(*hits[first : last + 1])
                score = sum(weights[t] for t in sorted(overlap))
                options.append((immediate, score, last - first, -(end - start), -first, start, end))
    _, _, _, _, _, start, end = max(options)
    return start, end


def build_evidence_context(recalled, question, *, max_chars=30000):
    """Protect contiguous excerpts while retaining the product's order and source format."""
    if type(max_chars) is not int or not 256 <= max_chars <= 200000:
        raise ValueError("INVALID_CONTEXT_CHAR_BUDGET")
    turns = recalled.get("conversation_turns", [])
    question_terms = features(question)
    counts = Counter(term for turn in turns for term in features(turn["content"]) & question_terms)
    weights = {
        term: log1p(len(turns) / count) * (0.26 if term.startswith("~") else 1.0)
        for term, count in counts.items()
    }
    limit = min(WINDOW_CHARS, max(80, max_chars // 42))
    trimmed, spans = [], {}
    for turn in turns:
        raw = turn["content"]
        start, end = choose_window(raw, weights, limit)
        body = (OMISSION + "\n" if start else "") + raw[start:end]
        body += "\n" + OMISSION if end < len(raw) else ""
        spans[turn["turn_id"]] = (start, end, body != raw)
        # Some captured revisions share a path and ordinal. Keep the exact row discoverable.
        trimmed.append({**turn, "content": body + TURN_ID_LABEL + turn["turn_id"]})

    packet = build_context_pack({**recalled, "conversation_turns": trimmed}, max_chars=max_chars)
    total = packet["selected_items"] + packet["omitted_items"]
    if packet["items"]:
        tail = packet["items"][-1]
        if tail["source_kind"] == "CONVERSATION_TURN" and tail["truncated"]:
            # Do not send a partial sentence at the budget boundary. The formatter can still
            # fit any curated memories that follow the prefix of conversation turns.
            boundary = next(i for i, turn in enumerate(trimmed) if turn["turn_id"] == tail["id"])
            packet = build_context_pack(
                {**recalled, "conversation_turns": trimmed[:boundary]}, max_chars=max_chars,
            )
            packet["omitted_items"] = total - packet["selected_items"]
    for item in packet["items"]:
        if item["source_kind"] == "CONVERSATION_TURN":
            start, end, clipped = spans[item["id"]]
            item["excerpt"] = [start, end]
            item["truncated"] |= clipped
    return packet
