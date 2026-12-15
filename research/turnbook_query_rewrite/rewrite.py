"""Resolve a marked referent in the immediately preceding message, entirely on-device."""

from __future__ import annotations

from dataclasses import dataclass
import re

CONTEXT_CHARS = 1200
MARKED = re.compile(
    r'`([^`\r\n]{2,64})`|"([^"\r\n]{2,64})"|“([^”\r\n]{2,64})”|「([^」\r\n]{2,64})」'
)
TECHNICAL = re.compile(
    r"(?<![\w/])(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]{1,24}|[A-Z][A-Z0-9]{1,11}"
    r"|[A-Za-z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+)(?![\w/])"
)
KOREAN_REF = re.compile(
    r"(?<![가-힣\w])(?P<base>그거|이거|저거|그쪽|그게|이게|그건|이건|그걸|이걸|"
    r"그\s+(?:방법|설정|방식|옵션|기능|항목|파일|프로젝트|모델|경로))"
    r"(?P<suffix>에서|으로|이랑|한테|부터|까지|만|도|랑|의|로|은|는|을|를|이|가|에)?(?![가-힣\w])"
)
ENGLISH_REF = re.compile(
    r"\b(?:it|this one|that one|(?:this|that) (?:setting|option|approach|method|file|model|"
    r"feature|component|path|project)|(?:this|that)(?=\s*(?:\?|:|$)))\b",
    re.I,
)
POSITION = re.compile(
    r"(?<!\w)(전자|후자|첫\s*번째|두\s*번째|마지막(?:\s*것)?|"
    r"(?:the\s+)?(?:former|latter|first one|second one|last one))(?!\w)",
    re.I,
)
ELLIPSIS = re.compile(
    r"^(?:그래서\s*|그럼\s*|그러면\s*|그리고\s*|혹시\s*|and\s+|then\s+|so\s+)*"
    r"(?:왜|어떻게|언제|어디|뭐|무엇|기본값|결론|차이|결과|why|how|when|where|what|which)\b",
    re.I,
)
EXPLICIT_KOREAN_SUBJECT = re.compile(r"[가-힣]{2,}(?:에\s*대해|이란|란\s|의\s)")


@dataclass(frozen=True)
class Rewrite:
    query: str
    reason: str


def referents(prior: str) -> list[str]:
    """Prefer marked short names to technical tokens inferred from prose."""
    prose = prior[:CONTEXT_CHARS]
    marked = [
        " ".join(next(v for v in m.groups() if v is not None).split())
        for m in MARKED.finditer(prose)
    ]
    candidates = marked or TECHNICAL.findall(prose)
    names = {}
    for name in candidates:
        if (
            len(name.split()) <= 5
            and re.search(r"[A-Za-z가-힣]", name)
            and not re.search(r"[/\\@=<>]|\d{4,}", name)
        ):
            names.setdefault(name.casefold(), name)
    return list(names.values())


def resolve(question: str, prior: str) -> Rewrite:
    question = question.strip()
    position = POSITION.search(question)
    korean = KOREAN_REF.search(question)
    english = ENGLISH_REF.search(question)
    elliptical = bool(
        ELLIPSIS.match(question)
        and not referents(question)
        and not EXPLICIT_KOREAN_SUBJECT.search(question)
        and len(question.split()) <= 10
    )
    if not (position or korean or english or elliptical):
        return Rewrite(question, "standalone")

    names = referents(prior)
    if position:
        selector = position.group().lower()
        if re.search(r"former|latter|전자|후자", selector) and len(names) != 2:
            return Rewrite(question, "ambiguous")
        index = (
            1
            if re.search(r"second|latter|두|후자", selector)
            else (-1 if re.search(r"last|마지막", selector) else 0)
        )
        if len(names) >= 2:
            return Rewrite(POSITION.sub(lambda _: names[index], question, count=1), "ordered")
        return Rewrite(question, "insufficient")
    if not names:
        return Rewrite(question, "insufficient")
    if len(names) != 1:
        return Rewrite(question, "ambiguous")
    name = names[0]
    if name.casefold() in question.casefold():
        return Rewrite(question, "already_named")
    if korean:
        # Use a grammatical case when it is explicit. A bare deictic uses a topic marker.
        suffix = korean["suffix"] or {
            "그쪽": "에",
            "그걸": "을",
            "이걸": "을",
            "그게": "이",
            "이게": "이",
        }.get(korean["base"], "은")
        final = ord(name[-1]) - 0xAC00
        consonant = 0 <= final < 11172 and final % 28 != 0
        paired = {
            "은": ("는", "은"),
            "는": ("는", "은"),
            "이": ("가", "이"),
            "가": ("가", "이"),
            "을": ("를", "을"),
            "를": ("를", "을"),
            "로": ("로", "으로"),
            "으로": ("로", "으로"),
        }
        particle = paired.get(suffix, (suffix, suffix))[
            consonant and not (suffix in {"로", "으로"} and final % 28 == 8)
        ]
        return Rewrite(KOREAN_REF.sub(lambda _: name + particle, question, count=1), "deictic")
    if english:
        return Rewrite(ENGLISH_REF.sub(lambda _: name, question, count=1), "deictic")
    return Rewrite(f"{name} {question}", "ellipsis")


def context_query(question: str, prior: str) -> str:
    return f"{question}\n\n{prior[:CONTEXT_CHARS].strip()}".strip()


def retrieve(database, query, *, scopes, as_of, embedder, about_assistant):
    """Run the installed MCP context tool's ranking and packet stages on a local snapshot."""
    from turnbook.context_packet import build_context_pack
    from turnbook.mcp_server import CONTEXT_CHARS, CONTEXT_LIMIT, gather

    recalled = gather(
        database,
        query,
        scopes=scopes,
        as_of=as_of,
        limit=CONTEXT_LIMIT,
        embedder=embedder,
        about_assistant=about_assistant,
        share=False,
    )
    return recalled["conversation_turns"], build_context_pack(recalled, max_chars=CONTEXT_CHARS)
