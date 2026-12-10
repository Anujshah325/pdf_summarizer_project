"""Split a multi-part question into standalone sub-questions ("query decomposition").

    "Find the number of Anuj and where he lives and what are his special quotes"
        -> What is ... number of Anuj            (single)
        -> where Anuj lives                      (single)
        -> what are Anuj's special quotes        (list)

Each part is then searched and answered on its own (see qa.answer_question), so evidence
spread over different pages is not squeezed into one top-k retrieval.

    gate      a cheap rule check decides whether the question might have several parts;
              ordinary questions never reach a model
    gemini    when available, one small JSON call writes the standalone sub-questions and
              resolves pronouns ("he" -> "Anuj")
    rules     offline fallback: cut at "and"/","/";"/"?" before a question word or request
              verb, copy the subject into parts that refer to it with a pronoun

A question that turns out to have one part is answered exactly as before.
"""
from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

from .llm import LLMError, LLMUsage

log = logging.getLogger(__name__)

MAX_PARTS = 4
SINGLE, LIST = "single", "list"

QUESTION_WORDS = r"what|where|when|who|whom|whose|which|why|how"
REQUEST_VERBS = r"list|give|tell|find|show|name|mention|describe|explain"
# "... and where ...", "..., what ...", "...; list ...", "... and also how ..."
BOUNDARY = re.compile(
    rf"(?:\s*[,;]\s*(?:and\s+|also\s+|plus\s+)?|\s+(?:and|also|plus|as well as)\s+(?:also\s+)?)"
    rf"(?=(?:{QUESTION_WORDS}|{REQUEST_VERBS}|is|are|was|were|does|do|did|has|have|had|can|could|"
    rf"his|her|hers|their|its)\b)",
    re.I,
)
LEAD_IN = re.compile(
    r"^(?:(?:please|kindly|hey|hi|ok|okay)[,\s]+)*"
    r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?(?:find|tell|give|show|get|let)?\s*(?:me\s+)?(?:out\s+)?"
    r"|i\s+(?:want|would\s+like|need)\s+to\s+know\s+"
    r"|please\s+(?:find|tell|give|show)\s+(?:me\s+)?(?:out\s+)?)",
    re.I,
)
LIST_WORDS = re.compile(
    r"\b(quotes|quotations|sayings|lines|examples|names|items|reasons|steps|points|ways|all|every|each|list|"
    r"what\s+are)\b",
    re.I,
)
QUOTE_WORDS = re.compile(r"\b(quotes?|quotations?|sayings?|said|says|words|lines)\b", re.I)
PRONOUNS = {"he": "", "she": "", "they": "", "him": "", "them": "",
            "his": "'s", "her": "'s", "hers": "'s", "their": "'s", "theirs": "'s"}
# Capitalized words that are not names (people type "WHere", "Out", "The Book" ...).
NOT_NAMES = set("""
a an the and or but of in on at to for from by with about into over under can could would will shall should
may might must do does did is are was were be been being has have had i you we he she they it me him her us them
my your our his its their what where when who whom whose which why how find tell give show get let out please
kindly list name mention describe explain number phone address email book document pdf page chapter also all
every each some any special quote quotes write written lives live hi hey ok okay
""".split())


@dataclass
class SubQuestion:
    text: str
    kind: str = SINGLE  # "single": one fact; "list": several items (quotes, names, steps ...)
    subject: str | None = None  # the person/thing the question is about, when known

    @property
    def wants_quotes(self) -> bool:
        return bool(QUOTE_WORDS.search(self.text))

    def to_dict(self) -> dict:
        return asdict(self)


def _clean(text: str) -> str:
    return " ".join(text.strip(" ,;.?!").split())


def kind_of(text: str) -> str:
    return LIST if LIST_WORDS.search(text) else SINGLE


def find_subject(text: str) -> str | None:
    """The first name-like word: capitalized somewhere, not a common word."""
    for match in re.finditer(r"[A-Za-z][A-Za-z'\-]*", text):
        word = match.group(0).removesuffix("'s")
        if any(c.isupper() for c in word) and word.lower() not in NOT_NAMES and len(word) > 1:
            return word
    return None


def resolve_pronouns(text: str, subject: str | None) -> str:
    """'where he lives' -> 'where Anuj lives'; 'his quotes' -> "Anuj's quotes"."""
    if not subject:
        return text

    def swap(match: re.Match) -> str:
        return subject + PRONOUNS[match.group(0).lower()]

    return re.sub(r"\b(?:" + "|".join(PRONOUNS) + r")\b", swap, text, flags=re.I)



def might_have_parts(question: str) -> bool:
    """Cheap gate: only these questions are worth decomposing."""
    if len([s for s in question.split("?") if s.strip()]) > 1:
        return True
    return bool(BOUNDARY.search(question))


# "the house of Priya and her grandmother": a pronoun right after "of <name>" joins one noun phrase.
JOINED_PHRASE = re.compile(r"\b(?:of|with|for|by|to|from|and)\s+\S+$", re.I)
POSSESSIVE_START = re.compile(r"(?:his|her|hers|their|its)\b", re.I)


def _split_sentence(sentence: str) -> list[str]:
    pieces, start = [], 0
    for match in BOUNDARY.finditer(sentence):
        before = sentence[start:match.start()]
        if POSSESSIVE_START.match(sentence, match.end()) and JOINED_PHRASE.search(before):
            continue
        pieces.append(before)
        start = match.end()
    pieces.append(sentence[start:])
    return pieces


def split_rules(question: str) -> list[SubQuestion]:
    """Offline splitter. Returns one part (the question itself) when it does not split cleanly."""
    question = _clean(question)
    subject = find_subject(LEAD_IN.sub("", question))
    pieces: list[str] = []
    for sentence in re.split(r"\?\s*", question):
        sentence = LEAD_IN.sub("", sentence.strip())
        if sentence:
            pieces.extend(p for p in _split_sentence(sentence) if p and p.strip())
    pieces = [_clean(p) for p in pieces]
    # Every part must ask about something: "Anuj and his wife's address" does not split.
    if len(pieces) < 2 or any(len(p.split()) < 2 for p in pieces):
        return [SubQuestion(question, kind_of(question), subject)]
    parts = [SubQuestion(_as_question(resolve_pronouns(p, subject), subject), kind_of(p), subject) for p in pieces]
    return _dedupe(parts)[:MAX_PARTS]


def _as_question(text: str, subject: str | None = None) -> str:
    """'the number of Anuj' -> "What is Anuj's number?"; real questions are kept."""
    if subject:  # the reader is far more confident on "Anuj's number" than on "the number of Anuj"
        of_subject = re.fullmatch(rf"(?:the\s+)?(.+?)\s+of\s+{re.escape(subject)}", text, re.I)
        if of_subject:
            text = f"{subject}'s {of_subject.group(1)}"
    if re.match(rf"(?:{QUESTION_WORDS}|{REQUEST_VERBS}|is|are|was|were|does|do|did|has|have|had|can|could)\b",
                text, re.I):
        return text[0].upper() + text[1:] + "?"
    plural = re.search(r"\b\w+s\b", text.split(" of ")[0]) and LIST_WORDS.search(text)
    return f"What {'are' if plural else 'is'} {text}?"


SPLIT_PROMPT = """Split the user's question about a document into the separate things it asks for.
- Return each thing as one short, standalone question that can be searched for on its own.
- Replace pronouns with who or what they refer to ("where he lives" -> "Where does Anuj live?").
- "kind" is "list" when the part asks for several items (quotes, names, examples, steps), else "single".
- If the question asks for only one thing, return exactly one part: the question itself.
- At most {max_parts} parts. Do not add anything the user did not ask for. Do not answer.

QUESTION: {question}
"""

SPLIT_SCHEMA = {
    "type": "object",
    "properties": {
        "parts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"question": {"type": "string"}, "kind": {"type": "string", "enum": [SINGLE, LIST]}},
                "required": ["question", "kind"],
            },
        }
    },
    "required": ["parts"],
}


def split_gemini(question: str, client, usage: LLMUsage | None = None) -> list[SubQuestion]:
    reply = client.generate(SPLIT_PROMPT.format(question=question, max_parts=MAX_PARTS), schema=SPLIT_SCHEMA,
                            usage=usage)
    subject = find_subject(LEAD_IN.sub("", question))
    parts = []
    for item in reply.data.get("parts") or []:
        text = " ".join(str(item.get("question") or "").split())
        if 3 <= len(text) <= 300:
            kind = item.get("kind") if item.get("kind") in (SINGLE, LIST) else kind_of(text)
            parts.append(SubQuestion(text, kind, subject))
    return _dedupe(parts)[:MAX_PARTS]


def _dedupe(parts: list[SubQuestion]) -> list[SubQuestion]:
    seen, kept = set(), []
    for part in parts:
        key = part.text.lower()
        if key not in seen:
            seen.add(key)
            kept.append(part)
    return kept


def decompose(question: str, client=None, usage: LLMUsage | None = None) -> list[SubQuestion]:
    """The parts of a question; a single-element list means "ask it as it is"."""
    if not might_have_parts(question):
        question = _clean(question) or question
        return [SubQuestion(question, kind_of(question), find_subject(question))]
    if client is not None:
        try:
            parts = split_gemini(question, client, usage)
            if parts:
                return parts if len(parts) > 1 else [SubQuestion(question, parts[0].kind, parts[0].subject)]
        except LLMError as exc:
            log.warning("Question decomposition failed, using the rule-based splitter: %s", exc)
    return split_rules(question)
