"""
Facts must come from a search, not from the model's memory (Phase 4, after the live voice test of 23 Dec 2026).

A 4B model does not know what it does not know. In one conversation it said "After searching, no results ..." three
times without searching, named Platini as the 1992 Ballon d'Or winner (own memory, no search), and Van Basten for 1996,
although the search text stopped right before the name. Asking the model nicely does not fix that, so code checks it:

  1. HoldGate      a question about a fact ("who won ...", "when did ...") or a request to look something up: if the
                   model starts to answer without a tool, nothing is said and the search is done after all.
  2. ClaimGate     any other question: "After searching ..." while nothing was searched -> stop, search after all.
  3. GroundedGate  after a search: a sentence with a name or number that is NOT in the search text, the question or
                   the earlier conversation is not said. Nothing left to say -> UNSURE.

Numbers in words are checked too: "twenty-nine thousand three hundred and eleven feet" for 29,031.7 (first test run).
What it cannot see: a wrong choice between names or numbers that are both in the text.
agent.run_turn() uses the gates; this file knows nothing about the brain, the terminal or the voice.
"""

import re
import unicodedata

from jarvis.tools.research import keywords

UNSURE = "The search results don't say that clearly, sir, and I'd rather not guess."
NOT_SEARCHED = "I haven't been able to look that up, sir."
HOLD_CHARS = 40            # a longer text before any tool call is an answer, not "Let me check."
CLAIM_WORDS = 5            # this many words of a sentence are held back to see whether it claims a search

# ============================================================ 1. Which questions need a search
_LEAD = re.compile(r"^\W*(?:(?:and|so|ok|okay|well|then|but|please|hey|jarvis|sir|\w+(?=,))\W+)*"
                   r"(?:in (?:the year )?\d{4},?\s+)?"
                   r"(?:(?:can|could|would|will) you (?:please )?(?:tell me|look up|find out)\s*|do you know\s+|"
                   r"(?:please )?tell me\s+(?=who|when|where|which|what|how|in ))?", re.IGNORECASE)
_FACT = re.compile(r"^(?:who(?:'s|se|m)?\b|when (?:did|was|were|is|does)\b|where (?:did|was|were|is|are|does)\b|which\b"
                   r"|(?:when|where)\b.*\b(?:is|was|were|born|died|founded|built)\b"
                   r"|what(?:'s| is| has|) (?:happened|happening|the latest)\b"      # news: the model refuses it
                   r"|how (?:many|old|tall|high|long|big|far|deep|heavy|fast|large)\b"
                   r"|(?:in |on )?(?:what|which) (?:year|date|day|month|century|country|city|club|team|company)\b"
                   r"|what(?:'s| is| was| are| were) the (?:capital|population|height|length|name|full name|real name|"
                   r"currency|score|result|record|age|birthday|date)\b)", re.IGNORECASE)
_SEARCH = re.compile(r"\blook(?:ing)? (?:(?:it|this|that|him|her|them) )?up\b|\blookup\b|\bgoogle\b"
                     r"|\bsearch (?:the (?:web|internet)|online|for|on)\b|\b(?:on|check) the (?:internet|web)\b",
                     re.IGNORECASE)
_SEARCH_WORDS = re.compile(r"^(?:(?:please|can you|could you|would you|look up|lookup|look (?:it|this|that) up|google|"
                           r"search (?:the (?:web|internet)|online)(?: for)?|search for)\b[\s,:.]*)+", re.IGNORECASE)
# About sir, about Jarvis, or for one of the other tools: never forced to the internet
_PERSONAL = re.compile(r"\b(?:i|i'm|i've|my|me|mine|our|us|we|you|your|yours)\b", re.IGNORECASE)
_OTHER_TOOL = re.compile(r"\b(?:stocks?|watchlist|portfolio|weather|temperature|volume|battery|songs?|playing|music|"
                         r"agenda|calendar|appointments?|meetings?|files?|folders?|documents?|apps?|percent)\b"
                         r"|\b(?:day|date|year|time) is it\b|\bdays (?:until|till|before|since)\b", re.IGNORECASE)
_REFERS_BACK = re.compile(r"\b(?:it|its|that|this|those|these|he|she|they|him|his|her|them|their|there|one|then)\b",
                          re.IGNORECASE)


def core_question(question: str) -> str:
    """'And can you tell me who won it?' -> 'who won it?'"""
    return _LEAD.sub("", question.replace("\u2019", "'").strip(), count=1)


def needs_search(question: str, memory: str = "") -> bool:
    """A fact from the world, or a request to look something up. Not when sir's own memory mentions the subject."""
    question = question.replace("\u2019", "'")
    core = core_question(question)
    asked = bool(_SEARCH.search(question))
    if not asked and not _FACT.search(core):
        return False
    if _PERSONAL.search(core) or _OTHER_TOOL.search(core):
        return False
    known = " ".join(line[2:] for line in memory.splitlines() if line.startswith("- "))
    return not (keywords(core) & keywords(known))


def search_query(question: str, earlier: list[str]) -> str | None:
    """What to search for. A question that leans on the previous one ("and in 1998?") gets that one in front."""
    core = _SEARCH_WORDS.sub("", core_question(question)).strip(" ,.")
    follows = question.strip().lower().startswith("and ") or bool(_REFERS_BACK.search(core)) or len(keywords(core)) < 2
    if follows and earlier:
        before = _SEARCH_WORDS.sub("", core_question(earlier[-1])).strip(" ,.")
        core = f"{before} {core}".strip()
    return core[:300] if keywords(core) else None


# ============================================================ 2. Is it in the text?
_SAME = [{"france", "french"}, {"netherlands", "dutch", "holland"}, {"spain", "spanish"}, {"switzerland", "swiss"},
         {"britain", "british", "england", "english", "kingdom", "uk"}, {"denmark", "danish"}, {"greece", "greek"},
         {"poland", "polish"}, {"wales", "welsh"}, {"ireland", "irish"}, {"finland", "finnish"},
         {"america", "american", "states", "united", "us", "usa"}]
_SHORT = {"jan": "january", "feb": "february", "mar": "march", "apr": "april", "jun": "june", "jul": "july",
          "aug": "august", "sep": "september", "sept": "september", "oct": "october", "nov": "november",
          "dec": "december"}
_NO_NAME = {"sir", "jarvis", "wikipedia", "internet", "web", "searxng", "google", "mister"}
_WORD = re.compile(r"[^\W\d_]+")
_NUMBER = re.compile(r"\d+(?:[.,\u202f\u00a0]\d+)*")


def fold(text: str) -> str:
    """'Márquez' -> 'marquez'."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()


def _words(text: str) -> set[str]:
    words = set(_WORD.findall(fold(text)))
    words |= {_SHORT[word] for word in words if word in _SHORT}
    for group in _SAME:
        if group & words:
            words |= group
    return words


def _in(word: str, words: set[str]) -> bool:
    """The same word, or the same first 4 letters ('Belgian' / 'Belgium')."""
    return word in words or (len(word) >= 4 and any(len(w) >= 4 and w[:4] == word[:4] for w in words))


_ONES = {word: value for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen".split())}
_TENS = {word: value * 10 for value, word in enumerate(
    "twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_SCALES = {"hundred": 100, "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9}
_ANY = "(?:" + "|".join([*_ONES, *_TENS, *_SCALES]) + ")"
_SPOKEN = re.compile(rf"\b{_ANY}(?:(?:-|\s+(?:and\s+|point\s+)?){_ANY})*\b(?!-)", re.IGNORECASE)


def spoken_value(text: str) -> float:
    """'eight thousand eight hundred and forty-eight point eight six' -> 8848.86; 'nineteen eighty-nine' -> 1989."""
    whole, _, decimals = text.lower().partition(" point ")
    words = [word for word in re.split(r"[\s-]+", whole) if word != "and"]
    if not any(word in _SCALES for word in words) and len(words) in (2, 3):       # a year: nineteen | eighty-nine
        first = _ONES.get(words[0], 0) if words[0] in _ONES else _TENS[words[0]]
        rest = sum(_ONES.get(word, _TENS.get(word, 0)) for word in words[1:])
        if first in range(11, 21) and rest >= 10:
            return float(first * 100 + rest)
    total = part = 0
    for word in words:
        if word == "hundred":
            part = max(part, 1) * 100
        elif word in _SCALES:
            total, part = total + max(part, 1) * _SCALES[word], 0
        else:
            part += _ONES.get(word, _TENS.get(word, 0))
    value = float(total + part)
    if decimals:
        value = float(f"{int(value)}." + "".join(str(_ONES.get(word, 0)) for word in re.split(r"[\s-]+", decimals)))
    return value


def _numbers(text: str) -> list[tuple[int, str, float]]:
    """(position, as written, value) of every number, in digits or in words."""
    found = [(m.start(), m.group(), _value(m.group())) for m in _NUMBER.finditer(text)]
    found += [(m.start(), m.group(), spoken_value(m.group())) for m in _SPOKEN.finditer(text)
              if m.group().lower() not in _SCALES]                        # "hundreds of", "a thousand"
    return found


def _same_number(value: float, source: float) -> bool:
    """Equal, or the source rounded ('about 29,000' for 29,031.7). A year must be exact."""
    if value == source or value == int(source):
        return True
    if 1000 <= value <= 2100 and value == int(value):
        return False
    digits = len(f"{value:.10f}".rstrip("0").rstrip(".").replace(".", "").strip("0")) or 1
    return source > 0 and float(f"{source:.{digits}g}") == value


def _names(sentence: str) -> list[str]:
    """Words with a capital, except a lone first word (every sentence starts with a capital)."""
    found = [m for m in _WORD.finditer(sentence) if m.group()[0].isupper()]
    first = _WORD.search(sentence)
    names = []
    for match in found:
        word = match.group()
        if len(word) < 3 or (word.isupper() and len(word) <= 5) or word.lower() in _NO_NAME:
            continue                                      # initials, CEO, NATO, sir
        after = sentence[match.end():].lstrip()
        if first is not None and match.start() == first.start() and not after[:1].isupper() \
                and not after.lower().startswith(", sir"):
            continue
        names.append(word)
    return names


def _value(number: str) -> float:
    number = re.sub(r"[,\u202f\u00a0](?=\d{3}(?!\d))", "", number)      # 8,848.86 -> 8848.86
    try:
        return float(number.replace(",", "."))
    except ValueError:                                                 # 23.12.2026
        return -1.0


def not_in_text(sentence: str, source: str) -> list[str]:
    """The names and numbers (from 10) of a sentence that the source does not have."""
    words = _words(source)
    missing = [name for name in _names(sentence) if not _in(fold(name), words)]
    values = [value for _, _, value in _numbers(source)]
    return missing + [written for _, written, value in _numbers(sentence)
                      if value >= 10 and not any(_same_number(value, v) for v in values)]


def without_second_number(sentence: str, source: str) -> str:
    """'8,848 metres, or <wrong number> feet, sir.' -> '8,848 metres, sir.' ('' when that does not make it right)."""
    match = re.search(r",? (?:or|which is|that is)(?: about| around)? ", sentence)
    if match is None:
        return ""
    end = ", sir." if re.search(r"\bsir\W*$", sentence) else "."
    short = sentence[:match.start()] + end + re.search(r"\s*$", sentence).group()
    has_number = any(value >= 10 for _, _, value in _numbers(short))
    return short if has_number and not not_in_text(short, source) else ""


# ============================================================ 3. The gates between the model and sir
_END = re.compile(r"(?<!\bDr)(?<!\bMr)(?<!\bSt)(?<!\bvs)(?<!\b[A-Z])[.!?][\"')\u201d]*\s+")
_CLAIM = re.compile(r"^\W*(?:after (?:searching|looking|checking|a (?:quick )?search)"
                    r"|(?:i have|i've|i)(?: just| also)? (?:searched|looked (?:it|this|that) up|looked up|googled)"
                    r"|(?:my|the|a) (?:web |internet |online )?search "
                    r"(?:results?|shows?|showed|found|returned|turned|has)"
                    r"|the results (?:mention|show|do|refer|indicate|suggest)|no (?:search )?results\b"
                    r"|(?:according to|based on|from) (?:my|the) (?:web |internet |online )?(?:search|results))",
                    re.IGNORECASE)


class PassGate:
    """Everything goes straight through (no research tool: the older tests, plain chat)."""

    def __init__(self):
        self.said = ""             # everything that was let through
        self.stop = None           # why the answer was stopped: "not searched", "not in the text"
        self.missing: list[str] = []

    def feed(self, piece: str) -> str:
        self.said += piece
        return piece

    def finish(self, tool_calls: bool) -> str:
        return ""

    @property
    def changed(self) -> bool:
        return self.stop is not None


class HoldGate(PassGate):
    """Says nothing until it is clear that the model calls a tool ("Let me check." may then still be said)."""

    def __init__(self):
        super().__init__()
        self._held = ""

    def feed(self, piece: str) -> str:
        self._held += piece
        if len(self._held.strip()) > HOLD_CHARS:
            self.stop = "not searched"
        return ""

    def finish(self, tool_calls: bool) -> str:
        if not tool_calls:
            self.stop = "not searched"
            return ""
        self.said += self._held
        return self._held


class ClaimGate(PassGate):
    """Holds back only the first words of each sentence, to catch a search that never happened."""

    def __init__(self):
        super().__init__()
        self._start = ""           # the held first words of the current sentence
        self._open = False         # True: this sentence was checked, let the rest through
        self._tail = ""            # the end of what was let through, to notice the next sentence

    def feed(self, piece: str) -> str:
        out = ""
        for part in re.findall(r"\S+\s*|\s+", piece):
            if self.stop:
                break
            out += self._word(part)
        self.said += out
        return out

    def _word(self, part: str) -> str:
        if self._open:
            self._tail = (self._tail + part)[-30:]
            if part[-1:].isspace() and _END.search(self._tail):
                self._open, self._tail = False, ""
            return part
        self._start += part
        return self._check(len(self._start.split()) >= CLAIM_WORDS and self._start[-1:].isspace())

    def _check(self, enough: bool) -> str:
        if _CLAIM.search(self._start):
            self.stop, self._start = "not searched", ""
            return ""
        ended = bool(_END.search(self._start)) and self._start[-1:].isspace()
        if not enough and not ended:
            return ""
        out, self._start = self._start, ""
        self._open, self._tail = not ended, ""
        return out

    def finish(self, tool_calls: bool) -> str:
        out = "" if self.stop else self._check(True)
        self.said += out
        return out


class GroundedGate(PassGate):
    """After a search: whole sentences, and only those whose names and numbers are in the text."""

    def __init__(self, source: str):
        super().__init__()
        self.source = source
        self._held = ""

    def feed(self, piece: str) -> str:
        if self.stop:
            return ""
        self._held += piece
        out = ""
        while not self.stop and (end := _END.search(self._held)):
            sentence, self._held = self._held[:end.end()], self._held[end.end():]
            out += self._judge(sentence)
        self.said += out
        return out

    def _judge(self, sentence: str) -> str:
        self.missing = not_in_text(sentence, self.source)
        if not self.missing:
            return sentence
        self.stop = "not in the text"               # the rest leans on this sentence: say nothing more
        if short := without_second_number(sentence, self.source):
            return short
        return "" if self.said.strip() else UNSURE

    def finish(self, tool_calls: bool) -> str:
        out = "" if self.stop or not self._held.strip() else self._judge(self._held)
        self._held = ""
        self.said += out
        return out
