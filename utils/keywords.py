"""Picks the names in on-screen text that are worth giving to the speech model.

The model spells listed names well, but every unrelated term in the list costs accuracy. So this aims for a short
list of words the model is likely to get wrong: people, products and other words that are not in the dictionary.
"""
from collections import defaultdict
from functools import lru_cache
from typing import Dict, Iterable, List, Set, Tuple

import NaturalLanguage as NL

from utils.screen_text import ScreenText

MAX_KEYWORDS = 20
MAX_WORD_LENGTH = 30
MAX_NAME_WORDS = 3
EDGE_PUNCTUATION = "()[]{}<>\"'`“”‘’.,:;!?…*_~|/\\-–—•·#@&+=$%^"
SENTENCE_END = (".", "!", "?", ":", "•", "|", "…")
SOURCE_WEIGHT = {"selected": 6.0, "near_cursor": 4.0, "title": 3.0, "window": 1.0}
PERSON, OTHER_NAME, RARE_WORD = 3.0, 2.0, 2.0
MIN_SCORE = 1.5  # weak guesses cost more accuracy than they win
# Interface and everyday words that the old macOS word list does not have.
NOT_NAMES = set("""app apps blog cc changelog checkbox dashboard dec dev docs download downloads dropdown email emails faq fwd
 homepage inbox info internet login logout metadata online popup signup sidebar spam timestamp todo toolbar tooltip ui
 unmute unread unsubscribe unstar upload uploads url username website wifi workspace workspaces jan feb mar apr jun jul
 aug sep sept oct nov mon tue tues wed thu thur thurs fri sat sun january february april june july august september
 october november december monday tuesday wednesday thursday friday saturday sunday""".split())
NAME_TAGS = {NL.NLTagPersonalName: PERSON, NL.NLTagOrganizationName: OTHER_NAME, NL.NLTagPlaceName: 1.0}


@lru_cache(maxsize=1)
def dictionary() -> Set[str]:
    with open("/usr/share/dict/words", encoding="utf-8") as f:
        return {line.strip() for line in f if line[:1].islower()}  # capitalised entries are names


def is_common(word: str) -> bool:
    """True for dictionary words and their usual endings. The macOS word list has no plurals or verb forms.

    Not cached: a cache would keep words from the screen after the recording.
    """
    word = word.lower()
    words = dictionary()
    if word in words or word in NOT_NAMES:
        return True
    for ending, replacements in (("ies", ("y",)), ("ied", ("y",)), ("es", ("", "e")), ("s", ("",)), ("ed", ("", "e")),
                                 ("ing", ("", "e")), ("er", ("", "e")), ("ly", ("",)), ("n't", ("",))):
        if word.endswith(ending):
            stem = word[: -len(ending)]
            if any(stem + r in words for r in replacements):
                return True
            if len(stem) > 3 and stem[-1] == stem[-2] and stem[:-1] in words:  # planned, running
                return True
    return False


@lru_cache(maxsize=1)
def first_names() -> Set[str]:
    with open("/usr/share/dict/propernames", encoding="utf-8") as f:
        return {line.strip().lower() for line in f}


def _trim(words: List[str]) -> List[str]:
    """Drop ordinary words around a name: "Ask Anneliese" -> "Anneliese". Keeps first names: "Mark Webb"."""
    while words and is_common(words[0]) and words[0].lower() not in first_names():
        words = words[1:]
    while words and is_common(words[-1]):
        words = words[:-1]
    return words


def _clean(token: str) -> str:
    word = token.strip(EDGE_PUNCTUATION)
    for suffix in ("'s", "’s"):
        word = word.removesuffix(suffix)
    return word


def _usable(word: str) -> bool:
    if not 2 < len(word) <= MAX_WORD_LENGTH or not word[0].isalpha():
        return False
    # Links, addresses, paths, code names with underscores, and ids: the model cannot turn speech into these.
    if any(c in word for c in "/\\@_=<>(){}[]|:,;"):
        return False
    return sum(c.isdigit() for c in word) <= 2


def _has_inner_capital(word: str) -> bool:
    return word[1:] != word[1:].lower() and word != word.upper()


def extract(text: str) -> Dict[str, float]:
    """Candidate names in one piece of text, with a score for how name-like each one is."""
    found: Dict[str, float] = {}

    def add(term: str, score: float):
        found[term] = max(found.get(term, 0.0), score)

    for line in text.splitlines():
        run: List[str] = []  # consecutive capitalised words: a possible full name
        run_score = 0.0

        def close_run():
            nonlocal run, run_score
            run = _trim(run)
            if run_score and 0 < len(run) <= MAX_NAME_WORDS:
                add(" ".join(run), run_score)
            run, run_score = [], 0.0

        for token in line.split():
            word = _clean(token)
            if not _usable(word) or not (word[0].isupper() or _has_inner_capital(word)):
                close_run()
                continue
            rare = not is_common(word) and (word != word.upper() or len(word) <= 6)
            run.append(word)
            run_score = max(run_score, RARE_WORD + (1.0 if _has_inner_capital(word) else 0.0) if rare else 0.0)
            if token.endswith(SENTENCE_END + (",", ";", ")")):
                close_run()
        close_run()

    for name, score in _tagged_names(text):
        add(name, score)
    return found


def _tagged_names(text: str) -> Iterable:
    """Names found by Apple's on-device tagger. It also knows people whose names are ordinary words."""
    utf16 = text.encode("utf-16-le")
    length = len(utf16) // 2
    tagger = NL.NLTagger.alloc().initWithTagSchemes_([NL.NLTagSchemeNameType])
    tagger.setString_(text)
    tokenizer = NL.NLTokenizer.alloc().initWithUnit_(NL.NLTokenUnitWord)
    tokenizer.setString_(text)
    name, name_tag, name_end, starts_line = [], None, -1, False

    def finish():
        words = [_clean(w) for w in name]
        if len(words) == 1 and is_common(words[0]) and starts_line:  # "Mark as unread"
            return []
        if len(words) > 1 and not is_common(words[-1]):
            words = _trim(words)
        if words and len(words) <= MAX_NAME_WORDS and all(_usable(w) and w[0].isupper() for w in words):
            return [(" ".join(words), NAME_TAGS[name_tag])]
        return []

    for value in tokenizer.tokensForRange_((0, length)):
        span = value.rangeValue()
        tag = tagger.tagAtIndex_unit_scheme_tokenRange_(span.location, NL.NLTokenUnitWord, NL.NLTagSchemeNameType, None)
        tag = tag[0] if isinstance(tag, tuple) else tag
        word = utf16[span.location * 2 : (span.location + span.length) * 2].decode("utf-16-le")
        if tag in NAME_TAGS and tag == name_tag and span.location == name_end + 1:
            name.append(word)
        else:
            yield from finish()
            name, name_tag = ([word], tag) if tag in NAME_TAGS else ([], None)
            before = utf16[max(0, span.location - 1) * 2 : span.location * 2].decode("utf-16-le", "ignore")
            starts_line = span.location == 0 or before == "\n"
        name_end = span.location + span.length
    yield from finish()


class KeywordList:
    """Collects candidates over one recording. Names that leave the screen fade within a few seconds."""

    DECAY = 0.7  # per snapshot

    def __init__(self):
        self._scores: Dict[str, float] = {}
        self._screen = None
        self._on_screen: Dict[str, float] = {}

    def add(self, screen: ScreenText):
        if screen != self._screen:
            self._screen, self._on_screen = screen, self._score(screen)
        faded = {term: score * self.DECAY for term, score in self._scores.items()}
        self._scores = {term: max(faded.get(term, 0.0), self._on_screen.get(term, 0.0))
                        for term in faded.keys() | self._on_screen.keys()}
        self._scores = {term: score for term, score in self._scores.items() if score >= MIN_SCORE}

    @staticmethod
    def _score(screen: ScreenText) -> Dict[str, float]:
        scores: Dict[str, float] = defaultdict(float)
        sources = {"selected": screen.selected, "near_cursor": screen.near_cursor, "title": screen.title,
                   "window": "\n".join(screen.window)}
        for source, text in sources.items():
            if text:
                for term, score in extract(text).items():
                    scores[term] += score * SOURCE_WEIGHT[source]
        return scores

    def best(self, limit: int = MAX_KEYWORDS) -> List[str]:
        """The best terms, strongest first. A full name takes the place of its parts, and their score if only one fits."""
        kept: Dict[str, Tuple[str, float]] = {}  # lower case -> (spelling, score)
        for term, score in sorted(self._scores.items(), key=lambda item: (-len(item[0].split()), -item[1], item[0])):
            key = term.lower()
            longer = [k for k in kept if k == key or f" {key} " in f" {k} "]
            if len(longer) == 1:
                spelling, own_score = kept[longer[0]]
                kept[longer[0]] = (spelling, max(own_score, score))
            if not longer:
                kept[key] = (term, score)
        ranked = sorted(kept.values(), key=lambda item: (-item[1], item[0]))
        return [term for term, _ in ranked[:limit]]
