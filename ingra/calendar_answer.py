"""Answer elapsed-day questions from two dated turns. Unresolved searches fall back to Chat."""

from __future__ import annotations

import datetime as dt
import math
import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

_DAY = re.compile(r"(?<!\d)(\d{4}[-/]\d{1,2}[-/]\d{1,2})(?!\d)")
_STOP = frozenset(
    "and are can could did does for from had has have his how its our shall she that the their there they this those was were what will with would you about after when these into during".split()
)
_START = re.compile(
    r"\b(?:start\w*|beg[aiu]n\w*|launch\w*|kick(?:ed|ing)? off|new assignment)\b", re.I
)
_FINISH = re.compile(
    r"\b(?:complet\w*|finish\w*|clos\w*|deliver\w*|finaliz\w*|submitted|done|resolved|approved)\b",
    re.I,
)


@dataclass(frozen=True)
class Event:
    day: dt.date
    source: int
    score: float


@dataclass(frozen=True)
class Interval:
    first: Event
    second: Event

    @property
    def days(self):
        return (self.second.day - self.first.day).days

    @property
    def text(self):
        unit = "day" if self.days == 1 else "days"
        return f"{self.days} {unit}"


def parse_interval(question):
    """Only take questions requesting elapsed calendar days between recorded events."""
    if not re.search(
        r"\b(?:how long|how many (?:calendar )?days|number of (?:calendar )?days|days elapsed)\b",
        question,
        re.I,
    ):
        return None
    if re.search(
        r"\b(?:business|working|work|week)\s*days\b|\b(?:weeks?|months?|hours?|minutes?)\s+(?:elapsed|between|after)\b",
        question,
        re.I,
    ):
        return None
    q = " ".join(question.split()).split("?")[0].strip(" .")
    if re.search(
        r"\bnext (?:new )?independent\b|\bindependent (?:task|work|assignment|project)\b",
        q,
        re.I,
    ):
        return ("assignment", q, "")
    for pattern in (
        r"^(?:in (?:the )?[^,]+, )?after (.+?),? how (?:long|many (?:calendar )?days) did it take (?:for |before |until )?(.+)$",
        r"^(?:in (?:the )?[^,]+, )?how (?:long|many (?:calendar )?days) after (.+?) did (.+)$",
        r"^how many (?:calendar )?days (?:passed |elapsed |were there )?between (.+?) and (.+)$",
        r"^how many (?:calendar )?days (?:passed |elapsed )?from (.+?) (?:until|to) (.+)$",
    ):
        m = re.fullmatch(pattern, q, re.I)
        if m:
            a, b = m.groups()
            scope = re.match(r"^in (?:the )?([^,]+), ", q, re.I)
            if scope:
                a = scope.group(1) + " " + a
            return ("named", a.strip(" ,"), re.sub(r" to appear$", "", b, flags=re.I))
    return None


def _date(head):
    m = _DAY.search(head)
    if m:
        try:
            return dt.date(*map(int, re.split("[-/]", m[1])))
        except ValueError:
            return None
    for fmt in ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y"):
        try:
            return dt.datetime.strptime(head.split(" · ")[-1], fmt).date()
        except ValueError:
            pass
    return None


def _tokens(text):
    return [
        t
        for t in re.findall(r"[^\W_]+", text.casefold())
        if (len(t) > 2 or t.isdigit()) and t not in _STOP
    ]


def _norm(text):
    return " ".join(re.findall(r"[^\W_]+", text.casefold()))


class EventIndex:
    """Independent lexical and dense lookup for each named event. No dates in the query scores."""

    def __init__(self, rows, embedder=None, vectors=None):
        self.rows = rows
        self.embedder = embedder
        self.vectors = vectors
        self.days = [_date(r["head"]) for r in rows]
        self.posts = defaultdict(list)
        self.bigram = defaultdict(list)
        self.authors = defaultdict(list)
        self.groups = defaultdict(list)
        self.tags = []
        for i, r in enumerate(rows):
            terms = _tokens(r["text"])
            self.authors[_norm(r["speaker"])].append(i)
            head = r["head"]
            if " · " in head and _DAY.match(head):
                self.groups[_norm(head.split(" · ", 1)[1])].append(i)
            for w in set(terms):
                self.posts[w].append(i)
            for w in set(zip(terms, terms[1:])):
                self.bigram[w].append(i)
            self.tags.append(
                (bool(_START.search(r["text"])), bool(_FINISH.search(r["text"])))
            )
        self.tags = np.asarray(self.tags, dtype=float)

    def find(self, part):
        n = len(self.rows)
        if not n:
            return None
        text = part
        allowed = np.array([d is not None for d in self.days])
        # Exact identity constraints only for explicit attribution, never just a mention.
        by = re.match(
            r"^(?:the )?(?:message|post|update|report) (?:by|from) (.+)", text, re.I
        )
        if by:
            rest = _norm(by[1])
            matches = [a for a in self.authors if a and rest.startswith(a + " ")]
            if not matches:
                return None
            name = max(matches, key=len)
            keep = np.zeros(n, bool)
            keep[self.authors[name]] = True
            allowed &= keep
            text = rest[len(name) :].strip()
        else:
            text = re.sub(
                r"^(?:the )?(?:message|post|update|report) ", "", text, flags=re.I
            )
        normalized = " " + _norm(part) + " "
        groups = [k for k in self.groups if len(k) >= 3 and " " + k + " " in normalized]
        if len(groups) == 1:
            keep = np.zeros(n, bool)
            keep[self.groups[groups[0]]] = True
            allowed &= keep
        words = _tokens(text)
        if len(set(words)) < 2 or not allowed.any():
            return None
        lex = np.zeros(n)
        hits = np.zeros(n)
        phrases = np.zeros(n)
        total = 0.0
        for term in sorted(set(words)):
            indexes = self.posts.get(term, [])
            if not indexes:
                continue
            val = math.log((n + 1) / (len(indexes) + 0.5)) + 0.3
            total += val
            lex[indexes] += val
            hits[indexes] += 1
        for term in sorted(set(zip(words, words[1:]))):
            phrases[self.bigram.get(term, [])] += 1
        lex /= max(0.1, total)
        score = lex + 0.20 * np.minimum(phrases, 3)
        if self.embedder is not None and self.vectors is not None:
            v = np.asarray(self.embedder.query(text), dtype=np.float32)
            sim = self.vectors @ v
            score += 0.14 * np.clip((sim - sim.mean()) / max(0.00001, sim.std()), -3, 6)
        start = bool(_START.search(text))
        finish = bool(_FINISH.search(text))
        if start != finish:
            score += 0.16 * self.tags[:, int(finish)] - 0.06 * self.tags[:, int(start)]
        score[~allowed] = -np.inf
        i = int(np.argmax(score))
        if hits[i] < 2 or lex[i] < 0.16 or score[i] < 0.4:
            return None
        # A repeated announcement on different days cannot identify a unique date.
        tied = np.flatnonzero(np.isclose(score, score[i], rtol=0, atol=1e-6))
        if any(self.days[j] != self.days[i] for j in tied):
            return None
        return Event(self.days[i], i, float(score[i]))

    def answer(self, question):
        parts = parse_interval(question)
        if not parts or parts[0] != "named":
            return None
        a = self.find(parts[1])
        b = self.find(parts[2])
        if not a or not b or a.source == b.source or b.day < a.day:
            return None
        return Interval(a, b)
