"""Calendar-day replies for two messages. Project milestone inference is opt-in."""

from __future__ import annotations

import datetime as dt
import re

import numpy as np

from .calendar_answer import Event, EventIndex, Interval, _date, parse_interval

_POST = re.compile(r"^(?:the |a )?(?:message|post|update|report)\b", re.I)
_PROJECT = re.compile(r"^\d{4}-\d\d-\d\d · [^·]+$")
_UNSUPPORTED = re.compile(
    r"\b(?:in (?:seconds?|minutes?|hours?|weeks?|months?|years?)|workdays?|weekdays?|"
    r"business days?|working days?|inclusive|weekends?|holidays?|excluding|"
    r"how many (?:hours?|weeks?|minutes?)|hours? and minutes?)\b",
    re.I,
)


def _records(parts):
    """Retain the original part IDs when a message crosses a chunk boundary."""
    rows, sources = [], []
    for p in parts:
        if p.k == 1:
            rows.append(dict(head=p.head, speaker=p.who, text=p.text))
            sources.append([p.i])
        else:
            rows[-1]["text"] += p.text
            sources[-1].append(p.i)
    # A previous question can repeat both messages verbatim. It isn't a new event.
    kept = []
    was_interval = False
    for i, row in enumerate(rows):
        if row["speaker"] == "user" and parse_interval(row["text"]):
            was_interval = True
            continue
        if not (was_interval and row["speaker"] == "assistant"):
            kept.append(i)
        was_interval = False
    return [rows[i] for i in kept], [sources[i] for i in kept]


class CalendarRoute:
    def __init__(self, graph, *, projects=False):
        self.graph = graph
        self.projects = projects
        self._size = -1
        self._dated = False
        self._index = None
        self._plain = None

    def _messages(self):
        if self._index is None:
            graph = self.graph
            vectors = None
            if graph.embedder is not None:
                if len(graph.vecs) < len(graph.parts):
                    graph._index()
                vectors = graph.vecs
                if len(vectors) != len(self.rows):
                    vectors = np.stack(
                        [vectors[ids].mean(axis=0) for ids in self.sources]
                    )
                    vectors /= np.maximum(
                        1e-8, np.linalg.norm(vectors, axis=1, keepdims=True)
                    )
            self._index = EventIndex(self.rows, graph.embedder, vectors)
        return self._index

    def _project(self, message):
        embedder = self.graph.embedder
        if getattr(embedder, "name", "") != "intfloat/multilingual-e5-small":
            return None
        if any(
            not _PROJECT.fullmatch(x["head"])
            or not x["speaker"]
            or not _date(x["head"])
            for x in self.rows
        ):
            return None
        days = [r["head"][:10] for r in self.rows]
        if days != sorted(days) or days[0] == days[-1]:
            return None
        from .project_days import resolve

        if self._plain is None:
            self._plain = embedder.docs([r["text"] for r in self.rows])
        v = resolve(
            self.rows, {"request": message}, embedder, plain_vectors=self._plain
        )["request"]
        if v:
            return Interval(
                Event(dt.date.fromisoformat(v["a"]), v["i"], v["first"]),
                Event(dt.date.fromisoformat(v["b"]), v["j"], v["second"]),
            )
        return None

    def answer(self, message):
        if len(self.graph.parts) < 2 or _UNSUPPORTED.search(message):
            return None
        parts = parse_interval(message)
        if not parts:
            return None
        is_post = parts[0] == "named" and all(_POST.match(s) for s in parts[1:])
        if not is_post and not self.projects:
            return None
        if self._size != len(self.graph.parts):
            self.rows, self.sources = _records(self.graph.parts)
            self._index = self._plain = None
            self._size = len(self.graph.parts)
            self._dated = sum(_date(x["head"]) is not None for x in self.rows) >= 2
        if not self._dated:
            return None
        result = self._messages().answer(message) if is_post else self._project(message)
        if result is None:
            return None
        a, b = result.first, result.second
        ids = [self.sources[a.source], self.sources[b.source]]
        return dict(
            reply=result.text,
            read=ids[0] + ids[1],
            level=0,
            levels=0,
            prompt_tokens=[],
            full=False,
            interval=dict(
                days=result.days,
                dates=[str(a.day), str(b.day)],
                sources=ids,
                method="messages" if is_post else "project",
            ),
        )
