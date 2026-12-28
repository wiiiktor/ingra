"""Ingra: a model with no chat history. For every message it reads from its memory graph, answers, and the turn goes
into the graph. The prompt holds the message and what was read, never the whole conversation, unless nothing
smaller is enough.

    graph = Memory()
    chat = Chat(llm, graph)
    out = await chat.turn("Where did I put my old sneakers?", date="2023/06/23")

Memory uses a single routed read. With a plain MemGraph the reader may ask for
more evidence up to the whole history. Calendar-day questions can return directly.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .memgraph import MemGraph, est_tokens
from .calendar_route import CalendarRoute

MORE = "NEED MORE MEMORY"
SYSTEM = ("You are Ingra. You have no chat history: you remember earlier conversations only through your memory, "
          "which shows you the parts of them that matter for this message, under the date of their session. Answer "
          "the user's message from what your memory shows.")
ASK_MORE = (f" If what it shows is not enough to answer, reply only: {MORE}. You will then be shown more of the "
            f"conversation (in the end all of it).")
LAST = " This is all of the conversation so far; if it does not have what the message needs, say so."
MORE_RE = re.compile(re.escape(MORE), re.I)


def asks_more(reply: str) -> bool:
    return bool(MORE_RE.search(reply or ""))


def ladder(graph: MemGraph, budget: int, grow: int = 4, steps: int = 2) -> list[int | None]:
    """Budgets to try, smallest first; None = the whole conversation. A budget that would already show all of it is
    replaced by the whole conversation."""
    total = graph.tokens()
    out, b = [], budget
    for _ in range(steps):
        if b >= total:
            break
        out.append(b)
        b *= grow
    return out + [None]


class Chat:
    """One user's conversation with a model whose whole memory is `graph`."""

    def __init__(self, llm, graph: MemGraph, mode: str | None = None, max_tokens: int = 4000, emit=None,
                 *, direct_intervals: bool = True, project_intervals: bool = False):
        self.llm, self.graph, self.mode, self.max_tokens = llm, graph, mode or getattr(graph, "default_mode", "graph+recent"), max_tokens
        self.calendar = CalendarRoute(graph, projects=project_intervals) if direct_intervals else None
        self.emit = emit or (lambda *a, **k: None)
        self.session, self.date, self.turns = 0, None, 0

    def messages(self, message: str, ctx: str, date: str = "", last: bool = True) -> list[dict]:
        when = f" ({date})" if date else ""
        user = (f"YOUR MEMORY (found for this message)\n{ctx or '(empty: this is the first conversation)'}\n\n"
                f"MESSAGE{when}\n{message}")
        return [{"role": "system", "content": SYSTEM + (LAST if last else ASK_MORE)}, {"role": "user", "content": user}]

    async def answer(self, message: str, date: str = "") -> dict:
        """Return a dated interval directly when resolved, otherwise climb the reader ladder.
        Direct replies use level zero and include both dates and their source part IDs."""
        if self.calendar is not None:
            result = self.calendar.answer(message)
            if result is not None:
                return result
        if self.mode == "routed":
            ctx, info = self.graph.read(message, budget=self.graph.cfg.budget, date=date)
            msgs = self.messages(message, ctx, date)
            msgs[0]["content"] = SYSTEM + " If the selected memory is insufficient, say so."
            reply, _ = await self.llm.chat(msgs, max_tokens=self.max_tokens)
            return dict(reply=reply, read=info["chosen"], level=1, levels=1, full=False,
                        prompt_tokens=[sum(est_tokens(m["content"], self.graph.cfg) for m in msgs)])
        steps = ladder(self.graph, self.graph.cfg.budget) if self.graph.parts else [None]
        sent, reply, info, ctx, shown = [], "", {}, "", []
        for k, b in enumerate(steps):
            if not self.graph.parts:
                ctx, info = "", {}
            elif b is None:
                ctx, info = self.graph.full()
            else:                       # a larger read keeps the smaller one and adds new parts after it
                more, info = self.graph.read(message, self.mode, b - (steps[k - 1] if k else 0), set(shown))
                ctx = f"{ctx}\n\nMORE FROM YOUR MEMORY\n{more}" if ctx else more
                shown += info.get("chosen", [])
                info = {**info, "chosen": list(shown)}
            last = k == len(steps) - 1
            msgs = self.messages(message, ctx, date, last)
            sent.append(sum(est_tokens(m["content"], self.graph.cfg) for m in msgs))
            reply, _ = await self.llm.chat(msgs, max_tokens=self.max_tokens)
            if last or not asks_more(reply):
                return {"reply": reply, "read": info.get("chosen", []), "level": k + 1, "levels": len(steps),
                        "prompt_tokens": sent, "full": b is None}
        return {"reply": reply, "read": info.get("chosen", []), "level": len(steps), "levels": len(steps),
                "prompt_tokens": sent, "full": True}

    async def turn(self, message: str, date: str = "") -> dict:
        out = await self.answer(message, date)
        if date != self.date or self.session == 0:      # a new day starts a new session
            self.session += 1
            self.date = date
        head = f"Session {self.session}" + (f" · {date}" if date else "")
        added = self.graph.add(self.turns, message, self.session, head, "user")
        added += self.graph.add(self.turns + 1, out["reply"], self.session, head, "assistant")
        self.turns += 2
        out["added"] = added
        self.emit("turn", message=message, **out)
        return out

    # ------------------------------------------------------------------ files
    def save(self, path: str | Path) -> None:
        """The conversation as JSON lines, one per part: enough to rebuild the same graph (links are recomputed)."""
        with open(path, "w") as fh:
            for p in self.graph.parts:
                fh.write(json.dumps({"turn": p.turn, "session": p.session, "head": p.head, "who": p.who,
                                     "text": p.text, "k": p.k, "n": p.n}) + "\n")

    def load(self, path: str | Path) -> None:
        """Rebuild the graph from a saved conversation (the parts of one turn are joined back first)."""
        rows = [json.loads(line) for line in open(path)]
        turn: list[dict] = []
        for r in rows + [None]:
            if turn and (r is None or r["turn"] != turn[0]["turn"]):
                t = turn[0]
                self.graph.add(t["turn"], "".join(x["text"] for x in turn), t["session"], t["head"], t["who"])
                turn = []
            if r is not None:
                turn.append(r)
        if rows:
            self.session = rows[-1]["session"]
            self.turns = rows[-1]["turn"] + 1
            head = rows[-1]["head"]
            self.date = head.split(" · ", 1)[1] if " · " in head else None
