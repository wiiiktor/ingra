import asyncio
import datetime as dt

import pytest

from ingra.calendar_answer import EventIndex, parse_interval
from ingra.chat import Chat
from ingra.memgraph import GraphCfg, MemGraph
from ingra.project_days import load_models, resolve
from test_memgraph import BagEmbedder


class Reader:
    def __init__(self):
        self.calls = 0

    async def chat(self, messages, **kwargs):
        self.calls += 1
        return "reader", {}


QUESTION = "How many days between the message confirming release approval and the message announcing public launch?"


def chat(a="2024-02-28", b="2024-03-01", split=1200, emb=None, **options):
    graph = MemGraph(emb, GraphCfg(part_chars=split))
    graph.add(0, "I am confirming release approval.", 1, "Session 1 · " + a, "Anne")
    graph.add(1, "We are announcing public launch.", 2, "Session 2 · " + b, "Peter")
    c = Chat(Reader(), graph, **options)
    c.turns = c.session = 2
    return c


@pytest.mark.parametrize(
    "a,b,reply",
    [
        ("2024-02-28", "2024-03-01", "2 days"),
        ("2025/02/28", "2025/03/01", "1 day"),
        ("31 December 2025", "2 January 2026", "2 days"),
        ("2025-03-01", "2025-03-01", "0 days"),
    ],
)
def test_direct(a, b, reply):
    c = chat(a, b)
    out = asyncio.run(c.answer(QUESTION))
    assert out["reply"] == reply and out["read"] == [0, 1]
    assert out["interval"]["sources"] == [[0], [1]]
    assert not c.llm.calls and out["prompt_tokens"] == [] and out["level"] == 0


def test_history_and_split_ids():
    c = chat(split=16, emb=BagEmbedder())
    first = asyncio.run(c.turn(QUESTION, "2024-03-05"))
    assert first["reply"] == "2 days"
    assert c.graph.parts[first["added"][-1]].text == "2 days"
    assert all(len(ids) > 1 for ids in first["interval"]["sources"])
    assert all(
        c.graph.parts[i].turn == j
        for j, ids in enumerate(first["interval"]["sources"])
        for i in ids
    )
    again = asyncio.run(c.answer(QUESTION))
    assert not c.llm.calls and again["interval"] == first["interval"]


@pytest.mark.parametrize(
    "question",
    [
        "Which person announced the public launch?",
        "How many business days between the message confirming release approval and the message announcing public launch?",
        QUESTION + " In hours please.",
        QUESTION.replace(
            "confirming release approval", "by Tomas confirming release approval"
        ),
        QUESTION.replace("announcing public launch", "redeeming reward coupons"),
        "How many days between confirming release approval and announcing public launch?",
        "How many days between the messages?",
    ],
)
def test_regular_reader(question):
    c = chat()
    out = asyncio.run(c.answer(question))
    assert out["reply"] == "reader" and c.llm.calls == 1
    assert "interval" not in out and out["prompt_tokens"]


@pytest.mark.parametrize(
    "a,b", [("", ""), ("2025-02-29", "2025-03-01"), ("2025-09-10", "2024-01-01")]
)
def test_unsupported_date(a, b):
    assert asyncio.run(chat(a, b).answer(QUESTION))["reply"] == "reader"


def test_repeated_and_attributed():
    c = chat()
    c.graph.add(2, "I am confirming release approval.", 3, "2024-03-04 · Ops", "Alex")
    assert asyncio.run(c.answer(QUESTION))["reply"] == "reader"
    q = QUESTION.replace("message confirming", "message by Anne confirming")
    assert asyncio.run(c.answer(q))["interval"]["dates"] == ["2024-02-28", "2024-03-01"]


def test_unmodified_baseline():
    assert (
        asyncio.run(chat(direct_intervals=False).answer(QUESTION))["reply"] == "reader"
    )


def test_project_group_and_author():
    rows = [
        dict(
            head="2026-01-01 · Planning",
            speaker="Sam",
            text="A clean energy target was decided.",
        ),
        dict(
            head="2026-01-03 · Design",
            speaker="Sam",
            text="A clean energy target was decided.",
        ),
    ]
    assert EventIndex(rows).find("the Design clean energy target").day == dt.date(
        2026, 1, 3
    )
    assert (
        EventIndex(rows).find("the message by John about the clean energy target")
        is None
    )


def test_project_model_optional_and_sparse():
    assert set(load_models()) == {"event", "follow"}
    q = "After the release approval was completed, how long did it take for public launch to begin?"
    assert parse_interval(q)[0] == "named"
    assert asyncio.run(chat(project_intervals=True).answer(q))["reply"] == "reader"
    rows = [
        dict(
            head="2025-01-02 · Project",
            speaker="Ana",
            text="I finished release approval.",
        ),
        dict(head="2025-01-31 · Project", speaker="Bo", text="I start public launch."),
    ]
    assert resolve(rows, {"q": q}, BagEmbedder())["q"]["days"] == 29


def test_assignment():
    q = "After the release approval was completed, how long did it take for the next independent task in the same group?"
    assert parse_interval(q)[0] == "assignment"

    class Embed(BagEmbedder):
        name = "intfloat/multilingual-e5-small"

    c = Chat(Reader(), MemGraph(Embed()), project_intervals=True)
    for i, day in enumerate(("2025-06-30", "2025-07-02")):
        c.graph.add(
            i,
            ["I finished release approval.", "I started firmware design."][i],
            i,
            day + " · Ops",
            "Sam",
        )
    out = asyncio.run(c.answer(q))
    assert (
        out["reply"] == "2 days"
        and out["interval"]["method"] == "project"
        and not c.llm.calls
    )
