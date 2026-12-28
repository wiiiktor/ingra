"""Ingra's chat: no history in the prompt, every turn goes into the graph."""
import asyncio

from ingra.chat import Chat
from ingra.memgraph import GraphCfg, MemGraph
from test_memgraph import BagEmbedder


class EchoLLM:
    def __init__(self):
        self.prompts = []

    async def chat(self, msgs, max_tokens=0, **kw):
        self.prompts.append(msgs)
        return f"noted ({len(self.prompts)})", ""


def make():
    return Chat(EchoLLM(), MemGraph(BagEmbedder(), GraphCfg(budget=120, knn_min=0.9)))


def test_turns_go_into_the_graph_not_the_prompt():
    c = make()
    asyncio.run(c.turn("My sister Rachel moved to Denver.", date="2023/05/01"))
    for i in range(6):
        asyncio.run(c.turn(f"filler message number {i} about the weather, " + "the sky was grey and the wind was cold " * 4, date="2023/05/02"))
    out = asyncio.run(c.turn("Where did Rachel move?", date="2023/06/01"))
    last = c.llm.prompts[-1][1]["content"]
    assert "Denver" in last                      # found by the graph
    assert sum(f"filler message number {i} " in last for i in range(6)) <= 2   # not the whole history
    assert c.session == 3 and len(c.graph.parts) == 16 and out["read"]


def test_save_and_load_give_the_same_graph(tmp_path):
    c = make()
    for i, m in enumerate(["I bought a coffee table.", "Rachel says hi.", "x " * 900]):
        asyncio.run(c.turn(m, date=f"2023/05/0{i + 1}"))
    c.save(tmp_path / "conv.jsonl")
    d = make()
    d.load(tmp_path / "conv.jsonl")
    assert [(p.turn, p.text) for p in d.graph.parts] == [(p.turn, p.text) for p in c.graph.parts]
    q = "coffee table"
    assert d.graph.read(q)[0] == c.graph.read(q)[0]
    assert (d.session, d.turns, d.date) == (c.session, c.turns, c.date)


class PickyLLM(EchoLLM):
    """Asks for more memory until the word it needs is in the prompt."""

    def __init__(self, need):
        super().__init__()
        self.need = need

    async def chat(self, msgs, max_tokens=0, **kw):
        self.prompts.append(msgs)
        return ("the answer" if self.need in msgs[1]["content"] else "NEED MORE MEMORY"), ""


def test_the_ladder_ends_with_the_whole_conversation():
    c = Chat(PickyLLM("zebra"), MemGraph(BagEmbedder(), GraphCfg(budget=40, knn_min=0.9)))
    asyncio.run(c.turn("I keep a zebra figurine.", date="2023/05/01"))
    c.llm.need = "never-said"
    for i in range(8):
        asyncio.run(c.turn(f"note {i}: " + "words about nothing in particular " * 5, date="2023/05/02"))
    out = asyncio.run(c.answer("what did I say?", date="2023/06/01"))
    assert out["full"] and out["level"] == out["levels"] == 3      # 40 tokens, 160 tokens, then everything
    assert "zebra" in c.llm.prompts[-1][1]["content"] and "This is all" in c.llm.prompts[-1][0]["content"]
    c.llm.need = "zebra"
    out = asyncio.run(c.answer("zebra?", date="2023/06/01"))
    assert out["level"] == 1 and out["reply"] == "the answer"


def test_a_short_conversation_is_read_whole_at_once():
    c = make()
    asyncio.run(c.turn("hello", date="2023/05/01"))
    out = asyncio.run(c.answer("what did I say?"))
    assert out["levels"] == 1 and out["full"]
