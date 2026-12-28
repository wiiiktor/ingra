"""The deterministic memory graph: parts, hubs, the walk, the budget."""
import zlib

import numpy as np

from ingra.memgraph import GraphCfg, MemGraph, split_parts


class BagEmbedder:
    """Deterministic word-hash vectors: close texts share words."""

    def _v(self, t):
        v = np.zeros(64, dtype=np.float32)
        for w in t.lower().split():
            v[zlib.crc32(w.strip(".,?!:").encode()) % 64] += 1     # not hash(): it changes per process
        return v / (np.linalg.norm(v) + 1e-9)

    def docs(self, texts):
        return np.stack([self._v(t) for t in texts]) if texts else np.zeros((0, 64), dtype=np.float32)

    def query(self, text):
        return self._v(text)


def chat():
    g = MemGraph(BagEmbedder(), GraphCfg(budget=60, seeds=1, part_chars=200, knn_min=0.9))
    turns = [("user", "I want to make a vase out of old newspaper for my desk."),
             ("assistant", "Roll the strips tightly, glue them, then seal it with Mod Podge so it lasts."),
             ("user", "My sister Rachel moved to Denver last month."),
             ("assistant", "Denver is lovely in autumn."),
             ("user", "I bought a coffee table today."),
             ("assistant", "Nice, a coffee table changes a room."),
             ("user", "Rachel says hi from her new flat."),
             ("assistant", "Say hi back!")]
    for t, (who, text) in enumerate(turns):
        g.add(t, text, session=t // 2, head=f"Session {t // 2}", who=who)
    return g


def test_split_parts_keeps_every_character():
    text = ("word " * 900) + "the end."
    parts = split_parts(text, 500)
    assert "".join(parts) == text and max(map(len, parts)) <= 500 and len(parts) > 1


def test_long_turn_becomes_parts_with_labels():
    g = MemGraph(BagEmbedder(), GraphCfg(part_chars=300))
    g.add(0, "intro. " * 100 + "The treasurer was Ada Lovelace.", who="assistant")
    assert len(g.parts) > 1 and all(p.n == len(g.parts) for p in g.parts)
    assert "[turn 0, part 1 of" in g.show([0])


def test_hubs_join_parts_that_share_a_rare_word():
    g = chat()
    g._index()
    assert sorted(g.hubs["rachel"]) == [2, 6]
    assert "coffee" in g.hubs and sorted(g.hubs["coffee"]) == [4, 5]


def test_the_walk_brings_the_reply_the_search_misses():
    g = chat()
    q = "What did you say I should use for my newspaper vase?"
    by_search, _ = g.read(q, "search")
    by_graph, info = g.read(q, "graph")
    assert "Mod Podge" in by_graph            # the reply after the question, one next-link from the seed
    assert info["parts"] >= 1 and info["tokens"] <= 60 + 40


def test_read_is_deterministic_and_in_conversation_order():
    a, b = chat(), chat()
    q = "Where did Rachel move?"
    assert a.read(q, "graph")[0] == b.read(q, "graph")[0]
    ids = a.read(q, "graph")[1]["chosen"]
    text = a.show(ids)
    assert text.index("Session") < text.index("Rachel")


def test_live_turns_update_the_graph():
    g = chat()
    g.read("coffee table", "graph")
    g.add(8, "Actually I returned the coffee table.", session=4, head="Session 4", who="user")
    text, _ = g.read("Do I still have the coffee table?", "graph")
    assert "returned" in text
    assert g.stats()["parts"] == 9


def test_recent_mode_keeps_the_newest_turns_and_prefers_later_matches():
    g = MemGraph(BagEmbedder(), GraphCfg(budget=120, seeds=4, knn_min=0.9, recent_tokens=30))
    g.add(0, "I keep my sneakers under the bed.", 1, "Session 1", "user")
    for t in range(1, 9):
        g.add(t, f"unrelated chat number {t} about cooking pasta and the weather today", 1 + t // 3, f"Session {1 + t // 3}", "user")
    g.add(9, "I moved my sneakers to a shoe rack in the closet.", 5, "Session 5", "user")
    g.add(10, "What a nice day.", 5, "Session 5", "assistant")
    text, info = g.read("where are my sneakers", "graph+recent")
    assert "What a nice day" in text and info["recent"] >= 1          # the newest turn, though it matches nothing
    ranked, _, _ = g.rank("where are my sneakers", "graph+recent")
    assert ranked.index(9) < ranked.index(0)                          # the later mention outranks the earlier one


def test_alternate_takes_turns_without_repeats():
    from ingra.memgraph import alternate
    assert alternate([1, 2, 3, 4], [3, 5, 1]) == [1, 3, 2, 5, 4]
    assert alternate([], [7, 8]) == [7, 8]


def test_graph_search_mode_mixes_both_rankings():
    g = chat()
    ranked, by_search, _ = g.rank("who moved to Denver", "graph+search")
    walk, _, _ = g.rank("who moved to Denver", "graph")
    assert sorted(ranked) == sorted(walk)            # the same parts, each once
    assert ranked[0] == walk[0] and by_search[0] in ranked[:2]
    text, info = g.read("who moved to Denver", "graph+search")
    assert "Denver" in text and info["parts"] >= 1


def test_inverted_bm25_equals_plain_bm25():
    from ingra.encoder import words
    from ingra.search import bm25
    g = chat()
    g._index()
    for q in ("who moved to Denver", "coffee table", "Mod Podge vase newspaper", "nothing matches xyzzy"):
        a = np.asarray(bm25(words(q), g._docs))
        b = g._bm25_scores(words(q))
        assert np.allclose(a, b)


def test_pagerank_step_matches_add_at():
    g = chat()
    g._index()
    seed = np.zeros(len(g.parts))
    seed[[0, 3]] = [1.0, 0.5]
    src, dst, pr, m = g._walk
    p0 = np.zeros(m)
    p0[:len(seed)] = seed / seed.sum()
    r = p0.copy()
    for _ in range(g.cfg.iters):
        nxt = np.zeros(m)
        np.add.at(nxt, dst, r[src] * pr)
        r = g.cfg.alpha * p0 + (1 - g.cfg.alpha) * nxt
    assert np.allclose(g.spread(seed), r[:len(seed)])


def test_no_embedder_reads_from_bm25_and_the_walk():
    g = MemGraph(None, GraphCfg(budget=60, seeds=1, part_chars=200))
    for t, (who, text) in enumerate([("user", "I want to make a vase out of old newspaper for my desk."),
                                     ("assistant", "Roll the strips tightly, glue them, then seal it with Mod Podge."),
                                     ("user", "My sister Rachel moved to Denver last month."),
                                     ("assistant", "Denver is lovely in autumn.")]):
        g.add(t, text, session=0, head="Session 0", who=who)
    s = g.search("newspaper vase")
    assert s[0] > 0 and s[2] == 0 and s[3] == 0         # parts without the question's words score 0
    assert not g.vecs.size and all(not x for x in g.sim)
    text, _ = g.read("What should I use for my newspaper vase?", "graph")
    assert "Mod Podge" in text                         # the reply, one next-link from the only seed


def test_make_embedder_names():
    from ingra.memgraph import make_embedder
    assert make_embedder("none") is None
