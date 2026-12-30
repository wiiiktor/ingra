"""Small, offline checks for the two opt-in selectors."""

import numpy as np
import pytest
import torch

from ingra import Memory, _selection


class Embeddings:
    def __init__(self):
        self.calls = 0

    def docs(self, texts):
        return np.eye(len(texts), 384, dtype=np.float32)

    def query(self, text):
        self.calls += 1
        return np.array([0.3, 0.9, 0.2, 0.1] + [0.0] * 380, dtype=np.float32)


@pytest.fixture
def memory():
    torch.set_num_threads(1)
    m = Memory(embedder=Embeddings())
    for i, t in enumerate(
        [
            "Our guide is Erin Watts.",
            "Erin Watts lives in Brighton.",
            "I took the bus.",
            "Sam visited the pier.",
        ]
    ):
        m.add(i, t, session=1 + i, who="user")
    m._index()
    return m


Q = "Where does our guide live?"


def test_default_and_e5_do_not_load_pair_models(memory, monkeypatch):
    def fail(*args):
        pytest.fail("unexpected weight load")

    monkeypatch.setattr(_selection, "_load", fail)
    control = memory.read(Q)
    e = memory.embedder
    e.calls = 0
    text, info = memory.read(Q, selector="e5_first")
    assert e.calls == 1 and e is memory.embedder
    assert info["top"] == info["chosen"][0] == 1
    assert len(set(info["chosen"])) == info["parts"]
    assert text == memory.show(info["chosen"])
    assert memory.read(Q) == control


def test_e5_rank_is_one_stable_promotion(memory):
    graph, search, _ = memory.rank(Q, "learned")
    memory.embedder.calls = 0
    actual, hybrid, meta = memory.rank(Q, "e5_first")
    assert memory.embedder.calls == 1
    assert actual == [1] + [i for i in graph if i != 1]
    assert hybrid == search and meta["top"] == 1


@pytest.mark.parametrize("policy", ["pair", "e5_first"])
def test_empty_budget_and_exclusions(memory, policy):
    assert not Memory(selector=policy, embedder=Embeddings()).read(Q)[0]
    assert not memory.read(Q, selector=policy, budget=1)[0]
    _, info = memory.read(Q, selector=policy, budget=50, exclude={1})
    assert info["tokens"] <= 50 and 1 not in info["chosen"]
    assert memory.cfg.budget == 1292
    if policy == "e5_first":
        assert info["chosen"][0] == 0


def test_pin_cannot_fit(memory):
    ids, details = _selection.pin(memory, [0], memory.embedder.query(Q), set(), 1)
    assert ids == [0] and not details["retained"]


@pytest.mark.parametrize(
    "question,probs",
    [
        ("Where did the guide live before?", [0, 0, 1, 0, 0]),
        (Q, [0, 0.29, 0.71, 0, 0]),
        (Q, [0, 0, 0.80, 0, 0.20]),
        (Q, [0, 0, 0, 1.0, 0]),
    ],
)
def test_pair_fallback(memory, monkeypatch, question, probs):
    monkeypatch.setattr(_selection, "_probabilities", lambda *a: np.asarray(probs))
    baseline = memory.read(question)
    text, info = memory.read(question, selector="pair")
    assert info["reason"] == "baseline"
    assert text == baseline[0] and info["chosen"] == baseline[1]["chosen"]


def test_pair_preserves_lead_and_distinct_turns(memory, monkeypatch):
    monkeypatch.setattr(_selection, "_probabilities", lambda *a: np.eye(5)[2])
    monkeypatch.setattr(_selection, "forest", lambda m, x: np.full(len(x), 1e5))
    v = memory.embedder.query(Q)
    ids, info = _selection.pair(memory, [0], Q, v, set(), 1292)
    assert ids == [0, 1] and info["reason"] == "pair"
    assert _selection.pair(memory, [0], Q, v, {1}, 1292)[0] == [0, 2]
    assert _selection.pair(memory, [0], Q, v, set(), 1)[0] == [0]


def test_frozen_models(memory, monkeypatch):
    q = memory.embedder.query(Q)
    p = _selection._probabilities(Q, q)
    assert len(p) == 5 and p.sum() == pytest.approx(1)
    monkeypatch.setattr(_selection, "_probabilities", lambda *a: np.eye(5)[2])
    memory.selector = "pair"
    _, info = memory.read(Q)
    assert info["original"] == memory.read(Q, selector="default")[1]["chosen"]
    assert info["reason"] in {"baseline", "pair"}
    assert info["original"][0] in info["chosen"]


def test_restore_on_failure(memory, monkeypatch):
    src = memory.embedder

    def error(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(_selection, "_probabilities", error)
    with pytest.raises(RuntimeError, match="interrupted"):
        memory.read(Q, selector="pair")
    assert memory.embedder is src


def test_invalid_selector(memory):
    with pytest.raises(ValueError, match="selector"):
        Memory(selector="triple")
    with pytest.raises(ValueError, match="selector"):
        memory.read(Q, selector="triple")
    with pytest.raises(ValueError, match="routed"):
        memory.read(Q, "lexical", selector="pair")
