"""Optional post-selection on a routed read. No outside calls or reader state."""

import re
from functools import lru_cache

import numpy as np

from ._pair_features import pair_features, question_features
from .memgraph import est_tokens
from .memory import WEIGHTS

TEMPORAL = re.compile(
    r"\b(current(?:ly)?|now|before|prior|used to|switched|original(?:ly)?|latest|previous(?:ly)?|instead|no longer|still|these days|changed|last time)\b",
    re.IGNORECASE,
)


def forest(a, x):
    rows = np.arange(a["left"].shape[0])[None, :]
    node = np.zeros((len(x), a["left"].shape[0]), np.int32)
    for _ in range(int(a["depth"])):
        f = a["feature"][rows, node]
        left = a["left"][rows, node]
        right = a["right"][rows, node]
        v = x[np.arange(len(x))[:, None], np.maximum(0, f)]
        node = np.where(f < 0, node, np.where(v <= a["threshold"][rows, node], left, right))
    return a["leaf"][rows, node].sum(1) * float(a["rate"]) + float(a["intercept"])


@lru_cache(maxsize=2)
def _load(name):
    with np.load(WEIGHTS / (name + ".npz"), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _probabilities(question, vector):
    """Class order is missing, single, linked, three and revision."""
    model = _load("count_model")
    f = question_features(question)
    y = model["offset"] + model["sem"] @ vector
    if f:
        y = y + model["lex"][:, list(f)] @ np.array(list(f.values()))
    y = np.exp(y - y.max())
    return y / y.sum()


def _fits(memory, ids, budget):
    size = sum(est_tokens(memory._show_one(memory.parts[i]), memory.cfg) for i in ids)
    return size <= budget and est_tokens(memory.show(ids), memory.cfg) <= budget


def _pool(memory, vector, excluded):
    order = np.argsort(-(memory.vecs @ vector), kind="stable")
    return [int(i) for i in order if i not in excluded]


def pin(memory, base, vector, excluded, budget):
    """Give the first eligible E5 hit priority, then retain other passages in order."""
    order = _pool(memory, vector, excluded)
    if not order or not _fits(memory, order[:1], budget):
        return base, {"reason": "budget", "retained": False}
    selected = order[:1]
    for i in base:
        if i != order[0] and _fits(memory, selected + [i], budget):
            selected.append(i)
    return selected, {"reason": "e5_first", "retained": True, "top": order[0]}


def pair(memory, base, question, vector, excluded, budget):
    """Keep the original read unless a confident, budgeted pair includes its lead."""
    prob = _probabilities(question, vector)
    fallback = {"reason": "baseline", "pair_probability": float(prob[2])}
    if prob.argmax() != 2 or prob[2] < 0.72 or prob[4] > 0.13 or TEMPORAL.search(question):
        return base, fallback

    pool = _pool(memory, vector, excluded)[:96]
    ids = list(dict.fromkeys(pool + list(base)))
    if len({memory.parts[i].turn for i in ids}) < 2:
        return base, fallback

    anchors = sorted(ids.index(i) for i in base)[:4]
    x = pair_features(question, vector, memory.vecs[ids], [memory.parts[i].text for i in ids], anchors)
    model = _load("links")
    scores = forest(model, x.reshape(-1, x.shape[-1]))
    for idx in np.argsort(-scores, kind="stable"):
        if scores[idx] < float(model["cut"]):
            break
        j, k = divmod(int(idx), len(ids))
        first, second = ids[anchors[j]], ids[k]
        if memory.parts[first].turn == memory.parts[second].turn or base[0] not in (first, second):
            continue
        if _fits(memory, [first, second], budget):
            return [first, second], {**fallback, "reason": "pair"}
    return base, fallback
