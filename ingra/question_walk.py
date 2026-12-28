"""Experimental second-hop routing for LinkHeads using the frozen passage router."""
from __future__ import annotations

import math

import numpy as np

from .passage_filter import question_features


def source_probability(policy, question, vector):
    """Estimate the need for multiple source turns from the question alone."""
    p = policy.params
    x = question_features(question, vector)
    logit = p["router"][0] @ x + p["intercept"][0]
    return float(1 / (1 + np.exp(-np.clip(logit, -30, 30))))


def routed_walk(model, prepared, qvec, search, walk, probability):
    """Return log probabilities with a question-specific second-step frontier.

    The caller must own this model exclusively during inference. A probability
    of 0.5 reproduces the fixed walk. The trained link parameters stay frozen.
    """
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("Expected probability between zero and one")
    if probability == 0.5:
        return model(prepared, qvec, search, walk)
    width = model.hop2
    adjustment = 3.0 * (probability - 0.5)

    def adjust_mix(_layer, _inputs, logits):
        return logits + logits.new_tensor([0, 0, 0, adjustment])

    hook = model.mix.register_forward_hook(adjust_mix)
    try:
        # The transfer checkpoint uses 50 candidates. Vary this from 8 to 92.
        model.hop2 = max(1, round(width * (0.16 + 1.68 * probability)))
        return model(prepared, qvec, search, walk)
    finally:
        model.hop2 = width
        hook.remove()


def filter_packed(policy, graph, question, date, packed_ids, lexical_ids):
    """Filter an existing MemGraph read with its indexed E5 vectors.

    Pass both rankings after trimming to the reader window. The return value
    contains IDs in retrieval order, ready for graph.show(). This function
    never deletes any graph nodes or re-embeds the passages.
    """
    from .passage_filter import Passage

    if not len(packed_ids):
        return {key: [] for key in ("exclude", "route", "answer", "short")}
    if graph.embedder is None or graph.vecs.shape[0] != len(graph.parts):
        raise ValueError("Expected an indexed graph with E5-small embeddings")
    ids = list(packed_ids)
    if any(i < 0 or i >= len(graph.parts) for i in ids):
        raise ValueError("Passage outside the indexed graph")
    parts = [graph.parts[i] for i in ids]
    candidates = [
        Passage(p.i, p.turn, p.session, p.who, p.head, graph._label(p) + p.text)
        for p in parts
    ]
    qvec = np.asarray(graph.embedder.query(question), dtype=np.float16).astype(float)
    docs = graph.vecs[ids].astype(np.float16).astype(float)
    if len(qvec) + 9 != policy.params["router"].shape[1]:
        raise ValueError("Query dimension does not match the filter checkpoint")
    return policy.select(question, date, qvec, candidates, docs, lexical_ids)
