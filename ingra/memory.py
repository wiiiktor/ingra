"""One learned retrieval pass followed by question-dependent passage selection."""
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from .memgraph import GraphCfg, MemGraph, est_tokens, make_embedder
from .passage_filter import PassageFilter
from .question_walk import filter_packed

WEIGHTS = Path(__file__).with_name("weights")


def _selector(value):
    if value not in ("default", "pair", "e5_first"):
        raise ValueError("Choose default, pair or e5_first for selector")
    return value


class _QueryCache:
    """Share one query embedding across search, routing and optional selection."""

    def __init__(self, source):
        self.source = source
        self.query = lru_cache(maxsize=1)(source.query)

    def __getattr__(self, name):
        return getattr(self.source, name)


class Memory(MemGraph):
    """Use one append-only memory per conversation. Access it sequentially."""

    default_mode = "routed"

    def __init__(self, budget=1292, *, device=None, checkpoint="transfer", embedder=None, selector="default"):
        self.selector = _selector(selector)
        if checkpoint not in {"transfer", "fold0", "fold1"}:
            raise ValueError("Choose transfer, fold0 or fold1")
        if not isinstance(budget, int) or budget < 1:
            raise ValueError("The estimated token budget must be positive")
        from .linkheads import Walker
        if embedder is None:
            embedder = make_embedder("e5-small", device)
        super().__init__(embedder, GraphCfg(budget=budget))
        self.walker = Walker(str(WEIGHTS / (checkpoint + ".npz")))
        self.policy = PassageFilter(WEIGHTS / "policy.npz")

    @contextmanager
    def _cached_query(self):
        original = self.embedder
        try:
            self.embedder = _QueryCache(original)
            yield
        finally:
            self.embedder = original

    def rank(self, question, mode="graph"):
        """Use mode='e5_first' for the learned ranking with the best vector hit first."""
        if mode != "e5_first" or not self.parts:
            return super().rank(question, "learned" if mode == "e5_first" else mode)
        with self._cached_query():
            ids, search, info = super().rank(question, "learned")
            vector = np.asarray(self.embedder.query(question), dtype=np.float32)
            top = int(np.argmax(self.vecs @ vector))
            return [top] + [i for i in ids if i != top], search, dict(info, top=top)

    def read(self, question, mode="routed", budget=None, exclude=None, *, date="", selector=None):
        """Return chronological text and IDs in priority order.

        Routed reads accept an optional selector override for this call. Explicit
        graph/search modes keep their own selection behavior.
        """
        policy = _selector(self.selector if selector is None else selector)
        if mode != "routed":
            if selector is not None:
                raise ValueError("selector applies to routed reads only")
            return super().read(question, mode, budget, exclude)
        if not self.parts:
            return "", dict(chosen=[], packed=[], parts=0, tokens=0)
        if policy == "default":
            return self._routed(question, budget, exclude, date)

        from ._selection import pair, pin

        limit = self.cfg.budget if budget is None else budget
        skipped = set(exclude or ())
        with self._cached_query():
            text, meta = self._routed(question, limit, skipped, date)
            base = meta["chosen"]
            if not base:
                return text, dict(meta, original=[], reason="empty")
            vector = np.asarray(self.embedder.query(question), dtype=np.float32)
            if policy == "pair":
                ids, details = pair(self, base, question, vector, skipped, limit)
            else:
                ids, details = pin(self, base, vector, skipped, limit)
            if ids != base:
                text = self.show(ids)
            meta.update(details, original=base, chosen=ids, parts=len(ids),
                        tokens=est_tokens(text, self.cfg) if text else 0)
            return text, meta

    def _routed(self, question, budget, exclude, date):
        _, ranked = super().read(question, "learned", budget, exclude)
        _, keywords = super().read(question, "lexical", budget, exclude)
        ids = filter_packed(self.policy, self, question, date, ranked["chosen"], keywords["chosen"])["route"]
        text = self.show(ids)
        return text, dict(chosen=ids, packed=ranked["chosen"], seeds=ranked["seeds"],
                          parts=len(ids), tokens=est_tokens(text, self.cfg) if text else 0)
