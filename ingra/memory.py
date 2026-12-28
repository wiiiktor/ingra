"""One learned retrieval pass followed by question-dependent passage selection."""
from pathlib import Path

from .memgraph import GraphCfg, MemGraph, est_tokens, make_embedder
from .passage_filter import PassageFilter
from .question_walk import filter_packed

WEIGHTS = Path(__file__).with_name("weights")


class Memory(MemGraph):
    """Use one append-only memory per conversation. Access it sequentially."""

    default_mode = "routed"

    def __init__(self, budget=1292, *, device=None, checkpoint="transfer", embedder=None):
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

    def read(self, question, mode="routed", budget=None, exclude=None, *, date=""):
        """Return chronological text and metadata with the IDs in relevance order."""
        if mode != "routed":
            return super().read(question, mode, budget, exclude)
        if not self.parts:
            return "", dict(chosen=[], packed=[], parts=0, tokens=0)
        _, ranked = super().read(question, "learned", budget, exclude)
        _, keywords = super().read(question, "lexical", budget, exclude)
        ids = filter_packed(self.policy, self, question, date, ranked["chosen"], keywords["chosen"])["route"]
        text = self.show(ids)
        return text, dict(chosen=ids, packed=ranked["chosen"], seeds=ranked["seeds"],
                          parts=len(ids), tokens=est_tokens(text, self.cfg) if text else 0)
