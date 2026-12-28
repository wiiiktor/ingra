"""Ingra's memory with no LLM writing it: a deterministic graph of the conversation.

The model never has the conversation (or the work log) it is in in its context. Code, not a model, keeps every turn
in a graph, and the model reads from that graph when a message comes:

  write (no model)  every turn is kept word for word as one node, a long turn as several parts. Links:
                    next     each part to the one before and after it (the reply after a question, the next log step)
                    hub      each part to the rare words it shares with a few other parts (names, objects, places,
                             ids); parts that share a hub are two steps apart
                    similar  each part to its nearest parts elsewhere in the conversation (embeddings)
  read              hybrid search (BM25 + embeddings) picks seed parts; personalized PageRank (a random walk that keeps
                    jumping back to the seeds) spreads from them along the links, so parts that the search misses but
                    the seeds lead to rank too: the answer after a question, the same object mentioned months later.
                    The best parts that fit the budget are shown in conversation order, under their dates.
  chopper           optional: a 0.31B encoder that reads the question with many parts at once (chopper-rag). It
                    re-ranks the candidates ("graph+chopper"), or cuts them down to exact quotes ("graph+chops").

The same calls serve a live chat: `add` a turn when it happens, `read` for the next message. Nothing is ever removed
from the graph, and the same conversation always gives the same graph.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .encoder import words

MODES = ("lexical", "search", "graph", "graph+search", "graph+recent", "graph+chopper", "graph+chops", "search+chopper",
         "chopper+graph", "learned")


@dataclass
class GraphCfg:
    part_chars: int = 1200        # a part holds at most this many characters; a longer turn is split at paragraph or
    #                               sentence ends, so a fact deep in a long turn is a node of its own
    hub_frac: float = 0.02        # a word is a hub when 2 .. max(3, hub_frac * parts) parts share it
    hub_len: int = 3              # ... and it has at least this many characters
    knn: int = 3                  # similar links per part
    knn_min: float = 0.5          # ... only to parts at least this close (cosine)
    seeds: int = 20               # parts the walk starts from: the best of the hybrid search
    alpha: float = 0.5            # PageRank: the chance, at every step, to jump back to a seed
    iters: int = 30
    w_next: float = 1.0           # how a walk leaving a part splits between the kinds of links
    w_hub: float = 1.0
    w_sim: float = 1.0
    budget: int = 6000            # tokens of parts shown for one question
    pool: int = 60                # candidates the chopper re-reads
    # "graph+recent": the end of a conversation usually matters most (what was just said, the latest value of
    # something that changed). The newest parts up to recent_tokens (at most a quarter of the budget) are always
    # shown, and both the seed weights and the walk's scores are multiplied by 1 + recency * (position / parts), so
    # a match at the end of the conversation counts up to (1 + recency)^2 times one at the start
    recent_tokens: int = 400
    recency: float = 0.5
    unit: str = "turn"            # what a numbered unit is called on the page: "turn" (chat) or "step" (work log)
    chars_per_token: float = 3.3
    # mode "learned": stop reading once the parts shown carry this much of the learned walk's probability (0: fill
    # the whole budget). Small models answer better from less, cleaner text.
    read_mass: float = 0.0
    read_min: int = 300           # ... but read at least this many tokens
    widen: int = 0                # every part read brings up to this many turns before it (same session): a small
    #                               model needs the question an answer replies to, not only the answer


@dataclass
class Part:
    i: int                        # position in the conversation
    turn: int                     # the turn (or log step) it belongs to
    k: int                        # part k of n of that turn
    n: int
    session: int
    head: str                     # "Session 3 · 8 May 2023": shown once above the session's parts ("" = none)
    who: str                      # "user", "assistant", a speaker's name, or "" for a log step
    text: str


def est_tokens(text: str, cfg: GraphCfg) -> int:
    return int(len(text) / cfg.chars_per_token) + 1


def alternate(a: list[int], b: list[int]) -> list[int]:
    """Two rankings taken in turn, each id once: a[0], b[0], a[1], b[1], ... (an id already taken is skipped)."""
    out, seen = [], set()
    for pair in zip(a, b):
        for i in pair:
            if i not in seen:
                seen.add(i)
                out.append(i)
    longer = a if len(a) > len(b) else b
    out += [i for i in longer[min(len(a), len(b)):] if i not in seen]
    return out


def split_parts(text: str, n: int) -> list[str]:
    """Cut `text` into pieces of at most n characters, at a paragraph, line or sentence end when there is one in the
    second half of the piece, else at a space; joined again they give the text back exactly."""
    out, rest = [], text
    while len(rest) > n:
        cut = -1
        for pat in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
            j = rest.rfind(pat, n // 2, n)
            if j > 0:
                cut = j + len(pat)
                break
        cut = cut if cut > 0 else n
        out.append(rest[:cut])
        rest = rest[cut:]
    if rest or not out:
        out.append(rest)
    return out


class MemGraph:
    """The memory of one conversation. `embedder` has docs(texts) -> unit row vectors and query(text) -> one unit
    vector (LocalEmbedder, ApiEmbedder); `chopper` is a chopper_rag.Chopper, needed only for the chopper modes."""

    def __init__(self, embedder, cfg: GraphCfg | None = None, chopper=None):
        self.embedder, self.cfg, self.chopper = embedder, cfg or GraphCfg(), chopper
        self.parts: list[Part] = []
        self.vecs = np.zeros((0, 0), dtype=np.float32)
        self._docs: list[list[str]] = []      # words of every part, for BM25 and the hubs
        self._dirty = True
        self.hubs: dict[str, list[int]] = {}
        self.sim: list[list[tuple[int, float]]] = []
        self._walk = None                     # transition arrays of the walk (src, dst, prob, nodes)
        self._bm25 = None                     # BM25's inverted index (postings, part lengths, mean length)

    # ------------------------------------------------------------------ write
    def add(self, turn: int, text: str, session: int = 0, head: str = "", who: str = "") -> list[int]:
        """Keep one turn word for word; returns the ids of its parts. No model writes anything."""
        pieces = split_parts(text, self.cfg.part_chars)
        ids = []
        for k, p in enumerate(pieces, 1):
            part = Part(len(self.parts), turn, k, len(pieces), session, head, who, p)
            self.parts.append(part)
            self._docs.append(words(p))
            ids.append(part.i)
        self._dirty = True
        return ids

    def _index(self) -> None:
        """Embeddings of the new parts, then hubs, similar links and the walk (recomputed whenever parts were added:
        a word stops being rare as it spreads)."""
        if not self._dirty:
            return
        C, n = self.cfg, len(self.parts)
        have = len(self.vecs) if self.vecs.size else 0
        if have < n and self.embedder is not None:              # no embedder: BM25 seeds, no similar links
            new = np.asarray(self.embedder.docs([self._embed_text(p) for p in self.parts[have:]]), dtype=np.float32)
            self.vecs = new if have == 0 else np.concatenate([self.vecs, new])
        df = Counter(w for d in self._docs for w in set(d))
        top = max(3, int(C.hub_frac * n))
        hubs = defaultdict(list)
        for i, d in enumerate(self._docs):
            for w in set(d):
                if 2 <= df[w] <= top and len(w) >= C.hub_len and not w.isdigit():
                    hubs[w].append(i)
        self.hubs = dict(hubs)
        self.sim = [[] for _ in range(n)]
        if n > 2 and self.vecs.size:
            k = min(C.knn, n - 1)
            for lo in range(0, n, 1024):
                s = self.vecs[lo:lo + 1024] @ self.vecs.T
                for r in range(s.shape[0]):
                    i = lo + r
                    s[r, max(0, i - 1):i + 2] = -1         # itself and its neighbours (linked by next already)
                    j = np.argpartition(-s[r], k)[:k]
                    self.sim[i] = sorted(((int(x), float(s[r, x])) for x in j if s[r, x] >= C.knn_min),
                                         key=lambda t: -t[1])
        self._walk = self._transitions()
        self._bm25 = self._postings()
        self._dirty = False

    def _postings(self):
        """BM25's inverted index: for every word, the parts holding it and how often. A query then touches only the
        parts that share a word with it, so a conversation of 50,000 parts is searched in milliseconds (scores are
        exactly those of search.bm25)."""
        post: dict[str, tuple[list[int], list[int]]] = defaultdict(lambda: ([], []))
        for i, d in enumerate(self._docs):
            for w, c in Counter(d).items():
                ids, tf = post[w]
                ids.append(i)
                tf.append(c)
        lens = np.array([len(d) for d in self._docs], dtype=np.float64)
        avg = sum(len(d) for d in self._docs) / len(self._docs) if self._docs else 1.0     # as search.bm25 sums it
        return {w: (np.array(ids), np.array(tf, dtype=np.float64)) for w, (ids, tf) in post.items()}, lens, avg

    def _bm25_scores(self, query: list[str], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
        post, lens, avg = self._bm25
        n, out = len(self.parts), np.zeros(len(self.parts))
        for t in set(query):
            if t not in post:
                continue
            ids, tf = post[t]
            idf = math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            out[ids] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[ids] / (avg or 1.0)))
        return out

    @staticmethod
    def _embed_text(p: Part) -> str:
        return f"{p.who}: {p.text}" if p.who else p.text

    def _transitions(self):
        """Where a walk goes from each node, with what chance: from a part, w_next / w_hub / w_sim split between the
        kinds of links it has (a rarer hub gets more), from a hub evenly to its parts."""
        C, n = self.cfg, len(self.parts)
        hub_ids = {w: n + j for j, w in enumerate(self.hubs)}
        src, dst, pr = [], [], []
        weight = {"next": C.w_next, "sim": C.w_sim, "hub": C.w_hub}
        for p in self.parts:
            i = p.i
            groups = {"next": [(j, 1.0) for j in (i - 1, i + 1) if 0 <= j < n and self.parts[j].session == p.session],
                      "sim": self.sim[i],
                      "hub": [(hub_ids[w], 1.0 / math.log(1 + len(self.hubs[w]))) for w in set(self._docs[i])
                              if w in hub_ids]}
            total = sum(weight[k] for k, v in groups.items() if v)
            for k, v in groups.items():
                s = sum(w for _, w in v)
                for t, w in v:
                    src.append(i)
                    dst.append(t)
                    pr.append(weight[k] / total * w / s)
        for w, members in self.hubs.items():
            for t in members:
                src.append(hub_ids[w])
                dst.append(t)
                pr.append(1.0 / len(members))
        return (np.asarray(src, dtype=np.int64), np.asarray(dst, dtype=np.int64), np.asarray(pr, dtype=np.float64),
                n + len(hub_ids))

    # ------------------------------------------------------------------ read
    def search(self, question: str) -> np.ndarray:
        """Hybrid search over the parts: reciprocal-rank fusion of BM25 and embedding similarity."""
        self._index()
        n = len(self.parts)
        if not n:
            return np.zeros(0)
        lex = self._bm25_scores(words(question))
        sem = self.vecs @ np.asarray(self.embedder.query(question), dtype=np.float32) if self.vecs.size else np.zeros(n)
        out = np.zeros(n)
        for sc in (lex, sem):
            if sc.max() == sc.min():
                continue
            rank = np.empty(n)
            rank[np.argsort(-sc, kind="stable")] = np.arange(n)
            out += 1.0 / (61 + rank)
        if not self.vecs.size:                       # BM25 alone: a part with none of the question's words scores 0
            out[lex <= 0] = 0.0
        return out

    def spread(self, seed: np.ndarray) -> np.ndarray:
        """Personalized PageRank over parts and hubs from the seed weights; the score of every part."""
        self._index()
        C, n = self.cfg, len(self.parts)
        src, dst, pr, m = self._walk
        p0 = np.zeros(m)
        p0[:n] = seed
        if p0.sum() <= 0:
            return np.zeros(n)
        p0 /= p0.sum()
        r = p0.copy()
        for _ in range(C.iters):
            nxt = np.bincount(dst, weights=r[src] * pr, minlength=m)
            r = C.alpha * p0 + (1 - C.alpha) * nxt
        return r[:n]

    def rank(self, question: str, mode: str = "graph") -> tuple[list[int], list[int], dict]:
        """(part ids best first, the search order, info). mode "search": the hybrid search alone; "graph": the walk
        from its best seeds; "graph+search": the walk's ranking and the search's taken in turn (the walk gathers
        around its best seeds, the search keeps separate hits: questions whose evidence lies in unrelated turns need
        both); "graph+recent": the walk, later parts weighted up; "graph+chopper": the walk's best `pool` parts
        re-ranked by the chopper."""
        C = self.cfg
        if mode == "lexical":
            self._index()
            bm = self._bm25_scores(words(question))
            order = np.argsort(-bm, kind="stable").tolist()
            return order, order, {}
        s = self.search(question)
        if not len(s):
            return [], [], {}
        by_search = [int(x) for x in np.argsort(-s, kind="stable")]
        if mode == "search":
            return by_search, by_search, {}
        if mode in ("search+chopper", "chopper+graph"):   # the chopper re-reads the search's best `pool` parts
            pool = [i for i in by_search[: C.pool] if s[i] > 0] or by_search[: C.pool]
            got = self.chopper.rerank(question, [self._show_one(self.parts[i]) for i in pool],
                                      retriever_scores=[float(s[i]) for i in pool])
            by_search = [pool[j] for j, _ in got] + [i for i in by_search if i not in set(pool)]
            if mode == "search+chopper":
                return by_search, by_search, {}
            s = np.zeros(len(s))                          # the walk starts from the chopper's order
            s[by_search[: C.seeds]] = 1.0
        seeds = [i for i in by_search[: C.seeds] if s[i] > 0]      # (with embeddings every part scores above 0)
        w = np.zeros(len(s))
        w[seeds] = 1.0 / (1 + np.arange(len(seeds)))
        late = 1.0 + C.recency * np.arange(len(s)) / max(1, len(s) - 1) if mode == "graph+recent" else None
        if late is not None:                         # later seeds start with more weight, and later parts score more
            w = w * late
        r = self.spread(w)
        if late is not None:
            r = r * late
        ranked = [int(x) for x in np.argsort(-r, kind="stable")]
        if mode == "learned":                        # the link-head walk (ingra.linkheads), given the hand walk too
            ranked = self.walker.rank(self, question, s, ranked)
        if mode == "graph+search":                   # no score compares the two, so they take turns
            ranked = alternate(ranked, by_search)
        if mode == "graph+chopper":
            pool = ranked[: C.pool]
            got = self.chopper.rerank(question, [self._show_one(self.parts[i]) for i in pool],
                                      retriever_scores=[float(r[i]) for i in pool])
            ranked = [pool[j] for j, _ in got] + ranked[C.pool:]
        return ranked, by_search, {"seeds": seeds}

    def read(self, question: str, mode: str = "graph", budget: int | None = None,
             exclude: set[int] | None = None) -> tuple[str, dict]:
        """What the model sees for a question: the best parts that fit the budget (default cfg.budget), in
        conversation order (or, mode "graph+chops", the chopper's exact quotes from the walk's best candidates).
        `exclude`: parts already shown (a second, larger read adds only new parts after the first one, so the model's
        cache of the first read is kept). Returns (text, info)."""
        C = self.cfg
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if (budget is not None and budget != C.budget) or exclude:
            saved, C.budget = C.budget, budget if budget is not None else C.budget
            self._skip = set(exclude or ())
            try:
                return self.read(question, mode)
            finally:
                C.budget, self._skip = saved, set()
        ranked, by_search, info = self.rank(question, "graph" if mode == "graph+chops" else mode)
        if mode == "graph+chops":
            out = self._read_chops(question, ranked[: C.pool], info)
            if out is not None:
                return out
            ranked, by_search, info = self.rank(question, "graph+chopper")
        chosen, used = [], 0
        skip = getattr(self, "_skip", set())
        if mode == "graph+recent" and not skip:      # the newest parts first, whatever they match
            for i in range(len(self.parts) - 1, -1, -1):
                k = est_tokens(self._show_one(self.parts[i]), C)
                if used + k > min(C.recent_tokens, C.budget // 4):     # at most a quarter of the budget
                    break
                chosen.append(i)
                used += k
            info["recent"] = len(chosen)
        prob = getattr(getattr(self, "walker", None), "last_prob", None) if mode == "learned" else None
        mass = 0.0
        for i in ranked:
            if i in skip or i in chosen:
                continue
            if C.read_mass and prob is not None and mass >= C.read_mass and used >= C.read_min:
                break
            group = [i]
            for j in range(i - 1, i - 1 - C.widen, -1):
                if j < 0 or self.parts[j].session != self.parts[i].session or j in chosen or j in skip:
                    break
                group.insert(0, j)
            k = sum(est_tokens(self._show_one(self.parts[j]), C) for j in group)
            if used + k > C.budget:
                if len(group) == 1:
                    continue
                group = [i]
                k = est_tokens(self._show_one(self.parts[i]), C)
                if used + k > C.budget:
                    continue
            chosen.extend(group)
            used += k
            if prob is not None:
                mass += sum(prob[j] for j in group)
        top = set(by_search[: len(chosen)])
        # how many shown parts the search alone would not have shown: what the walk (or the chopper) added
        info.update(parts=len(chosen), tokens=used, not_by_search=sum(i not in top for i in chosen), chosen=chosen)
        return self.show(chosen), info

    def _read_chops(self, question: str, pool: list[int], info: dict) -> tuple[str, dict] | None:
        res = self.chopper.run(question, [self.parts[i].text for i in pool])
        by: dict[int, list[str]] = defaultdict(list)
        for c in res.chops:
            by[pool[c.passage_index]].append(c.text.strip())
        if not by:                                   # nothing kept: the caller shows the best candidates instead
            return None
        lines, last = [], None
        for i in sorted(by):
            p = self.parts[i]
            if p.session != last and p.head:
                lines.append(f"\n### {p.head}")
                last = p.session
            lines.append(self._label(p) + " … ".join(by[i]))
        text = "\n".join(lines).strip()
        info.update(parts=len(by), tokens=est_tokens(text, self.cfg), chosen=sorted(by))
        return text, info

    # ------------------------------------------------------------------ show
    def _label(self, p: Part) -> str:
        part = f", part {p.k} of {p.n}" if p.n > 1 else ""
        return f"[{self.cfg.unit} {p.turn}{part}] {p.who + ': ' if p.who else ''}"

    def _show_one(self, p: Part) -> str:
        return (f"{p.head} · " if p.head else "") + self._label(p) + p.text

    def show(self, ids: list[int]) -> str:
        """Parts in conversation order, under the head (date) of their session."""
        lines, last = [], None
        for i in sorted(ids):
            p = self.parts[i]
            if p.session != last and p.head:
                lines.append(f"\n### {p.head}")
                last = p.session
            lines.append(self._label(p) + p.text)
        return "\n".join(lines).strip()

    def full(self) -> tuple[str, dict]:
        """The whole conversation, every part in order: the fallback when no smaller read is enough."""
        ids = list(range(len(self.parts)))
        text = self.show(ids)
        return text, {"parts": len(ids), "tokens": est_tokens(text, self.cfg), "chosen": ids, "full": True}

    def tokens(self) -> int:
        return sum(est_tokens(self._label(p) + p.text, self.cfg) for p in self.parts)

    def stats(self) -> dict:
        self._index()
        return {"parts": len(self.parts), "turns": len({p.turn for p in self.parts}), "hubs": len(self.hubs),
                "hub_links": sum(len(v) for v in self.hubs.values()),
                "similar_links": sum(len(v) for v in self.sim),
                "next_links": sum(1 for a, b in zip(self.parts, self.parts[1:]) if a.session == b.session)}

    def snapshot(self, max_text: int = 400) -> dict:
        """The graph for the page: parts (text cut to max_text), hubs and similar links."""
        self._index()
        return {"parts": [{"i": p.i, "turn": p.turn, "k": p.k, "n": p.n, "session": p.session, "head": p.head,
                           "who": p.who, "text": p.text[:max_text]} for p in self.parts],
                "hubs": self.hubs, "similar": [[(j, round(s, 3)) for j, s in v] for v in self.sim]}


def make_embedder(name: str = "e5-small", device: str | None = None):
    if name in ("", "none"):
        return None
    if name == "e5-small":
        from .lazy_embedder import LazyE5
        return LazyE5(device=device)
    raise ValueError("Choose e5-small or none, or supply an embedder to MemGraph.")
