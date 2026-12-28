"""Link heads: a learned, question-dependent walk (docs/METHOD.md).

H heads each define a kind of link between parts: a low-rank bilinear score of the two part vectors, a learned bias
for the distance in turns (bucketed, both directions), weights for shared rare words, same speaker, same session, and
how much the target part matches the question. From the search's seeds the walk takes two exact steps; a gate on the
question mixes the heads; the read ranks parts by a learned mixture of the search and the two steps.
"""
import math
import torch
from torch import nn

BUCKETS = [1, 2, 4, 8, 16, 64, 10 ** 9]          # |offset| <= 1, <= 2, <= 4 ... ; both signs -> 14 buckets


def offset_bucket(d: torch.Tensor) -> torch.Tensor:
    a = d.abs()
    b = torch.zeros_like(a)
    for k, lim in enumerate(BUCKETS[:-1]):
        b += (a > lim).long()
    return b + (d > 0).long() * len(BUCKETS)


class LinkHeads(nn.Module):
    def __init__(self, dim: int = 384, heads: int = 48, rank: int = 16, seeds: int = 20, hop2: int = 50,
                 words: bool = False, word_knn: int = 5, set_layers: int = 0, set_k: int = 100):
        super().__init__()
        self.set_layers, self.set_k = set_layers, set_k
        if set_layers:
            self.reader = SetReader(dim, layers=set_layers)
        self.H, self.r, self.seeds, self.hop2, self.words, self.word_knn = heads, rank, seeds, hop2, words, word_knn
        nf = 6 if words else 4
        if words:
            # word-level parameters: every rare word that links parts gets its own weight, computed from its vector
            # and its rarity (so a name, a date, an object or a vague word weigh differently); and a soft link
            # between parts whose rare words are different but close (dog / puppy) - a learned word-to-word matrix
            self.u = nn.Linear(dim, 1)
            self.a = nn.Parameter(torch.tensor(1.0))
            self.theta = nn.Parameter(torch.tensor(0.7))
            self.lam = nn.Parameter(torch.tensor(0.5))
            nn.init.zeros_(self.u.weight)
        self.Q = nn.Linear(dim, heads * rank, bias=False)
        self.K = nn.Linear(dim, heads * rank, bias=False)
        self.off = nn.Parameter(torch.zeros(heads, 2 * len(BUCKETS)))
        self.w = nn.Parameter(torch.zeros(heads, nf))       # shared rare words, same speaker, same session, q-match
        #                                                     (+ learned word links, soft word links)
        self.gate = nn.Linear(dim, heads)
        self.mix = nn.Linear(dim, 4)                        # search, hand walk, step 1, step 2
        self.tau = nn.Parameter(torch.tensor(30.0))         # sharpness of the search distribution
        self.wtau = nn.Parameter(torch.tensor(20.0))        # how fast the hand walk's order decays
        nn.init.normal_(self.Q.weight, std=0.02); nn.init.normal_(self.K.weight, std=0.02)
        nn.init.zeros_(self.gate.weight); nn.init.zeros_(self.mix.weight)

    def prepare(self, c: dict, device) -> dict:
        """Per conversation: vectors, metadata, and the rare words two parts share. With the hub lists (hub_idx /
        hub_ptr / hub_idf) the shared-word matrix stays sparse and only the rows a step needs are computed, so a
        10M-token conversation (55k parts) fits; old data (shared_ij pairs) uses a dense matrix."""
        v = c["vecs"].float().to(device)
        n = len(v)
        P = {"v": v, "n": n, "turn": c["turn"].to(device), "spk": c["speaker"].to(device),
             "sess": c["session"].to(device)}
        W = len(c["hub_idf"]) if "hub_idf" in c else 0
        if "hub_idx" in c:
            ptr = c["hub_ptr"]
            col = torch.repeat_interleave(torch.arange(W), ptr[1:] - ptr[:-1])
            idx = torch.stack([c["hub_idx"], col]).to(device)
            B = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1], device=device), (n, max(W, 1))).coalesce()
            idf = c["hub_idf"].to(device) if W else torch.zeros(1, device=device)
            P.update(B=B, Bc=B.to_sparse_csr(), hidf=idf, W=max(W, 1))
        else:
            S = torch.zeros(n, n, device=device)
            if len(c["shared_ij"]):
                ij = c["shared_ij"].to(device)
                S[ij[:, 0], ij[:, 1]] = c["shared_w"].to(device)
            P["Sd"] = torch.log1p(S)
        if self.words and W:
            hv = torch.nn.functional.normalize(c["hub_vec"].float().to(device), dim=-1)
            k = min(self.word_knn, W - 1)
            if k > 0:
                rows, cols, sims = [], [], []
                for lo in range(0, W, 2048):
                    sim = hv[lo:lo + 2048] @ hv.T
                    sim[torch.arange(len(sim)), torch.arange(lo, lo + len(sim))] = -1
                    val, ind = sim.topk(k, dim=-1)
                    rows.append(torch.arange(lo, lo + len(sim), device=device).repeat_interleave(k))
                    cols.append(ind.flatten()); sims.append(val.flatten())
                P["wk"] = (torch.cat(rows), torch.cat(cols), torch.cat(sims))
            P["hv"] = hv
        return P

    @staticmethod
    def _rows(P: dict, src: torch.Tensor) -> torch.Tensor:
        """Dense rows of the part-by-word incidence matrix for parts `src`."""
        return P["B"].index_select(0, src).to_dense()

    def S_rows(self, P: dict, src: torch.Tensor) -> torch.Tensor:
        """log(1 + summed IDF of the rare words shared) from parts `src` to every part."""
        if "Sd" in P:
            return P["Sd"][src]
        X = self._rows(P, src) * P["hidf"]                                       # s, W
        return torch.log1p(torch.sparse.mm(P["Bc"], X.T).T)                    # s, n

    def word_links(self, P: dict, src: torch.Tensor) -> torch.Tensor:
        """Learned links through rare words, from parts `src` to all parts: exact shared words weighted per word,
        plus close words weighted by their similarity above a learned threshold."""
        if "hv" not in P:
            return torch.zeros(len(src), P["n"], device=P["v"].device)
        wt = torch.nn.functional.softplus(self.u(P["hv"]).squeeze(-1) + self.a * P["hidf"])        # W
        Bs = self._rows(P, src)                                                                    # s, W
        X = Bs * wt
        if "wk" in P:
            r, c, sim = P["wk"]
            val = torch.relu(sim - self.theta) * self.lam * torch.sqrt(wt[r] * wt[c] + 1e-9)
            K = torch.sparse_coo_tensor(torch.stack([r, c]), val, (P["W"], P["W"]))
            X = X + torch.sparse.mm(K.t(), Bs.t()).t()
        return torch.sparse.mm(P["Bc"], X.T).T                                                     # s, n

    def step(self, P: dict, src: torch.Tensor, w_src: torch.Tensor, qv: torch.Tensor, g: torch.Tensor):
        """From parts `src` (weights w_src, summing to their mass) one step through the gated heads: a distribution
        mass over all parts."""
        v, n = P["v"], P["n"]
        q = self.Q(v[src]).view(len(src), self.H, self.r)                       # s, H, r
        k = self.K(v).view(n, self.H, self.r)                                   # n, H, r
        sc = torch.einsum("shr,nhr->hsn", q, k) / math.sqrt(self.r)             # H, s, n
        d = P["turn"][None, :] - P["turn"][src][:, None]                        # s, n
        sc = sc + self.off[:, offset_bucket(d)]                                 # H, s, n
        fl = [self.S_rows(P, src), (P["spk"][src][:, None] == P["spk"][None, :]).float(),
              (P["sess"][src][:, None] == P["sess"][None, :]).float(), (v @ qv)[None, :].expand(len(src), n)]
        if self.words:
            wl = self.word_links(P, src)
            fl += [torch.log1p(wl), (wl > 0).float()]
        feats = torch.stack(fl, -1)                                             # s, n, 4 (+2)
        sc = sc + torch.einsum("snf,hf->hsn", feats, self.w)
        sc = sc.masked_fill((src[:, None] == torch.arange(n, device=v.device)[None, :])[None], -1e4)
        T = sc.softmax(-1)                                                      # H, s, n
        return torch.einsum("h,s,hsn->n", g, w_src, T)

    def forward(self, P: dict, qv: torch.Tensor, search: torch.Tensor, walk: torch.Tensor | None = None) -> torch.Tensor:
        """Log-probability of every part being evidence."""
        p_search = (self.tau * search / (search.max() + 1e-9)).softmax(-1)
        order = torch.argsort(search, descending=True)
        src = order[: self.seeds]
        w0 = 1.0 / (1 + torch.arange(len(src), device=src.device, dtype=torch.float))
        w0 = w0 / w0.sum()
        g = self.gate(qv).softmax(-1)
        p1 = self.step(P, src, w0, qv, g)
        src2 = torch.topk(p1.detach(), min(self.hop2, P["n"])).indices
        p2 = self.step(P, src2, p1[src2] / (p1[src2].sum() + 1e-9), qv, g)
        m = self.mix(qv).softmax(-1)
        p_walk = torch.zeros_like(p1)
        if walk is not None:                                # the hand walk's order, as a distribution
            p_walk[walk] = (-torch.arange(len(walk), device=walk.device, dtype=torch.float) / self.wtau.abs()).softmax(-1)
        lp = torch.log(m[0] * p_search + m[1] * p_walk + m[2] * p1 + m[3] * p2 + 1e-9)
        if not self.set_layers:
            return lp
        k = min(self.set_k, P["n"])
        cand = torch.topk(lp.detach(), k).indices                              # the walk's best parts
        srank = torch.empty_like(search); srank[order] = torch.arange(len(search), device=search.device,
                                                                      dtype=search.dtype)
        wrank = torch.full_like(search, float(len(search)))
        if walk is not None:
            wrank[walk] = torch.arange(len(walk), device=walk.device, dtype=search.dtype)
        P["Srows"] = lambda idx: self.S_rows(P, idx)
        delta = self.reader(P, cand, qv, lp, srank, wrank)
        out = lp.clone()
        out[cand] = lp[cand] + delta
        return out.log_softmax(-1)


class SetReader(nn.Module):
    """The walk-transformer: the walk's best parts as tokens (plus the question), attending to each other with
    learned biases for their distance in turns, shared rare words, same session and same speaker; it re-scores
    every part knowing what else would be read, so it can prefer a part that completes another."""

    def __init__(self, dim: int = 384, d: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.h, self.d = heads, d
        self.inp = nn.Linear(dim, d)
        self.feat = nn.Linear(6, d)
        self.qtok = nn.Linear(dim, d)
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers))
        self.o = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.ff = nn.ModuleList(nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
                                for _ in range(layers))
        self.n1 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.n2 = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.off = nn.Parameter(torch.zeros(layers, heads, 2 * len(BUCKETS)))
        self.rel = nn.Parameter(torch.zeros(layers, heads, 3))              # shared rare words, session, speaker
        self.out = nn.Linear(d, 1)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, P, cand, qv, lp, srank, wrank):
        v = P["v"][cand]
        k = len(cand)
        f = torch.stack([lp[cand], torch.log1p(srank[cand]), torch.log1p(wrank[cand]), v @ qv,
                         P["turn"][cand].float() / (P["turn"].max().float() + 1),
                         (P["sess"][cand] == P["sess"][cand[0]]).float()], -1)
        x = torch.cat([self.qtok(qv)[None], self.inp(v) + self.feat(f)])               # k+1, d
        d_ = P["turn"][cand][None, :] - P["turn"][cand][:, None]
        rel = torch.stack([P["Srows"](cand)[:, cand], (P["sess"][cand][:, None] == P["sess"][cand][None]).float(),
                           (P["spk"][cand][:, None] == P["spk"][cand][None]).float()], -1)       # k, k, 3
        ob = offset_bucket(d_)
        for L in range(len(self.qkv)):
            q, kk, vv = self.qkv[L](self.n1[L](x)).view(k + 1, 3, self.h, self.d // self.h).unbind(1)
            att = torch.einsum("ihd,jhd->hij", q, kk) / math.sqrt(self.d // self.h)          # h, k+1, k+1
            bias = self.off[L][:, ob] + torch.einsum("ijf,hf->hij", rel, self.rel[L])         # h, k, k
            att = att.clone()
            att[:, 1:, 1:] = att[:, 1:, 1:] + bias
            y = torch.einsum("hij,jhd->ihd", att.softmax(-1), vv).reshape(k + 1, self.d)
            x = x + self.o[L](y)
            x = x + self.ff[L](self.n2[L](x))
        return self.out(x[1:]).squeeze(-1)


def from_graph(g, with_words: bool = False) -> dict:
    """The per-conversation inputs (turns, speakers, embeddings and word hubs) from a live MemGraph: hub lists, not pairs,
    so a graph of 55k parts fits."""
    import numpy as np
    n = len(g.parts)
    words = sorted(g.hubs)
    idx, ptr = [], [0]
    for w in words:
        idx.extend(g.hubs[w]); ptr.append(len(idx))
    who = {}
    out = {"vecs": torch.tensor(np.asarray(g.vecs)), "turn": torch.tensor([p.turn for p in g.parts]),
           "session": torch.tensor([p.session for p in g.parts]),
           "speaker": torch.tensor([who.setdefault(p.who, len(who)) for p in g.parts]),
           "hub_idx": torch.tensor(idx, dtype=torch.long), "hub_ptr": torch.tensor(ptr, dtype=torch.long),
           "hub_idf": torch.tensor([math.log(n / len(g.hubs[w])) for w in words], dtype=torch.float32)}
    if with_words:
        out["hub_vec"] = torch.tensor(np.asarray(g.embedder._run(words) if words else np.zeros((0, g.vecs.shape[1]))),
                                      dtype=torch.float32)
    return out


class Walker:
    """A trained LinkHeads behind MemGraph: rank(g, question, search scores, hand-walk order) -> part ids."""

    def __init__(self, path: str, device: str = "cpu"):
        import numpy as np
        with np.load(path, allow_pickle=False) as archive:
            weights = {k: torch.from_numpy(archive[k]) for k in archive.files}
        self.model = LinkHeads(heads=48, rank=16, words=False, set_layers=0).to(device).eval()
        self.model.load_state_dict(weights)
        self.device, self._key, self._P = device, None, None

    def rank(self, g, question: str, search, walk: list[int] | None) -> list[int]:
        key = (g, len(g.parts))
        if key != self._key:
            self._P, self._key = self.model.prepare(from_graph(g, self.model.words), self.device), key
        with torch.no_grad():
            qv = torch.tensor(g.embedder.query(question), dtype=torch.float32, device=self.device)
            lp = self.model(self._P, qv, torch.tensor(search, dtype=torch.float32, device=self.device),
                            None if walk is None else torch.tensor(walk, device=self.device))
        self.last_prob = lp.exp().cpu().tolist()           # per part, for a read that stops at enough mass
        return torch.argsort(lp, descending=True).tolist()  # a single device-to-host copy
