"""Experimental, deletion-only selection after a frozen graph walk.

The filter gets the user's question, the packed passages, their original ranks,
and normalized embeddings. No answer key, benchmark category, or reader output
is accepted by the inference interface. Loading a policy requires only NumPy.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Passage:
    index: int
    turn: int
    session: int
    speaker: str
    date: str
    text: str


def _words(text):
    return re.findall(r"[^\W_]+", text.casefold())


def _grams(xs):
    return set(zip(xs, xs[1:]))


def _date(text):
    match = re.search(r"\b\d{4}/\d\d/\d\d\b", text)
    if not match:
        return None
    return datetime.strptime(match.group(), "%Y/%m/%d").toordinal()


def _softmax(x):
    weights = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return weights / weights.sum(axis=-1, keepdims=True)


def question_features(question, qvec):
    """The router sees the question alone. Scale unit vectors up for regularized fitting."""
    cues = [r"how (many|much|long|often)", r"total|combined|altogether|in all|both",
            r"\bwhen\b|\bdate\b|first|last|before|after|earlier|ago|later|between|since",
            r"days?|weeks?|months?|years?|hours?|minutes?",
            r"\byou\b|\byour\b|assistant|suggested|recommendation",
            r"right now|currently|current|latest|updated|recent|now\b",
            r"should|prefer|suggest|recommend|advice", r"\b(and|or|each)\b"]
    return np.r_[np.asarray(qvec, dtype=float)*8,
                 [float(bool(re.search(p, question.lower()))) for p in cues],
                 min(3.0, len(_words(question))/15)]


def features(question, date, qvec, passages, docs, lexical_ids):
    """One feature row per already selected passage, in selection order."""
    n = len(passages)
    if not n or len(docs) != n or len({p.index for p in passages}) != n:
        raise ValueError("Expected distinct passages with matching vectors")
    docs = np.asarray(docs, dtype=float)
    sim = docs @ np.asarray(qvec, dtype=float)
    anchor = docs @ docs[0]
    lex = {k: j for j, k in enumerate(lexical_ids)}
    lexical_anchor = min(range(n), key=lambda j: lex.get(passages[j].index, 100000))
    adjacent = docs @ docs.T
    np.fill_diagonal(adjacent, -1.0)
    words = [_words(p.text) for p in passages]
    sets = [set(w) for w in words]
    counts = Counter(w for s in sets for w in s)
    weight = {w: 1 + math.log((n+1)/(c+1)) for w, c in counts.items()}
    qw = _words(question)
    qs, qp = set(qw), _grams(qw)
    qnum = {w for w in qs if w.isdecimal()}
    weight_sum = max(1, sum(weight.get(w, 1 + math.log(n+1)) for w in qs))
    sessions = Counter(p.session for p in passages)
    turns = Counter(p.turn for p in passages)
    today = _date(date)
    origin = passages[0]
    dense_order = np.argsort(np.argsort(-sim, kind="stable"))
    result = []
    for j, p in enumerate(passages):
        shared = sets[j] & qs
        phrase = len(qp & _grams(words[j]))
        nums = {w for w in sets[j] if w.isdecimal()}
        when = _date(p.date)
        gap = abs(today-when) if today is not None and when is not None else 0
        bm = lex.get(p.index, -1)
        role = float(p.speaker.lower() == "assistant")
        result.append([
            1/(j+1), math.log1p(j), j/n, math.log1p(n), j == 0,
            bm >= 0, bm == 0, 0 if bm < 0 else 1/(1+bm),
            0 if bm < 0 else (bm-j)/n, dense_order[j]/n,
            sim[j], sim[j]-sim.max(), sim[j]-sim.mean(),
            anchor[j], docs[j] @ docs[lexical_anchor], max(0, adjacent[j].max()),
            role, math.log1p(len(words[j])), len(shared)/max(1,len(qs)),
            sum(weight[w] for w in shared)/weight_sum, phrase/max(1,len(qp)),
            sum(w in shared for w in words[j])/max(1,len(words[j])),
            len(sets[j]-qs)/max(len(sets[j]),1), len(nums & qnum),
            math.log1p(len(nums-qnum)), math.log1p(gap),
            sessions[p.session]/n, turns[p.turn]/n, p.session == origin.session,
            math.log1p(abs(p.turn-origin.turn)), p.turn == origin.turn,
            p.turn == origin.turn-1, p.turn == origin.turn+1,
            p.speaker == origin.speaker, len((shared-sets[0]))/max(1,len(qs)),
            len(sets[j] & sets[0] - qs)/max(1,len(sets[j] | sets[0])),
            float("?" in p.text), float(bool(re.search(r"\b(?:my|i|me)\b", p.text, re.I))),
        ])
    x = np.asarray(result, dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid feature vector")
    return x


def routed_features(x, p):
    """p columns predict a need for multiple sources, an assistant source, and temporal context."""
    multi, assistant, temporal = p
    return np.column_stack((x, np.broadcast_to(p, (len(x), 3)),
                            (2*x[:,16]-1)*(2*assistant-1), x[:,28]*multi,
                            x[:,25]*temporal, x[:,34]*multi, x[:,12]*assistant))


def boosted(x, p, prefix):
    """Evaluate the exported shallow regression trees at sklearn float32 split precision."""
    trees = p[prefix+'_trees']
    values = np.asarray(x, dtype=np.float32)
    rows = np.arange(len(x))
    output = np.full(len(x), float(p[prefix+'_bias']), dtype=float)
    for tree in trees:
        ids = np.zeros(len(x), dtype=int)
        for _ in range(3):
            leaf = tree[ids]
            left = values[rows, leaf[:,0].astype(int)] <= leaf[:,1]
            ids = np.where(left, leaf[:,2], leaf[:,3]).astype(int)
        output += tree[ids,4]
    return output


def answer_features(x, p, scores):
    """Use training-fold predictions in fitting and frozen predictions at inference."""
    return np.column_stack((routed_features(x,p), scores, scores*x[:,16],
                            scores*x[:,0], scores*x[:,28], scores*p[0]))


def choose(scores, threshold):
    chosen = scores >= threshold
    chosen[0] = True
    chosen[int(scores.argmax())] = True
    if len(scores)>1 and chosen.sum()<2:
        chosen[np.argsort(-scores, kind='stable')[:2]] = True
    return np.flatnonzero(chosen).tolist()


class PassageFilter:
    def __init__(self, path: str | Path):
        with np.load(path,allow_pickle=False) as f:
            self.params = {k:f[k] for k in f.files}
        if int(self.params['format']) != 1:
            raise ValueError("Unknown selector checkpoint")

    def decide(self, x, query):
        p = self.params
        route = 1/(1+np.exp(-np.clip(p['router'] @ query+p['intercept'], -30,30)))
        base = boosted(x,p,'base')
        routed = boosted(routed_features(x,route),p,'routed')
        # More predicted sources lower the cutoff. The same offset was used during calibration.
        offset = 1.6*(route[0]-.5)
        z = (answer_features(x,route,routed)-p['center'])/p['scale']
        harm = np.clip(z @ p['harm'], -2, 2)
        return {'exclude':choose(base,float(p['cut'][0])),
                'route':choose(routed+offset,float(p['cut'][1])),
                'answer':choose(routed+offset-harm,float(p['cut'][2]))}

    def select(self, question, date, qvec, passages, docs, lexical_ids):
        """Return subsets of the original walk. The caller renders each set chronologically."""
        x = features(question,date,qvec,passages,docs,lexical_ids)
        selected = self.decide(x,question_features(question,qvec))
        selected['short'] = list(range(len(selected['answer'])))
        return {key:[passages[i].index for i in ids] for key,ids in selected.items()}
