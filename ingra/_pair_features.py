"""Text and embedding features for the frozen question and passage-pair models."""

import re
import unicodedata
import zlib
from collections import Counter

import numpy as np

DIM = 32768
WORDS = re.compile(r"[^\W_]+", re.UNICODE)


def question_features(text):
    words = WORDS.findall(unicodedata.normalize("NFKC", text).casefold())
    words = ["0" if t.isdigit() else t for t in words][:96]
    # Normalize capitalization and punctuation across sources.
    out = {}

    def add(t, v=1.0):
        h = zlib.crc32(t.encode())
        i = h % DIM
        out[i] = out.get(i, 0.0) + (-v if h >> 31 else v)

    n = len(words)
    for k in (4, 6, 8, 10, 12, 15, 19, 24, 32):
        add("n" + str(k), float(n >= k))
    for j, w in enumerate(words):
        add("w " + w, 0.75)
        if j < 4:
            add("h" + str(j) + " " + w, 0.7)
        if j > 1:
            add("body " + w, 0.45)
        if j:
            add("b " + words[j - 1] + " " + w, 0.55)
        if j >= 2:
            add("s " + words[j - 2] + " " + w, 0.3)
        if len(w) >= 5:
            add("suffix " + w[-3:], 0.3)
    for w in set(words):
        if words.count(w) > 1:
            add("repeated " + w, 0.5)
    return {i: max(-2.0, min(v, 2.0)) for i, v in out.items() if v}


SKIP = set(
    "the this that there here my me and for from it her his is are you they one about has what with she he was its where who did have him your of how when which were had whom some can person someone could event activity".split()
)


UNHELPFUL = SKIP | set(
    "also really been some would could should have want need know please new day any very these those but now more just like get than else about much you right thanks there here one our into heard favorite when then exactly they said going ask first last things thing all too remember tell great sure person someone somebody which where following called think think something actually from whom has what using how time name year years old".split()
)


token = re.compile(r"[^\W_]+")
stop = UNHELPFUL | set(
    "was were had about most many there that this those into the and for with from says people every she his her when more would than have been some after first best could also both just known which also what you your yours please their them they all its will would tell know like can out other use over such used two not should before has under being between including where here still take made really some because who does until such started anything something last each day time only did other keep may make took place much given during get home".split()
)


def describe(t):
    raw = token.findall(unicodedata.normalize("NFKC", t))
    a = [w.casefold() for w in raw]
    toks = {w for w in a if len(w) > 2 and w not in stop}
    caps = {s for w, s in zip(raw, a) if w[0].isupper() and s in toks}
    pairs = {x + " " + y for x, y in zip(a, a[1:]) if x in toks and y in toks}
    return toks, caps, pairs


def pair_features(qtext, q, x, texts, anchors):
    sims = x @ q
    info = [describe(t) for t in texts]
    query, qcaps, _ = describe(qtext)
    counts = Counter(w for words, _, _ in info for w in words)

    # Rare names in this particular candidate list make stronger connections.
    def weight(s):
        return sum(1 / counts[w] for w in sorted(s))

    def rare(s):
        return 1 / min((counts[w] for w in s), default=1000000) if s else 0

    rel = [words & query for words, *_ in info]
    coverage = [weight(v) for v in rel]
    vmax = max(coverage)
    order = (-sims).argsort(kind="stable")
    rank = order.argsort()
    top = sims.max()
    similarity = x[anchors] @ x.T
    result = []
    for j, anchor in enumerate(anchors):
        a, cap, phr = info[anchor]
        rows = []
        for k, (b, names, big) in enumerate(info):
            join = (a & b) - query
            named = join & names & cap
            unseen = rel[k] - a
            t = rel[anchor] - b
            extra = big & phr
            n1 = len(rel[anchor])
            n2 = len(rel[k])
            nu = len(unseen)
            ra = rare(named)
            rw = rare(join)
            rows.append(
                [
                    sims[anchor],
                    sims[k],
                    top - sims[anchor],
                    top - sims[k],
                    similarity[j, k],
                    int(rank[anchor] == 0),
                    int(rank[k] == 0),
                    min(8, rank[anchor]),
                    min(8, rank[k]),
                    n1,
                    n2,
                    nu,
                    len(t),
                    len(rel[anchor] | rel[k]) / max(1, len(query)),
                    weight(unseen),
                    weight(t),
                    coverage[anchor],
                    coverage[k],
                    weight(rel[anchor] | rel[k]) - vmax,
                    len(qcaps & a),
                    len(qcaps & b),
                    len(join),
                    len(named),
                    len(extra),
                    len([v for v in extra if not set(v.split()) <= query]),
                    rw,
                    ra,
                    weight(join),
                    weight(named),
                    len(a & b) / max(1, len(a | b)),
                    len(join) / max(1, min(len(a), len(b))),
                    len(named) / max(1, min(len(names), len(cap))),
                    max(map(len, named), default=0),
                    max(map(len, join), default=0),
                    len(b - a) / max(1, len(b)),
                    len(a - b) / max(1, len(a)),
                    min(1.0, coverage[anchor]) * ra,
                    ra * nu,
                    rw * (nu + len(t)),
                ]
            )
        result.append(rows)
    return np.asarray(result, dtype=np.float32)
