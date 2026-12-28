"""Experimental interval resolver, never reads benchmark labels. All dates from message metadata."""

import bisect
import datetime as dt
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(first, second):
    a = dt.date.fromisoformat(first)
    b = dt.date.fromisoformat(second)
    if a > b:
        raise ValueError("reversed interval")
    return (b - a).days


def split_question(text):
    q = " ".join(text.rstrip(" ?").split())
    linked = bool(
        re.search(
            r"\bindependent\b|\bnext (?:individual |separate )?(?:task|assignment|work)\b",
            q,
            re.I,
        )
    )
    scope = (
        "other"
        if re.search(r"\b(?:other|another|different)\b", q[-52:], re.I)
        else "same"
    )
    parts = re.split(
        r",?\s+(?:how long did it take|did\b|before\b|how much time (?:elapsed|passed))",
        q,
        1,
        flags=re.I,
    )
    a = parts[0]
    b = parts[1] if len(parts) > 1 else q
    a = re.sub(
        r"^in (?:the )?[^,]{1,93}(?:group|project|team|chat),\s*", "", a, flags=re.I
    )
    a = re.sub(
        r"^(?:how long )?after\s+(?:the )?(?:completing (?:the task of )?)?",
        "",
        a,
        flags=re.I,
    )
    a = re.sub(
        r"^(?:the )?(?:colleague|person|engineer|member|individual|team member) (?:who was )?(?:responsible for |in charge of )?",
        "",
        a,
        flags=re.I,
    )
    a = re.sub(
        r"\s+(?:(?:was|were) )?(?:completed|finished|finalized|built)(?: (?:this|their|that|the) (?:task|work|assignment))?\s*$",
        "",
        a,
        flags=re.I,
    )
    b = re.sub(r"^\s*(?:for |before |until )?(?:the )?", "", b, flags=re.I)
    if linked:
        b = "start a new task as the person responsible for it"
    return dict(
        first=a.strip(" ,"), second=b.strip(" ,"), mode=scope if linked else "named"
    )


STOP = set(
    "the is for and were was now will all are from group team project within into our other system some role after before when what how did long their this today next start responsible task work after independent start another them they that developing with person during".split()
)


def terms(t):
    return [
        (
            w[:-3]
            if len(w) > 6 and w.endswith("ing")
            else (
                w[:-2]
                if len(w) > 6 and w.endswith("ed")
                else w[:-1] if len(w) > 4 and w.endswith("s") else w
            )
        )
        for w in re.findall("[a-z0-9]+", t.lower())
        if (len(w) > 2 or w.isdigit()) and w not in STOP
    ]


def maximum(ix, v):
    a = np.full(int(ix.max()) + 1, -np.inf)
    np.maximum.at(a, ix, v)
    return a


def total(ix, v):
    return np.bincount(ix, weights=v)


def rank(v):
    out = np.empty(len(v))
    out[np.argsort(-v, kind="stable")] = 1 / (1 + np.arange(len(v)))
    return out


def context(ix, days):
    groups = defaultdict(list)
    for i, k in enumerate(ix):
        groups[k].append(i)
    back = []
    fwd = []
    for j, k in enumerate(ix):
        r = groups[k]
        loc = bisect.bisect_left(r, j)
        back.append([i for i in r[max(0, loc - 18) : loc] if days[j] - days[i] <= 14])
        fwd.append([i for i in r[loc + 1 : loc + 19] if days[i] - days[j] <= 14])

    def pack(lists):
        m = max(1, max(map(len, lists)))
        return np.array([a + [-1] * (m - len(a)) for a in lists])

    return pack(back), pack(fwd)


def win(x, ix):
    return np.append(x, 0.0)[ix]


def _prepare(hid, h, vec, dense, queries):
    rows = h["rows"]
    n = len(rows)
    vec = vec.astype("float32")
    generic = dense["generic"]
    docs = [r["text"] for r in rows]
    authors = [r["speaker"] for r in rows]
    day = [r["head"][:10] for r in rows]
    group = [r["head"].split(" · ")[1] for r in rows]
    tokens = [set(terms(s)) for s in docs]
    post = defaultdict(list)
    for i, words in enumerate(tokens):
        for w in words:
            post[w].append(i)
    ids = {}
    items = []
    idx = []
    by = []
    for i, r in enumerate(rows):
        k = day[i], group[i], authors[i]
        if k not in ids:
            ids[k] = len(ids)
            items.append(k)
            by.append([])
        j = ids[k]
        idx.append(j)
        by[j].append(i)
    ix = np.asarray(idx)
    count = len(ids)

    def numeric(v):
        return np.unique(v, return_inverse=True)[1]

    sessions = numeric([k[0] + k[1] for k in items])
    users = numeric([k[2] for k in items])
    groups = numeric([k[1] for k in items])
    dates = np.array([dt.date.fromisoformat(k[0]).toordinal() for k in items])
    dow = (dates - 1) % 7
    streams = users * (groups.max() + 1) + groups
    back, forward = context(streams, dates)
    sb, sf = context(groups, dates)

    def regex(pattern):
        return np.array([bool(re.search(pattern, s, re.I)) for s in docs], float)

    start = regex(
        r"\b(start(?:ing|ed)?|beg[iu]n\w*|kick.off|launch|initiate|commenc\w*|new task|new assignment)\b"
    )
    done = regex(
        r"\b(complet\w+|finish\w*|final(?:ly|ized)?|deliver\w*|done|ended|wrap\w* up|submit\w*|closed|successfully|concluded)\b"
    )
    first = regex(r"\b(i|my|me)\b")
    today = regex(r"\btoday\b")
    patterns = [
        start,
        done,
        first,
        today,
        regex(r"\b(deadline|due|closing|delivery|acceptance)\b"),
        regex(r"\b(tomorrow|next week|yesterday)\b"),
        regex(r"@(?:all|everyone|all members)|[【\[]"),
        regex("morning|hello|hi everyone|today is"),
        regex("in charge|responsible for|take over|my task|I will|my plan"),
        regex(r"full(y)?|100%|ready|has been|have been|just|please review|passed"),
        regex("update|progress|status|current|still|continue|already|yesterday"),
        regex("thank|great job|well done|congrat|hard work"),
        regex(
            "first|officially|focus on|plan to|starting today|today I|I[’\x27]ll|kick off"
        ),
        regex(r"\?"),
        regex(r"^@"),
        regex(r"@"),
        regex(r"\b(need|shall|propose|should|intend|might|could|will)\b"),
        regex("received|got it|understood|no problem|okay|sure"),
        first * today * start,
        first * done,
        start * today,
        done * today,
    ]
    week = [dow == 0, dow == 4, dow, dates > 0]
    doclen = np.log1p([len(t) for t in docs])
    sizes = np.bincount(ix)
    base = [
        *week,
        sizes,
        np.bincount(users)[users],
        np.bincount(streams)[streams],
        np.bincount(sessions)[sessions],
        maximum(ix, doclen),
        total(ix, doclen),
    ]
    stvec = np.zeros((count, vec.shape[1]), np.float32)
    np.add.at(stvec, ix, vec)
    stvec /= np.maximum(1e-8, np.linalg.norm(stvec, axis=1, keepdims=True))
    for arr in (back, forward):
        sim = np.zeros(arr.shape)
        for t in range(arr.shape[1]):
            col = arr[:, t]
            valid = col >= 0
            sim[valid, t] = np.einsum("ij,ij->i", stvec[valid], stvec[col[valid]])
        dist = np.abs(dates[:, None] - np.append(dates, -(10**6))[arr])
        base.extend([(arr >= 0).sum(1), dist.min(1), sim.max(1), (dist <= 4).sum(1)])
    for feature in [*patterns, *generic]:
        v = maximum(ix, feature)
        base.extend([v, maximum(sessions, v)[sessions], total(ix, feature) / sizes])
    prev = np.maximum(np.arange(n) - 1, 0)
    nxt = np.minimum(np.arange(n) + 1, n - 1)
    for a in (prev, nxt):
        mask = sessions[ix[a]] == sessions[ix]
        for p in (start, done, patterns[4], patterns[11], patterns[16]):
            base.append(maximum(ix, p[a] * mask))
    fixed = np.column_stack(base).astype("float32")
    anchor = (generic[1] + generic[3]) / 2
    onset = (generic[0] + generic[2]) / 2

    def task_features(q, part, query):
        words = sorted(set(terms(query)))
        score = np.zeros(n)
        hits = np.zeros(n)
        for w in words:
            ids = post.get(w)
            if not ids:
                continue
            val = math.log((n + 1) / (len(ids) + 1))
            score[ids] += val
            hits[ids] += 1
        score /= max(
            1.0, sum(math.log((n + 1) / (len(post[w]) + 1)) for w in words if w in post)
        )
        hits /= max(1, len(words))
        e = dense[q]
        d = e[part]
        semantic = e[part + 2]
        fusion = 0.8 * d + 0.2 * semantic + 0.23 * score + 0.10 * hits
        cue = anchor if part == 0 else onset
        flag = done if part == 0 else start
        relevance = fusion + 0.15 * cue + 0.032 * flag
        a = []
        for z in (d, semantic, score, hits, fusion, relevance):
            v = maximum(ix, z)
            peak = maximum(sessions, v)[sessions]
            left = win(v, back)
            right = win(v, forward)
            a.extend(
                [
                    v,
                    peak,
                    v - v.max(),
                    rank(v),
                    rank(peak),
                    v - maximum(streams, v)[streams],
                    maximum(groups, v)[groups],
                    maximum(users, v)[users],
                    total(ix, z) / sizes,
                    left.max(1),
                    right.max(1),
                    left.max(1) - right.max(1),
                    total(sessions, v)[sessions] / np.bincount(sessions)[sessions],
                ]
            )
        m = maximum(ix, fusion)
        scale = max(m.std(), 1e-6)
        wt = np.exp(np.clip((m - m.max()) / scale, -12, 0))
        for keys in (groups, users, streams, sessions):
            a.extend(
                [total(keys, wt)[keys], total(keys, wt)[keys] / np.bincount(keys)[keys]]
            )
        for ar in (back, forward, sb, sf):
            z = win(m, ar)
            a.extend(
                [
                    z.max(1),
                    win(wt, ar).sum(1),
                    ((z > m.max() - 0.065) & (ar >= 0)).sum(1),
                ]
            )
        for signal in [
            start,
            done,
            first,
            today,
            flag * first,
            patterns[6],
            patterns[12],
        ]:
            a.extend([maximum(ix, signal * fusion), maximum(ix, signal * score)])
        return np.column_stack(a).astype("float32"), relevance

    compact = {}
    for q, r in queries.items():
        if r["group"] != hid:
            continue
        for part in range(2 if r["mode"] == "named" else 1):
            X, relevance = task_features(q, part, r["first" if part == 0 else "second"])
            # Only materialize high-similarity candidates and discussion partners in their sessions.
            peak = X[:, 52]
            sel = set(np.argsort(-peak, kind="stable")[:150])
            for i in [0, 13, 26, 65]:
                sel.update(np.argsort(-X[:, i], kind="stable")[:65])
            shortlisted = sorted(sel)
            j = np.array(shortlisted)
            k = q + "_" + str(part)
            compact[k] = X[j]
            compact[k + "_ids"] = j
            compact[k + "_text"] = relevance.astype("float32")
    table = dict(
        fixed=fixed,
        dates=dates,
        users=users,
        groups=groups,
        sessions=sessions,
        streams=streams,
        vec=stvec,
        open=onset + 0.049 * start + 0.017 * first,
        tags=ix,
        **compact,
    )
    return Topic(hid, items, by, table)


class Topic:
    def __init__(self, hid, items, by, table):
        self.hid = hid
        self.items = items
        self.by = by
        self.f = table
        for k in (
            "fixed",
            "dates",
            "users",
            "groups",
            "sessions",
            "streams",
            "vec",
            "open",
            "tags",
        ):
            setattr(self, k, self.f[k])

    def named(self, q, part):
        name = q + "_" + str(part)
        ix = self.f[name + "_ids"]
        rel = self.f[name]
        return ix, np.column_stack(
            [rel, self.fixed[ix], np.full(len(ix), part)]
        ).astype("float32")

    def next_task(self, origin, scope):
        same = self.groups == self.groups[origin]
        ix = np.flatnonzero(
            (self.users == self.users[origin])
            & (same if scope == "same" else ~same)
            & (self.dates > self.dates[origin])
        )
        if len(ix) == 0:
            return ix, None
        gaps = self.dates[ix] - self.dates[origin]
        distance = np.arange(len(ix))
        prev = np.r_[self.dates[origin], self.dates[ix[:-1]]]
        gap = self.dates[ix] - prev
        future = np.r_[self.dates[ix[1:]], self.dates[ix[-1]] + 365] - self.dates[ix]
        activity = self.fixed[ix]
        similar = self.vec[ix] @ self.vec[origin]
        first = self.vec[ix] @ self.vec[ix[0]]
        X = np.column_stack(
            [
                activity,
                gaps,
                distance,
                np.log1p(distance),
                gap,
                future,
                similar,
                first,
                np.repeat(float(scope == "same"), len(ix)),
            ]
        )
        return ix, X.astype("float32")

    def best_msg(self, q, k, part):
        a = self.by[k]
        relevance = self.open if part == 2 else self.f[q + "_" + str(part) + "_text"]
        return max(a, key=lambda i: float(relevance[i]))


def infer(t, q, query, models):
    def search(part):
        ids, X = t.named(q, part)
        ranks = models["event"].decision_function(X)
        return [
            (int(ids[j]), float(ranks[j]))
            for j in np.argsort(-ranks, kind="stable")[:30]
        ]

    mode = query["mode"]
    A = search(0)
    B = search(1) if mode == "named" else []
    ranked = []
    for a, sa in A[:10]:
        if mode == "named":
            options = [(i, x) for i, x in B if t.dates[i] > t.dates[a]]
        else:
            ix, X = t.next_task(a, mode)
            if not len(ix):
                continue
            scores = models["follow"].decision_function(X)
            options = [
                (int(ix[j]), float(scores[j]))
                for j in np.argsort(-scores, kind="stable")[:15]
            ]
        for b, sb in options[:10]:
            ranked.append((sa + (1 if mode == "named" else 0.42) * sb, a, b, sa, sb))
    result = []
    seen = set()
    for joint, a, b, sa, sb in sorted(ranked, reverse=True):
        da, ga, pa = t.items[a]
        db, gb, pb = t.items[b]
        if (da, db) in seen:
            continue
        seen.add((da, db))
        if mode != "named":
            assert pa == pb and (ga == gb) == (mode == "same")
        result.append(
            dict(
                a=da,
                b=db,
                days=interval(da, db),
                ga=ga,
                gb=gb,
                pa=pa,
                pb=pb,
                i=t.best_msg(q, a, 0),
                j=t.best_msg(q, b, 1 if mode == "named" else 2),
                score=joint,
                first=sa,
                second=sb,
            )
        )
        if len(result) == 10:
            break
    return dict(group=t.hid, mode=mode, candidates=result)


class TreeScores:
    def __init__(self, entry):
        self.bias = entry["bias"]
        self.trees = [np.asarray(nodes, dtype=np.float64) for nodes in entry["trees"]]

    def decision_function(self, X):
        """Raw binary log odds. All features must be finite."""
        if not np.isfinite(X).all():
            raise ValueError("Non-finite features")
        idx = np.arange(len(X))
        scores = np.full(len(idx), self.bias)
        for tree in self.trees:
            node = np.zeros(len(idx), int)
            for _ in range(len(tree)):
                test = tree[node]
                leaf = test[:, 4].astype(bool)
                if leaf.all():
                    break
                selected = X[idx, test[:, 0].astype(int)] <= test[:, 1]
                node = np.where(
                    leaf, node, np.where(selected, test[:, 2], test[:, 3])
                ).astype(int)
            else:
                raise ValueError("Invalid decision tree")
            scores += tree[node, 5]
        return scores


def load_models():
    """Load the original pair of rankers trained on four development topics."""
    bank = json.loads(Path(__file__).with_name("project_days.json").read_bytes())
    return {k: TreeScores(t) for k, t in bank.items()}


def searches(questions):
    texts = []
    for r in questions.values():
        texts.extend(
            [
                r["first"],
                r["second"],
                "I finished "
                + r["first"]
                + " today, the final result has been submitted for review.",
                "Today I am starting " + r["second"] + ".",
            ]
        )
    return texts + [
        "Today I will start a new task, I am responsible for this project.",
        "I have completed my task, the final version has been submitted.",
        "Good morning, today we kick off new work, you are assigned this task.",
        "Today is the deadline and delivery day. Please review my completed work.",
    ]


def resolve(rows, questions, embedder, *, plain_vectors=None, query_vectors=None):
    """Return one dated pair per question plus evidence indices. Use only for elapsed-time questions.
    rows are chronologically sorted with text, speaker and head ('YYYY-MM-DD · Group').
    questions maps IDs to text. The embedder provides docs(strings) and query(string).
    Pass existing normalized E5 message vectors to avoid indexing the history again.
    """
    if not rows or not questions:
        raise ValueError("Messages and questions are required")
    dates = [dt.date.fromisoformat(t["head"].split(" · ")[0]) for t in rows]
    if sorted(dates) != dates or any(" · " not in r["head"] for r in rows):
        raise ValueError("Expected chronologically sorted dates and groups")
    if "generic" in questions:
        raise ValueError("Reserved question key")
    if len(set(dates)) < 2:
        return {q: None for q in questions}
    fold = "project"
    query = {
        k: dict(group=fold, text=v, **split_question(v)) for k, v in questions.items()
    }
    texts = searches(query)
    plain = np.asarray(
        (
            plain_vectors
            if plain_vectors is not None
            else embedder.docs([t["text"] for t in rows])
        ),
        np.float32,
    )
    vectors = np.asarray(
        (
            query_vectors
            if query_vectors is not None
            else [embedder.query(text) for text in texts]
        ),
        np.float32,
    )
    if (
        plain.ndim != 2
        or len(plain) != len(rows)
        or vectors.shape != (len(texts), plain.shape[1])
    ):
        raise ValueError("Incorrect cached embedding shape")
    scores = vectors @ plain.T
    dense = {k: scores[j * 4 : j * 4 + 4] for j, k in enumerate([*query, "generic"])}
    topic = _prepare(fold, dict(rows=rows), plain, dense, query)
    model = load_models()
    out = {}
    for q, r in query.items():
        matches = infer(topic, q, r, model)["candidates"]
        out[q] = matches[0] if matches else None
    return out
