"""Fit Ingra's experimental passage filter from graded training interventions.

See docs/PASSAGE_FILTER.md for the JSONL format and the split contract. The
trainer has no access to reader servers or grading services.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold

from ingra.passage_filter import answer_features, boosted, routed_features


SEED = 28012
INTERVENTIONS = ("risk", "half_a", "half_b")


def validate(records, split):
    """Require a complete rectangular design and reject IDs outside the training split."""
    ids = split["fit"]
    held = split["test"] + split["dev"] + split["quarantine"]
    if len(set(ids)) < 5 or len(set(ids + held)) != len(ids + held):
        raise ValueError("Incomplete or overlapping split")
    if set(ids) & {k.removesuffix("_abs") for k in held}:
        raise ValueError("Related question ID crosses the training boundary")
    expected = set(ids)
    readers = list(dict.fromkeys(r["reader"] for r in records))
    if not readers:
        raise ValueError("No training trials")
    seen = set()
    questions = {}
    groups = []
    for r in records:
        q, reader = r["qid"], r["reader"]
        if q not in expected or (q, reader) in seen:
            raise ValueError("Unexpected or duplicate training row")
        seen.add((q, reader))
        x = np.asarray(r["features"], dtype=float)
        u = np.asarray(r["query"], dtype=float)
        tasks = np.asarray(r["tasks"], dtype=bool)
        ids_r = r["ids"]
        if (not ids_r or len(set(ids_r)) != len(ids_r) or len(r["turns"]) != len(ids_r)
                or x.shape != (len(ids_r), 38) or u.ndim != 1 or tasks.shape != (3,)
                or not np.isfinite(u).all() or not np.isfinite(x).all()):
            raise ValueError("Invalid training features")
        meta = (r["query"], r["tasks"], sorted(r["marked"]))
        if questions.setdefault(q, meta) != meta:
            raise ValueError("Question annotations disagree across readers")
        if r["full"] not in (0, 1) or set(r["trials"]) != set(INTERVENTIONS):
            raise ValueError("Missing intervention or binary grade")
        for trial in r["trials"].values():
            keep = trial["keep"]
            if (not keep or keep != [i for i in ids_r if i in keep]
                    or trial["grade"] not in (0, 1)):
                raise ValueError("Intervention must only remove passages and have a binary grade")
        if len(ids_r) > 1:
            a, b = (set(r["trials"][k]["keep"]) for k in ("half_a", "half_b"))
            if a & b or a | b != set(ids_r) or len(r["trials"]["risk"]["keep"]) != len(ids_r)-1:
                raise ValueError("Expected complementary halves and a single deletion")
        labels = np.asarray([t in r["marked"] for t in r["turns"]], dtype=int)
        groups.append(dict(row=r, x=x, u=u, tasks=tasks, y=labels))
    if len(seen) != len(ids) * len(readers):
        raise ValueError("Every training question must have one row per reader")
    return groups, readers


def sigmoid(logit):
    return 1 / (1 + np.exp(-np.clip(logit, -30, 30)))


def fit_router(x, y):
    models = [LogisticRegression(C=.85, max_iter=400).fit(x, task) for task in y.T]
    return np.vstack([m.coef_[0] for m in models]), np.array([m.intercept_[0] for m in models])


def ranker(x, y, weights):
    model = GradientBoostingClassifier(
        n_estimators=60, learning_rate=.087, max_depth=3, min_samples_leaf=48,
        max_features=.8, subsample=.86, random_state=SEED,
    )
    return model.fit(x, y, sample_weight=weights)


def export_trees(model, weights, name, x):
    # Self-looping leaves allow the inference kernel to take exactly three steps.
    forest = np.zeros((len(model.estimators_), 15, 5))
    for matrix, (estimator,) in zip(forest, model.estimators_):
        tree = estimator.tree_
        for i in range(tree.node_count):
            left, right = tree.children_left[i], tree.children_right[i]
            if left < 0:
                matrix[i] = [0, 0, i, i, tree.value[i, 0, 0]*model.learning_rate]
            else:
                matrix[i] = [tree.feature[i], tree.threshold[i], left, right, 0]
    prior = model.init_.class_prior_
    weights[name + "_trees"] = forest
    weights[name + "_bias"] = np.log(prior[1] / prior[0])
    np.testing.assert_allclose(boosted(x, weights, name), model.decision_function(x), atol=1e-6, rtol=0)


def fit_evidence(groups, weights):
    # One fold per question, shared across every reader and passage.
    questions = {g["row"]["qid"]: g for g in groups}
    index = {q: i for i, q in enumerate(questions)}
    qx = np.vstack([g["u"] for g in questions.values()])
    tasks = np.vstack([g["tasks"] for g in questions.values()])
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(qx))
    preds = np.empty(tasks.shape, dtype=float)
    for tr, val in folds:
        w, b = fit_router(qx[tr], tasks[tr])
        preds[val] = sigmoid(qx[val] @ w.T + b)
    weights["router"], weights["intercept"] = fit_router(qx, tasks)
    counts = [len(g["x"]) for g in groups]
    boundaries = np.cumsum(counts)[:-1]
    ids = np.repeat([index[g["row"]["qid"]] for g in groups], counts)
    w = np.repeat(1 / np.asarray(counts), counts)
    y = np.concatenate([g["y"] for g in groups])
    for g in groups:
        g["p"] = preds[index[g["row"]["qid"]]]
        g["xr"] = routed_features(g["x"], g["p"])
    for column, name in (("x", "base"), ("xr", "routed")):
        x = np.vstack([g[column] for g in groups])
        scores = np.full(len(y), np.nan)
        for tr, val in folds:
            train, test = np.isin(ids, tr), np.isin(ids, val)
            model = ranker(x[train], y[train], w[train])
            scores[test] = model.decision_function(x[test])
        export_trees(ranker(x, y, w), weights, name, x)
        for g, v in zip(groups, np.split(scores, boundaries)):
            g[name] = v


def fit_harm(groups, readers, weights):
    for g in groups:
        g["z"] = answer_features(g["x"], g["p"], g["routed"])
    z = np.vstack([g["z"] for g in groups])
    weights["center"] = z.mean(axis=0)
    weights["scale"] = np.maximum(z.std(axis=0), .08)
    x, y, w = [], [], []
    for g in groups:
        r = g["row"]
        g["norm"] = (g["z"] - weights["center"]) / weights["scale"]
        for arm in INTERVENTIONS:
            trial = r["trials"][arm]
            mask = ~np.isin(r["ids"], trial["keep"])
            if not mask.any():
                continue
            # One aggregate row per changed prompt. Reader and deletion-size
            # effects are nuisance controls, excluded from per-passage scores.
            vector = g["norm"][mask].sum(axis=0) / math.sqrt(mask.sum())
            x.append(np.r_[vector, mask.mean(), float(arm == "risk"),
                           [float(m == r["reader"]) for m in readers]])
            y.append(trial["grade"] - r["full"])
            w.append(1.5 if arm == "risk" else 1.)
    if not {-1, 1}.issubset(y):
        raise ValueError("Answer-aware training requires improvements and regressions")
    model = Ridge(alpha=245).fit(np.array(x), np.array(y), sample_weight=np.array(w))
    coeff = model.coef_[:z.shape[1]]
    impact = np.concatenate([g["norm"] @ coeff for g in groups])
    weights["harm"] = coeff * (.70 / max(.025, float(impact.std())))


def calibrate(groups, weights):
    best = [[], [], []]
    for g in groups:
        turns = np.asarray(g["row"]["turns"])
        routed = g["routed"] + 1.6 * (g["p"][0] - .5)
        utility = routed - np.clip(g["norm"] @ weights["harm"], -2, 2)
        for t in set(turns[g["y"] == 1]):
            for dest, scores in zip(best, (g["base"], routed, utility)):
                dest.append(scores[turns == t].max())
    weights["cut"] = np.array([np.quantile(v, .05, method="lower") for v in best])


def fit(records, split):
    groups, readers = validate(records, split)
    weights = {"format": np.array(1)}
    fit_evidence(groups, weights)
    fit_harm(groups, readers, weights)
    calibrate(groups, weights)
    if not all(np.isfinite(v).all() for v in weights.values()):
        raise ValueError("Non-finite fitted parameters")
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.records.open() as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    policy = fit(records, json.loads(args.split.read_text()))
    with args.output.open("xb") as file:
        np.savez(file, **policy)


if __name__ == "__main__":
    main()
