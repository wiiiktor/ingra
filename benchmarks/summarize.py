"""Recompute the top chart using only the published aggregate rows."""
import csv
from collections import defaultdict
from pathlib import Path


def summarize(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for x in csv.DictReader(stream):
            key = (x["model"], x["method"])
            assert key not in groups[x["benchmark"]]
            groups[x["benchmark"]][key] = x
    assert len(groups) == 3
    for benchmark, records in groups.items():
        models = {k[0] for k in records}
        assert len(models) == 10 and len(records) == 20
        means = {}
        wins = 0
        for model in models:
            a, b = [records[model, m] for m in ("Standard", "Ingra")]
            assert all(a[k] == b[k] for k in ("window", "size", "questions"))
            wins += float(b["score"]) > float(a["score"])
        for method in ("Standard", "Ingra"):
            rows = [records[model, method] for model in sorted(models)]
            tokens = sum(int(r["total_input_tokens"]) / int(r["questions"]) for r in rows) / len(rows)
            means[method] = tokens
            score = sum(float(r["score"]) for r in rows) / len(rows)
            print(f"{benchmark:16} {method:8} {tokens:6,.0f} tokens   {score:5.1%}")
        print(f"{1-means['Ingra']/means['Standard']:.1%} fewer input tokens, higher scores for {wins}/10 readers\n")


def summarize_validation(path):
    """The subset rows overlap. Only sum the ten disjoint reader rows."""
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    readers = [r for r in rows if r["group"] == "reader"]
    contexts = [r for r in rows if r["group"] == "context"]
    assert len(readers) == len({r["name"] for r in readers}) == 10
    assert all(int(r["pairs"]) == 300 for r in readers)
    for r in rows:
        assert int(r["gained"]) - int(r["lost"]) == int(r["ingra_correct"]) - int(r["standard_correct"])

    totals = {}
    for key in ("pairs", "standard_input_tokens", "ingra_input_tokens", "standard_correct",
                "ingra_correct", "gained", "lost", "ingra_shorter"):
        totals[key] = sum(int(r[key]) for r in readers)
        assert totals[key] == sum(int(r[key]) for r in contexts)
    n = totals["pairs"]
    before, after = totals["standard_input_tokens"], totals["ingra_input_tokens"]
    delta = (totals["ingra_correct"] - totals["standard_correct"]) / n
    print(f"Ingra 1.0 validation · {n:,} pairs across 300 held-out histories")
    print(f"Mean input   {before / n:,.0f} → {after / n:,.0f} tokens ({1-after / before:.1%} fewer)")
    print(f"Accuracy     {totals['standard_correct'] / n:.1%} → {totals['ingra_correct'] / n:.1%} "
          f"({100 * delta:+.1f} percentage points)")


if __name__ == "__main__":
    summarize(Path(__file__).with_name("results.csv"))
    summarize_validation(Path(__file__).with_name("validation.csv"))
