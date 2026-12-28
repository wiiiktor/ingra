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


if __name__ == "__main__":
    summarize(Path(__file__).with_name("results.csv"))
