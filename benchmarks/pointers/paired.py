"""One-question and leave-one-clause-out controls with the same two-passage budget."""

from pathlib import Path
import argparse
import csv
import sys
import numpy as np
import torch
from ingra import Memory
from ingra.lazy_embedder import LazyE5


def choose(scores):
    """Select two distinct passages, assigning one per clause at maximum total score."""
    a, b = [np.argsort(-s, kind="stable")[:2] for s in scores]
    return max(
        ((i, j) for i in a for j in b if i != j), key=lambda p: scores[0, p[0]] + scores[1, p[1]]
    )


def options(memory, question):
    a, b = question.split("? ", 1)
    whole, left, right = [memory.vecs @ memory.embedder.query(q) for q in (question, a + "?", b)]
    baseline = np.argsort(-whole, kind="stable")[:2]
    independent = choose(np.stack([left, right]))
    # How much did adding each clause raise a passage's score?
    # Keep direct relevance too. Subtract the other clause to discount generic matches.
    contrast = choose(np.stack([left + whole - right, right + whole - left]))
    for pair in (baseline, independent, contrast):
        yield tuple(memory.parts[i].turn for i in pair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with Path(__file__).with_name("paired.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    encoder = LazyE5(device="cpu")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["project", "number", "whole", "independent", "contrast"])
    for project in dict.fromkeys(r["project"] for r in rows):
        m = Memory(embedder=encoder)
        text = (args.directory / project / "README.md").read_text(encoding="utf-8")
        for i, t in enumerate(text.splitlines(), 1):
            t = t.strip()
            if t and not t.startswith("```"):
                m.add(i, t)
        m._index()
        for j, r in enumerate([r for r in rows if r["project"] == project], 1):
            writer.writerow(
                [project, j, *[" ".join(map(str, p)) for p in options(m, r["question"])]]
            )


if __name__ == "__main__":
    main()
