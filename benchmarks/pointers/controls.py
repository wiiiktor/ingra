"""Replay paired queries and add comparisons to the released document-ranking methods."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from ingra import Memory
from ingra.lazy_embedder import LazyE5
from paired import options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    base = Path(__file__).parent
    with (base / "paired.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    with (base / "paired-results.csv").open(encoding="utf-8") as file:
        prior = list(csv.DictReader(file))
    torch.set_num_threads(1)
    encoder = LazyE5(device="cpu")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["project", "number", "graph", "e5_first", "interleave", "whole", "independent", "contrast"]
    )
    for project in dict.fromkeys(r["project"] for r in rows):
        m = Memory(embedder=encoder)
        text = (args.directory / project / "README.md").read_text(encoding="utf-8")
        for i, t in enumerate(text.splitlines(), 1):
            t = t.strip()
            if t and not t.startswith("```"):
                m.add(i, t)
        m._index()
        for j, r in enumerate([r for r in rows if r["project"] == project], 1):
            q = r["question"]
            graph = m.rank(q, "learned")[0]
            e5 = np.argsort(-(m.vecs @ encoder.query(q)), kind="stable").tolist()
            pinned = m.rank(q, "e5_first")[0]
            mix = list(dict.fromkeys(i for pair in zip(e5, graph) for i in pair))
            expected = next(p for p in prior if p["project"] == project and int(p["number"]) == j)
            runs = list(options(m, q))
            assert [list(p) for p in runs] == [
                list(map(int, expected[k].split())) for k in ("whole", "independent", "contrast")
            ]
            assert list(runs[0]) == [m.parts[i].turn for i in e5[:2]]
            controls = [[m.parts[i].turn for i in ids[:2]] for ids in (graph, pinned, mix)]
            writer.writerow([project, j, *[" ".join(map(str, p)) for p in controls + runs]])


if __name__ == "__main__":
    main()
