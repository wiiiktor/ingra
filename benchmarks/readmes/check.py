"""Measure ranked retrieval of specific README lines. Reads local files only."""

from pathlib import Path
import argparse
import csv
import numpy as np
import torch
from ingra import Memory
from ingra.lazy_embedder import LazyE5

ROOT = Path(__file__).parent
METHODS = ["bm25", "e5", "learned", "e5_first", "interleaved"]


def measure(path, repo):
    """Match designated line numbers, without executing any content from the README."""
    torch.set_num_threads(1)
    with (ROOT / "questions.csv").open(encoding="utf-8") as f:
        questions = [r for r in csv.DictReader(f) if r["repo"] == repo]
    if not questions:
        raise ValueError(f"No test for {repo}")
    lines = path.read_text(encoding="utf-8").splitlines()
    memory = Memory(embedder=LazyE5(device="cpu"))
    for number, line in enumerate(lines, 1):
        content = line.strip()
        if content and not content.startswith("```"):
            memory.add(number, content)
    for r in questions:
        query = r["question"]
        bm25 = memory.rank(query, "lexical")[0]
        vector = memory.embedder.query(query)
        e5 = np.argsort(-(memory.vecs @ vector), kind="stable").tolist()
        learned = memory.rank(query, "learned")[0]
        first = memory.rank(query, "e5_first")[0]
        assert first == [e5[0]] + [i for i in learned if i != e5[0]]
        mixed = list(dict.fromkeys(i for pair in zip(e5, learned) for i in pair))
        target = int(r["target_line"])

        def position(ids):
            return next(j for j, i in enumerate(ids, 1) if memory.parts[i].turn == target)

        yield [repo, target, len(memory.parts), *map(position, [bm25, e5, learned, first, mixed])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Owner/name in questions.csv")
    parser.add_argument("readme", type=Path, help="Local copy of README.md at the indicated revision")
    args = parser.parse_args()
    print("repository,source_line,parts," + ",".join(METHODS))
    for row in measure(args.readme, args.repo):
        print(*row, sep=",")
