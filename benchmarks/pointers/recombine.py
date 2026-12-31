"""Check how swapping the other half of a question affects source retrieval."""

import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

from ingra import Memory
from ingra.lazy_embedder import LazyE5
from paired import choose

BASE = Path(__file__).parent
METHODS = ["whole", "separate", "contrast", "guard"]


def generate(directory):
    torch.set_num_threads(1)
    encoder = LazyE5(device="cpu")
    with (BASE.parent / "readmes" / "questions.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["repo", "line_1", "line_2", *METHODS])
    for repo in dict.fromkeys(r["repo"] for r in rows):
        cases = [(r["question"], int(r["target_line"])) for r in rows if r["repo"] == repo]
        assert len(cases) == len({t for q, t in cases}) == 6
        m = Memory(embedder=encoder)
        text = (directory / repo.split("/")[-1] / "README.md").read_text(encoding="utf-8")
        for i, t in enumerate(text.splitlines(), 1):
            t = t.strip()
            if t and not t.startswith("```"):
                m.add(i, t)
        m._index()
        single = {q: m.vecs @ encoder.query(q) for q, _ in cases}
        for (q1, t1), (q2, t2) in itertools.permutations(cases, 2):
            a, b = single[q1], single[q2]
            w = m.vecs @ encoder.query(q1 + " " + q2)
            whole = np.argsort(-w, kind="stable")[:2]
            separate = choose(np.stack([a, b]))
            contrast = choose(np.stack([a + w - b, b + w - a]))
            guard = contrast if np.argmax(a) == np.argmax(b) else separate
            pairs = (whole, separate, contrast, guard)
            lines = [" ".join(str(m.parts[i].turn) for i in pair) for pair in pairs]
            writer.writerow([repo, t1, t2, *lines])


def summarize(path):
    with path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 300
    for method in METHODS:
        pairs = {
            (r["repo"], r["line_1"], r["line_2"]): set(r[method].split()) for r in rows
        }
        assert len(pairs) == len(rows)
        hits = changes = robust = losses = opportunities = alternative = 0
        for (doc, a, b), found in pairs.items():
            reverse = pairs[doc, b, a]
            hits += {a, b} == found
            # Sensitivity only. Keep the primary results tied to the original labels.
            accepted = found.copy()
            if doc == "SciSharp/LLamaSharp" and "191" in found:
                accepted.add("127")
            alternative += {a, b} <= accepted
            changes += found != reverse
            robust += {a, b} == found == reverse
            if a in found:
                for (other, first, second), new in pairs.items():
                    if other == doc and first == a and second != b:
                        opportunities += 1
                        losses += a not in new
        print(
            f"{method}: {hits}/300 hits, {robust // 2}/150 correct both ways, "
            f"{changes // 2}/150 changed sets, {losses}/{opportunities} lost first sources, "
            f"{alternative}/300 hits allowing the LLamaSharp alternative"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--directory", type=Path, help="Root of the ten source directories")
    group.add_argument("--summarize", type=Path, help="Score an existing output CSV")
    args = parser.parse_args()
    if args.directory:
        generate(args.directory)
    else:
        summarize(args.summarize)
