"""Experimental source lookup. Keep source IDs fixed while changing how a line is found."""

import argparse
import csv
import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import torch

from ingra import Memory
from ingra.lazy_embedder import LazyE5

ROOT = Path(__file__).parent
COLUMNS = [
    "repo",
    "target_line",
    "parts",
    "extra_keys",
    "e5",
    "redirect",
    "keys",
    "graph",
    "e5_first",
    "keys_first",
]


def clean(text):
    """Make Markdown labels searchable without the URL or markup."""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return " ".join(re.sub(r"[`*_#|]", " ", s).split())


def pointers(lines):
    """Link comments to values, and build alternate search text from field names."""
    aliases = {}
    redirects = {}
    fence = False
    section = ""
    header = None
    comment = None
    for i, raw in enumerate(lines, 1):
        t = raw.strip()
        if t.startswith("```"):
            fence = not fence
            comment = header = None
            continue
        if not t:
            comment = header = None
            continue
        if fence:
            if re.match(r"^(#|//)\s+\w", t):
                comment = i
            elif comment is not None:
                redirects[comment] = i
                aliases[i] = clean(lines[comment - 1]) + " " + clean(t)
                comment = None
            continue
        if t.startswith("#"):
            section = clean(t)
        if t.startswith("|"):
            cells = [clean(x) for x in t.strip("|").split("|")]
            if header is None:
                header = cells
            elif len(header) == len(cells) and not re.fullmatch(r"[|\-: ]+", t):
                aliases[i] = section + " " + " ".join(f"{h} {cell}" for h, cell in zip(header, cells))
        else:
            header = None
    return redirects, aliases


def rank_line(memory, order, target):
    return next(j for j, i in enumerate(order, 1) if memory.parts[i].turn == target)


def promote(order, first):
    return [first] + [i for i in order if i != first]


def search(path, tests, encoder):
    lines = path.read_text(encoding="utf-8").splitlines()
    redirect, aliases = pointers(lines)
    m = Memory(embedder=encoder)
    ids = {}
    for number, line in enumerate(lines, 1):
        text = line.strip()
        if text and not text.startswith("```"):
            ids[number] = m.add(number, text)
    m._index()
    # Do not jump between fragments if either line exceeds one graph part.
    edges = {ids[k][0]: ids[v][0] for k, v in redirect.items() if len(ids[k]) == len(ids[v]) == 1}
    keys = {ids[k][0]: v for k, v in aliases.items() if len(ids[k]) == 1}
    key_ids = list(keys)
    vectors = encoder.docs(list(keys.values())) if keys else None

    for r in tests:
        q = r["question"]
        vector = encoder.query(q)
        raw = m.vecs @ vector
        routed = raw.copy()
        for hint, value in edges.items():
            routed[value] = max(routed[value], raw[hint])
            routed[hint] = -np.inf
        expanded = routed.copy()
        if keys:
            expanded[key_ids] = np.maximum(expanded[key_ids], vectors @ vector)
        orders = [np.argsort(-a, kind="stable").tolist() for a in (raw, routed, expanded)]
        learned = m.rank(q, "learned")[0]
        orders.extend([learned, promote(learned, orders[0][0]), promote(learned, orders[2][0])])
        target = int(r["target_line"])
        yield [r["repo"], target, len(m.parts), len(keys), *[rank_line(m, o, target) for o in orders]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Contains one subdirectory per project, each with README.md"
    )
    parser.add_argument("--original", action="store_true", help="Run the prior 60 development examples")
    parser.add_argument("--repo", help="Limit to one owner/project")
    args = parser.parse_args()
    base = ROOT.parent / "readmes" if args.original else ROOT
    with (base / "questions.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if not args.repo or args.repo == r["repo"]]
    if not rows:
        parser.error("No queries for that project")
    torch.set_num_threads(1)
    encoder = LazyE5(device="cpu")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(COLUMNS)
    for repo in dict.fromkeys(r["repo"] for r in rows):
        path = args.directory / repo.split("/")[1] / "README.md"
        subset = [r for r in rows if r["repo"] == repo]
        print(repo, hashlib.sha256(path.read_bytes()).hexdigest(), file=sys.stderr)
        writer.writerows(search(path, subset, encoder))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
