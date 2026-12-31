# What disappears when you drop half the question?

If a user asks about both a React sidebar and a network protocol, a search can easily return two general descriptions of the project. I tried removing half the question to measure which part of the README each half actually needs.

**[Off Grid AI · credentials and embeddings](OGAM.md)** · **[twinny · the sidebar and the protocol](twinny.md)**

These are experiments built on Ingra 1.1. The released package stays unchanged. All results measure retrieval of designated README lines. No answer model or judge was used.

## Two slots for two questions

Each query consists of two explicit questions, A and B. Each method returns exactly two distinct indexed passages. Twelve cases require two different source lines. Four have both answers on one line. The linked posts include every query and its source lines.

| Method | Both lines found, 12 cases | Shared line found, 4 cases | All 16 |
|---|---:|---:|---:|
| Learned graph ranking | 2 | 4 | 6 |
| First E5 hit, then graph | 2 | 4 | 6 |
| Alternate E5 and graph | 4 | 4 | 8 |
| E5 on the whole query | 8 | 4 | 12 |
| E5 on each half separately | 9 | 4 | 13 |
| E5 with one half removed at a time | **11** | **4** | **15** |

**What changed?** For each passage, compute three cosine similarities with multilingual E5-small. Let `a` and `b` be the scores for the two halves, and `w` the score for the whole query. In the first slot, use `a + (w − b)`. In the second, use `b + (w − a)`. Each passage gets credit for matching its half and for how much that half contributes to the whole. A passage matching both halves equally keeps its whole-query score.

The independent method uses just `a` and `b`. Both methods maximize the sum of slot scores subject to choosing distinct passages. Only the best two candidates for each slot are needed. The evaluation checks if all required lines appear in the pair, in either order. The target lines never enter selection.

The new scoring rule uses three question embeddings instead of one for whole-query E5, or two for separate searches. The same document vectors are reused. The two-passage limit does not fix the exact token count. The graph controls use the learned ranking before packing or filtering. This is a document retrieval comparison, separate from the optional chat pair selector.

The examples were written for these two public files with AI assistance, after inspecting the single-question results. They have an explicit question mark between halves. The gain over separate searches was two cases, both on twinny. It remains unclear whether the method helps on ordinary conversations, implicit follow-up questions or tasks requiring a second search conditioned on the first answer.

## What happens when one part changes?

I paired all six [earlier questions](../readmes/questions.csv) within each of ten other README files. That gives 150 pairs, each tested in both orders. These are 300 related tests made from 60 known questions. They deliberately combine questions that can be answered independently. No pair requires using the first answer to discover the second.

| E5 ranking with two passages | Both sources found, 300 queries | Correct in both orders, 150 pairs | Source set changed on reversal, 150 pairs |
|---|---:|---:|---:|
| Whole question | 61 | 24 | 47 |
| Separate searches | **154** | **77** | **0** |
| Remove one half at a time | 153 | 76 | 8 |
| Use removal only when the top hits coincide | 152 | 76 | **0** |

The initial advantage of removing one half disappeared. Relative to separate searches it fixed 17 cases and broke 18. When I kept the first question and replaced only the second with one of four alternatives, separate searches lost the previously retrieved first source in **4 of 864** comparisons. The removal rule lost it in **42 of 848**. Each denominator counts only comparisons where that method found the first source before the swap.

There is a labeling problem too. Ten of those 17 fixes concern the same LLamaSharp question about GPU layers. Separate searches retrieved [advice about setting GpuLayerCount](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L191). The removal rule found [the marked example](https://github.com/SciSharp/LLamaSharp/blob/6f31540862e83e5eca7fb05a0deb8c3d36afbf96/README.md#L127). If both count, the separate and removal scores become 164 and 153. This is a sensitivity check identified after looking at the results. The table keeps the original labels.

For independent questions I would start with separate searches. A useful training test would change a single fact in a question and check whether the evidence for the unchanged part survives. Several passages can support the same fact, so the labels should allow equivalent sources.

## When the description and value are on separate lines

I also tried routing a matching code comment to the following command and adding extra searchable text for comments and table headings. A key combines a command with its comment, or a table row with its section and column names. A key can raise a passage's score but never occupies its own result slot.

| Top-three source retrieval | Earlier 60 questions | 16 new single questions |
|---|---:|---:|
| E5 | 52 | 15 |
| Pass the comment score to the next line | 53 | 15 |
| Redirect and add searchable keys | 54 | 15 |
| Learned graph | 44 | 14 |
| E5 first, then graph | 49 | 15 |
| Best keyed result first, then graph | 51 | 15 |

The earlier examples informed the design. The [ShellGPT chat length setting](https://github.com/TheR1D/shell_gpt/blob/a082bd5327ce0c4ef5a0284d9060e833be9444a6/README.md#L367) moved from rank 20 to 1 in vector search. The [llamafile permission command](https://github.com/mozilla-ai/llamafile/blob/a8022388d26e25ec7f7d4bd34a020662ac16a250/README.md#L53) moved from 8 to 1. Neither method added a top-three hit on the two new files. A comment might itself be the answer, and automated links can point to the wrong line. The key experiment is separate from the two-question experiment above.

## Reproduce the checks

Use Python 3.12 with Ingra 1.1 and its memory dependencies. Place the two pinned README files in `examples/OGAM/README.md` and `examples/twinny/README.md` under the current working directory. Run from this benchmark directory. The scripts read Markdown as text. They do not execute any commands from the source files. The first call may download multilingual E5-small.

```bash
python check.py examples
python paired.py examples
python controls.py examples
```

The simple Markdown parser assigns one turn to each nonempty line except triple-backtick fences. The normal Ingra splitter can split long lines. The paired test uses the raw text and no extra keys. The single-question test additionally constructs keys for eligible lines that fit in a single part. The parser is heuristic and only handles simple Markdown. A designated line can have an equivalent answer elsewhere in the file. Exact ranks can vary with hardware and numerical precision.

- [Queries and pinned revisions](questions.csv) · [Single-query ranks](new.csv) · [Earlier ranks](dev.csv) · [Earlier questions and revisions](../readmes/questions.csv). Use `python check.py examples --original` for the earlier files, each under its repository name.
- [Two-part questions and line labels](paired.csv) · [First run](paired-results.csv) · [Replay with graph controls](controls.csv). The output columns contain line numbers in retrieval order. To score, count a hit when both labels occur among the two returned numbers. A repeated label only has to appear once.
- [Recombined queries and returned line numbers](recombined.csv) · [Script](recombine.py). To repeat the order and replacement tests, use `python recombine.py --directory examples > replay.csv` with the ten earlier files, then `python recombine.py --summarize replay.csv`. The two target line numbers identify the questions within each project. Run the summary on `recombined.csv` to check the published totals without downloading the source files.
