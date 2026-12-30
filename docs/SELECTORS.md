# Choosing passages in Ingra 1.1

The default is the 1.0 routed read. Use **pair** when a question may need two related turns. Try **e5_first** if a strong vector match is slipping out of a short list of search results. The options are independent alternatives. Neither requires another LLM or an extra embedding model.

## Python and local chat

```python
from ingra import Memory

memory = Memory(selector="pair")
memory.add(0, "I hired Erin Watts to guide our hike.", session=1, who="user")
memory.add(1, "Erin Watts lives in Brighton.", session=8, who="user")
q = "Where does the guide I hired live?"

context, info = memory.read(q)
print(context, info["reason"])  # A short history may keep the default read.
control, _ = memory.read(q, selector="default")
pinned, meta = memory.read(q, selector="e5_first")

# For document search use the ranking before packing or filtering.
order, hybrid, details = memory.rank(q, "e5_first")
print(order[:3])
```

Choose the selector on the constructor for the whole conversation or pass it to a single routed read. Explicit graph and lexical modes use their own rankings. The web app accepts `INGRA_SELECTOR=pair ingra` or `INGRA_SELECTOR=e5_first ingra` at startup. Leave the variable unset for the default.

**Pair.** A classifier predicts how many sources the question needs. A two-source score of at least 0.72 is required. English temporal cues or a revision probability above 0.13 block the change. A tree ensemble considers the first 96 eligible E5 results plus the original read, looking for complementary terms, common names and semantic links. An accepted pair must include the original leading passage, span distinct turns and fit the budget. Otherwise the default read is kept. The two optional weight files total 642.4 KiB and load on demand. The classifier was fitted on 18,808 English training questions. Its behavior in other languages has not been validated.

**E5 first.** For a ranked list, move the best vector match to the front, preserving the relative order of the other learned results. For a routed read, give the best eligible match first claim on the budget, then keep the other selected passages that fit. An empty read stays empty. If the hit alone exceeds the budget, the original read stays in place. The returned context is chronological. The IDs in `info["chosen"]` are in priority order. With a custom embedder this option uses that embedder’s scores.

## Two facts in different sessions

![Default versus pair, 499 to 364 mean input tokens and 31.8% to 42.5% accuracy on two-hop questions. The largest gain is on personal scenarios.](assets/v11/pair.png)

The evaluation used 324 previously unseen constructed histories with WildChat backgrounds. Each had two supporting facts separated by at least one other session, a one-hop question and a two-hop question. There were 216 examples based on compositional 2WikiMultihopQA development questions with generated one-hop counterparts, and 108 from twelve personal scenarios with different distractions.

| Question group | Default | Pair | Difference in percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| One-hop | 69.10% | 70.52% | +1.42 | +0.68 to +2.28 |
| Two-hop | 31.82% | 42.50% | +10.68 | +7.84 to +13.46 |
| Two-hop on 2Wiki | 30.56% | 31.94% | +1.39 | −1.76 to +4.58 |
| Two-hop on personal scenarios | 34.35% | 63.61% | +29.26 | +23.61 to +35.09 |

Of the 346 net additional correct two-hop answers, **316 came from the personal scenarios**. The 2Wiki result is inconclusive. The two-hop selection included both marked turns in 268 of 324 histories, up from 256. The one-hop selection included the marked turn in 323, down from 324. This controlled comparison cannot tell us how often real user questions benefit.

Ten GGUF readers each answered 648 questions per method on one RTX 3090 with a 4,096-token window, a 256-token answer limit and an estimated 1,292-token retrieval budget. Token totals include the complete input. Identical prompts within a reader and question shared one answer. A local Qwen3-4B judge graded each distinct answer twice with the label order reversed. A positive mean signed score counted as correct. The 95% intervals resample complete histories 10,000 times within source, keeping readers together. The table compares the plain pair selector with the default in a three-method study that also tested a separate protection rule. The latter is excluded here.

[All ten readers and paired totals](../benchmarks/pairs.csv). The rows include aggregates and overlapping subgroups. The `current` columns refer to the unchanged default.

## Keeping the first vector result

![Top-three retrieval on ten Polish questions in six file orders. Default 34 of 60, E5 alone 42, E5 first 49 and interleaving 51.](assets/v11/notes-en.png)

On three public Polish documents, selecting E5’s best hit first moved the paragraph containing the correct vector dimension from ranks 8–10 to rank 1 in every order. The test checks whether the expected number appears in any of the first three paragraphs. The same ten questions were used in development and repeated for each of the six file orders. This is a retrieval check with no generated answers. Alternating the E5 and learned lists, skipping duplicates, scored highest here.

To reproduce it, install Ingra with the memory extra and run [polish_notes.py](../benchmarks/polish_notes.py) from the [pinned obsidian-experts directory](https://github.com/slayerlabs/micro-models/tree/df1c984a9d3be6e5bb2092dbc89d2a220b2825f7/obsidian-experts). It reads README, Koncepcja and Wyniki, splitting at blank lines into 30 paragraphs. The script uses CPU and multilingual E5-small. [Per-question ranks](../benchmarks/notes.csv) use R, K and W for those three documents.

**The chat result went the other way.** In a repeat of the [300-history validation](VALIDATION.md), the default scored 1,439/3,000 (47.97%) and E5 first scored 1,412/3,000 (47.07%). The paired difference was −0.90 points, with a 95% interval of −1.63 to −0.27. Mean input rose from 536 to 552 tokens. The pair selector retained the default on all 300 questions. Most questions requiring multiple sources needed three, so a pair was rarely appropriate.

The original 1.0 validation used the same default prompts and scored 46.9%. This repeat generated new completions and used Qwen3-32B for grading. It reused histories that informed development. The two-fact experiment above uses different histories, context windows and scoring. [Chat totals by reader](../benchmarks/e5_chat.csv)
