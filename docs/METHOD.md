# Retrieval and model notes

## From turns to a prompt

`Memory.add(turn, text, session, head, who)` stores a message. Use increasing integer turn IDs, one session number per conversation segment, a date or other readable heading, and a speaker name. Keep one memory per conversation. Calls that share a memory should be serialized.

1. Messages longer than 1,200 characters split at paragraph, sentence or word boundaries where possible. Joining the parts gives the original string.
2. The index combines BM25 postings, message embeddings, neighboring turns, rare word hubs and similar passages. E5-small embeds each passage with the speaker label. The full pretrained file is downloaded and mapped locally. The embedding table loads vocabulary rows on demand. A long or multilingual conversation can load many rows.
3. Retrieval fuses BM25 and embedding ranks. The search also seeds a personalized PageRank walk. A learned model mixes the search, that walk, and two learned steps over the graph. Its 48 heads consider the question, passage vectors, turn distance, speaker, session and shared terms.
4. Passage packing estimates a token budget from character counts. The router predicts evidence needs and applies a learned filter to the packed candidates. It can remove distractors but cannot recover an omitted message. The returned text is chronological. The IDs in `info["chosen"]` preserve retrieval rank.
5. The reader receives selected text and the question. It does not write memory summaries. No second generative model is needed for selection.

## Checkpoints

The default `Memory()` uses the transfer walk and the same frozen routing policy used in all three tables. The walk has 610,710 parameters per checkpoint. [Checksums and split metadata](../ingra/weights/manifest.json) identify the original files and the numerical arrays exported for this release. Each exported tensor was compared with its original. The public package loads the arrays with NumPy object loading disabled.

| Walk | Use in these results | Data boundary |
| --- | --- | --- |
| `transfer` | LongMemEval-S and default retrieval | 1,230 LoCoMo training questions and 9,058 generated questions in conversation histories. No LongMemEval or BEAM training examples for this walk. |
| `fold0` | BEAM and the first LoCoMo evaluation half | Excluded LoCoMo conversations 26, 30, 41, 42 and 43. |
| `fold1` | Second LoCoMo evaluation half | Excluded LoCoMo conversations 44, 47, 48, 49 and 50. |

For a specific checkpoint, use `Memory(checkpoint="fold0", budget=3340)`. The benchmark figures combine runs using the checkpoints indicated above. The default alone cannot reproduce every row. The router used 279 LongMemEval-S questions, with 70 for development, 124 for evaluation and 27 related questions set aside. The published choice is `route`. See [passage filter training](PASSAGE_FILTER.md).

Inference in the release was compared with 192 saved passage selections on an RTX 3090, covering eight separate histories, 64 question variants and three passage budgets. Every list of selected IDs matched. This checks implementation parity on the transfer checkpoint. It does not establish accuracy on new tasks.

## Integration choices

- `Memory.read(question, date="2025/03/06")` returns the selected text and metadata. The date is optional. Reader tokenization can differ from the estimate. Check the final prompt with the reader tokenizer if the window is strict.
- `Chat(llm, Memory(), max_tokens=256)` uses one routed read. Its web integration stores the conversation in JSON Lines. Local files contain the full text. Set `INGRA_CONVERSATIONS` to change the directory.
- `Chat(llm, MemGraph(None))` uses lexical retrieval and graph links without neural embeddings. This lower-level chat can ask for more memory and eventually include the entire history.
- Explicit questions about posting dates can use [calendar arithmetic](CALENDAR_INTERVALS.md). Pass `direct_intervals=False` for reader-only experiments. The optional project milestone ranker is off by default.
- `INGRA_EMBED_DEVICE` selects the embedding device. By default E5 uses CUDA when available and CPU otherwise. The graph walk runs on CPU.
- The web server binds to loopback and has no authentication. Run it locally. Conversations sent to a remote reader leave the machine. Configure `INGRA_API_KEY` through the process environment if your reader requires authentication.

## Scaling limits

The index retains text and passage embeddings in memory. Appending turns invalidates graph links. Similarity construction scans the graph in blocks and total comparison work grows quadratically with the number of parts. Query cost and memory use depend on history size, vocabulary and hardware. Repeated names, project deadlines and contradictory updates can lead to incorrect passages. Review the selected evidence when accuracy matters.
