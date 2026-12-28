# Learning which passages to remove

This experiment places a small filter after the learned graph walk. The released Memory class selects the route output. The filter can discard passages from a packed read and cannot recover evidence missing from it. Its input order is the original retrieval rank. The caller restores chronological order for the reader.

## Inference

Use Python 3.10+ and NumPy. Pass a fitted version 1 checkpoint to `ingra.passage_filter.PassageFilter`. The experiment uses normalized multilingual E5-small embeddings with 384 dimensions. Provide one vector per packed passage, in selection order, plus the BM25 ranking at the reader's budget. Use the same speaker labels and session headers used for the walk. Dates in the experiment contain YYYY/MM/DD.

```python
from ingra.passage_filter import PassageFilter
from ingra.question_walk import filter_packed

from ingra.memory import WEIGHTS
selector = PassageFilter(WEIGHTS / "policy.npz")
# graph has E5-small and a loaded walker. lexical has the same parts with no embedder.
_, original = graph.read(question, "learned", budget=budget)
_, keywords = lexical.read(question, "search", budget=budget)
reads = filter_packed(selector, graph, question, question_date,
                      original["chosen"], keywords["chosen"])
shown = graph.show(reads["route"])
```

The helper reuses indexed embeddings. When a reader trims an overlong prompt, pass both lists after that trimming step. To use the selector outside MemGraph, pass the question, date, query vector, list of `Passage` objects, passage vector matrix and BM25 IDs to `selector.select`.

For exact replication, supply the labelled text of each passage and vectors computed from its embedding text. The runner rounds vectors to float16 before feature extraction. It retains the original reader template, chronological display and output cap. The three filters keep the first passage and at least two passages when available.

| Output | How it chooses |
| --- | --- |
| `exclude` | Scores the chance of a passage coming from a source turn with 60 shallow boosted trees over 38 features. |
| `route` | Adds question predictions about multiple sources, prior assistant replies and time. The threshold is more permissive for questions predicted to need multiple sources. |
| `answer` | Adjusts routed scores with a regularized estimate of how removing a passage affects reader answers. |
| `short` | Takes the first N passages from the original ranking, where N is the length of the answer-aware selection. Token counts can differ. |

## Building the training observations

On each fitting question, grade the full original response and three responses to prompts with some passages removed. Keep the question, grade rubric and reader settings fixed.

- `risk` removes one plausible distractor. For the experiment, restrict candidates to passages outside marked turns when available. Choose the largest sum of reciprocal walk rank, reciprocal BM25 rank (zero when absent) and 0.05 for a numeric detail. Ranks start at one.
- `half_a` and `half_b` remove complementary sets after shuffling the passage IDs. The experiment seeds Python's random generator with the concatenation of 28012, the question ID and the reader name. Keep the original ranking among retained passages.
- Supply one grade change per deletion set. Assigning the same change to each deleted passage would overstate what the intervention shows.

Generate training rows with `features(question, date, qvec, passages, docs, lexical_ids)` and `question_features(question, qvec)` from the inference module. Use a single JSON object per line for each fitting question and reader. Convert NumPy arrays to lists.

| Field | Training contents |
| --- | --- |
| `qid`, `reader` | Question ID and reader name |
| `ids`, `turns` | Lists of unique passage IDs and their corresponding source-turn IDs |
| `features`, `query` | Passage feature matrix and question feature vector |
| `marked` | All evidence turn IDs for the fitting question |
| `tasks` | Three booleans for multiple marked turns, single-session assistant, temporal reasoning |
| `full` | Binary answer grade before removal |
| `trials` | Map from each intervention name to an object containing `keep` (remaining IDs) and `grade` (0 or 1) |

## Fitting

Install scikit-learn for training. Run from the repository root with the package available on the Python path.

```sh
python3 -m scripts.train_passage_filter trials.jsonl split.json policy.npz
python3 -m pytest -q tests/test_passage_filter.py tests/test_train_passage_filter.py
```

The split file contains four disjoint ID arrays named `fit`, `dev`, `test` and `quarantine`. The trainer rejects unexpected or duplicate rows, missing readers and related held-out base IDs. Check for duplicate normalized questions in the source dataset before creating feature rows. The experiment uses 279 training, 70 development, 124 evaluation and 27 quarantined IDs. Development and evaluation are inference only. The three small training readers are Phi-3 Mini, Granite 3.0 2B and SmolLM2.

Five folds grouped by question provide out-of-fold question and passage predictions. Every question and reader gets equal total weight in the evidence model. A ridge regression then predicts the grade change for each deletion mask from the aggregate features of the removed passages, controlling for reader, mask size and intervention. The fit uses the lower fifth percentile of the best score per reachable marked turn to set each threshold. This training target does not guarantee 95% recall in another dataset.

## Separate check inside the graph walk

`ingra.question_walk.routed_walk` evaluates the transfer walk with a question-dependent second step. It changes the number of sources from 8 to 92 and shifts the second-step mixture logit by up to 1.5. At a multi-source probability of 0.5 the original 50-source walk runs unchanged. Use a dedicated model instance under inference mode because the function temporarily changes one setting and registers a hook. The function restores both even if inference fails. The answer comparisons keep the original walk fixed so they isolate passage removal.

## Interpretation

The original transfer checkpoint was trained without LongMemEval. The filter was trained on a disjoint subset of LongMemEval. Report its results separately. Evidence annotations apply to turns, so an unmarked passage can still be useful, and a retained fragment can omit the decisive fact. Inspect gains and losses against the full read and the matched-count control before considering any production change.
