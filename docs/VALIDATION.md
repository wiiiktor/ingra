# Ingra 1.0 on held-out conversations

[Charts by length, window and question type](VALIDATION_GROUPS.md) · [Results by reader](https://github.com/wiiiktor/ingra/releases/tag/v1.0) · [Earlier benchmarks](RESULTS.md) · [Model details](METHOD.md)

This comparison tests the retrieval defaults a user gets with `Memory()`. The three earlier benchmarks used different walk checkpoints. In particular, the default walk trained on LoCoMo, so running it again on LoCoMo would give it a training advantage.

## Results

Across the ten readers, Ingra used **82.2% fewer input tokens** on average (3,015 → 536). Accuracy went from **33.0% to 46.9%** (+13.8 percentage points). All ten readers scored higher on this sample. Individual gains ranged from 2.0 to 30.0 percentage points. Of the 3,000 paired responses, 667 went from wrong to right, 252 went from right to wrong and 2,081 kept the same grade. Every Ingra prompt was shorter than its paired Standard prompt.

![Ingra 1.0 mean prompt length and graded accuracy on 300 held-out histories](assets/validation.png)

[Download the aggregate counts](../benchmarks/validation.csv) or run `python benchmarks/summarize.py` from the repository root. Each row below shows Standard → Ingra. The last column uses unrounded accuracy and is measured in percentage points.

| Reader | Pairs | Mean input | Saved | Accuracy | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM · 1.7B · 2k | 300 | 1,389 → 528 | 62.0% | 15.7% → 37.3% | +21.7 pp |
| Phi-2 · 2.7B · 2k | 300 | 1,388 → 507 | 63.5% | 19.0% → 39.7% | +20.7 pp |
| OLMo 2 · 1.0B · 4k | 300 | 3,076 → 483 | 84.3% | 38.0% → 40.0% | +2.0 pp |
| StableLM 2 · 1.6B · 4k | 300 | 3,125 → 518 | 83.4% | 32.3% → 47.3% | +15.0 pp |
| Granite 3.0 · 2.0B · 4k | 300 | 3,188 → 555 | 82.6% | 37.7% → 64.7% | +27.0 pp |
| Phi-3 Mini · 3.8B · 2k | 300 | 1,391 → 558 | 59.9% | 26.7% → 56.7% | +30.0 pp |
| Llama 2 · 7.0B · 4k | 300 | 3,202 → 573 | 82.1% | 45.0% → 53.7% | +8.7 pp |
| Falcon 3 · 1.0B · 8k | 300 | 4,541 → 553 | 87.8% | 32.0% → 35.0% | +3.0 pp |
| SmolLM2 · 1.7B · 8k | 300 | 4,580 → 571 | 87.5% | 38.0% → 40.3% | +2.3 pp |
| Gemma 2 · 2.6B · 8k | 300 | 4,269 → 512 | 88.0% | 46.0% → 54.0% | +8.0 pp |
| All readers | 3,000 | 3,015 → 536 | 82.2% | 33.0% → 46.9% | +13.8 pp |

## Where the difference came from

| Subset | Pairs | Mean input | Saved | Accuracy | Change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole history fit | 1,153 | 3,441 → 527 | 84.7% | 39.1% → 44.2% | +5.1 pp |
| History required truncation | 1,847 | 2,749 → 541 | 80.3% | 29.2% → 48.5% | +19.3 pp |
| Answerable | 2,400 | 3,012 → 535 | 82.2% | 25.5% → 37.6% | +12.1 pp |
| Missing information | 600 | 3,028 → 540 | 82.2% | 63.2% → 83.8% | +20.7 pp |
| Facts | 600 | 3,053 → 475 | 84.4% | 44.7% → 63.7% | +19.0 pp |
| Event dates | 600 | 3,027 → 466 | 84.6% | 8.8% → 8.8% | +0.0 pp |
| Current information | 300 | 3,181 → 502 | 84.2% | 41.0% → 56.3% | +15.3 pp |
| Previous information | 300 | 3,040 → 442 | 85.4% | 23.7% → 47.3% | +23.7 pp |
| Multiple sources | 600 | 2,856 → 726 | 74.6% | 16.2% → 26.2% | +10.0 pp |

The first two rows separate histories that fit the available space from those that required truncation. The reader mix and conversation lengths differ across those groups. The five rows after “Missing information” break down the answerable questions. A missing-information response is correct when the judge accepts that the answer is unavailable.

The retrieval log contains a fragment of every annotated source turn for 59 of 60 event-date questions and 30 of 60 multiple-source questions. Finding a source turn does not guarantee that the selected fragment contains the answer or that the reader can interpret a relative date.

## Answer length

Standard reached the 256-token generation limit 396 times and produced 62 empty answers. The corresponding counts for Ingra were 197 and 3. The main scores include all of these answers.

In a follow-up check, both methods produced nonempty responses under the limit in 2,432 pairs. Accuracy in this subset was 34.6% for Standard and 46.9% for Ingra. Selecting pairs by answer length changes the sample, so this is a descriptive check only.

## Uncertainty and verification

Resampling the 300 histories gives a 95% bootstrap interval of 81.1–83.3% for input savings and +11.4 to +16.3 percentage points for the accuracy change. The 10,000 resamples preserve the question-type counts and keep all ten responses to the same question together. The intervals describe variation across histories for this mix of questions and readers. They exclude judge bias and changes in the population of conversations.

We checked all 6,000 logged prompts and answers against the frozen passage selections, reader token counts and saved grading decisions. The CSV contains aggregate totals. Raw histories and responses remain private.

## What stayed fixed

The 1.0 wheel uses the same retrieval code and numerical weights as 0.3.1. All ten readers receive passages selected by the same transfer checkpoint and router, with a default budget of 1,292 estimated passage tokens. The selected passages were saved before generating reader answers. We used one read per question and no auxiliary chat model, calendar calculator or reader retry with more history.

| Frozen component | SHA-256 |
| --- | --- |
| Transfer walk | `7361e763fa32bac085d092dfc688c105e836aec0cf7a1b4b46649d0acef9bc04` |
| Router | `57b5fe3f985e7699108dfb6ff034fa9b9affe8039e4cbbedfadc1ffee5e0c37e` |
| Experiment manifest | `13cc236b3977720debb512fca75ebd64b4784214d496d0c875cb25dec4c73eb1` |
| Retrieval plan manifest | `dd97a373464d8f15a0ddabfa9d1a5ce1fc724ea24a1497cff873d2258f8bf37a` |

## How we chose the conversations

The evaluation pool contains 500 histories held out from fitting, drawn from 4,745 generated multi-session histories built on [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M) backgrounds. Earlier retrieval experiments used this data family. The split holds out conversations, while the training and test distributions can still share vocabulary and question patterns.

We checked the reserved history IDs and compared normalized questions and messages with the remaining 4,245 histories, LoCoMo and LongMemEval-S. We excluded histories with repeated messages of at least 70 characters and disallowed repeated questions. The same checks screened for repetition within the candidate pool. They do not detect all paraphrases, short repeated messages or possible exposure during reader pretraining.

Of 378 eligible histories, a seeded selection (310024) chose 300 distinct histories with one question each, before reader generation. We used 60 questions per category.

| Category | Task |
| --- | --- |
| Fact | Recall a detail. |
| Event | Recall an event. |
| Update | Distinguish current and previous information, 30 questions each. |
| Multiple sources | Combine details from several messages. |
| Missing information | Recognize that the requested information is absent. |

## How we compared answers

On an RTX 3090 we ran the [same ten GGUF readers](RESULTS.md#readers) through llama.cpp. Each pair used the same reader, question, date, template and instructions. The readers had 2k, 4k or 8k windows and temperature zero. Both arms reserved 256 output tokens and a 400-token margin.

- **Standard** keeps the newest text that fits the remaining window, including a partial oldest message when needed. When the conversation fits, the reader gets all of it.
- **Ingra** searches the complete history and provides selected passages in time order. If necessary, the lowest-ranked passages are removed to fit the same limit.

Token counts come from the reader and cover the entire input, including chat formatting. They exclude answer generation, embedding and grading. Lower input counts alone do not measure end-to-end speed.

Qwen3-32B grades each response against the question and reference answer using the LongMemEval binary rubric and a separate abstention prompt for missing information. The judge receives no method label. Empty responses count as wrong. Failed grading requests remain pending. Generated references and automated judgments can contain mistakes.

Each completed row compares 300 pairs. The ten readers reuse the same 300 questions, so the combined result has 3,000 pairs and 300 distinct histories. This is a separate internal validation. It does not change the BEAM, LongMemEval-S or LoCoMo scores.
