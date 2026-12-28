# Ingra 1.0 on held-out conversations

[Results by reader](https://github.com/wiiiktor/ingra/releases/tag/v1.0) · [Earlier benchmarks](RESULTS.md) · [Model details](METHOD.md)

This comparison tests the retrieval defaults a user gets with `Memory()`. The three earlier benchmarks used different walk checkpoints. In particular, the default walk trained on LoCoMo, so running it again on LoCoMo would give it a training advantage.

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

Each completed row compares 300 pairs. The ten readers reuse the same 300 questions, so a combined result has 3,000 pairs and 300 distinct histories. This is a separate internal validation. It does not change the BEAM, LongMemEval-S or LoCoMo scores.
