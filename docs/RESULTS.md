# Ingra benchmark results

[Overview](../README.md) · [CSV](../benchmarks/results.csv) · [Checkpoints](METHOD.md) · [1.0 default-checkpoint validation](VALIDATION.md)

![Comparison across BEAM, LongMemEval-S and LoCoMo](assets/card.png)

| Benchmark | Questions per reader | Mean input, Standard → Ingra | Change | Result, Standard → Ingra |
| --- | ---: | ---: | ---: | ---: |
| BEAM | 700 | 3,196 → 1,372 | −57.1% | 13.8 → 23.7% rubric score |
| LongMemEval-S | 124 | 3,134 → 899 | −71.3% | 18.2 → 40.6% accuracy |
| LoCoMo | 300 | 3,743 → 820 | −78.1% | 19.4 → 53.2% accuracy |

The summary gives each of ten readers equal weight. The 11,240 reader–question comparisons reuse 1,124 questions. They are correlated across readers and within histories. A higher observed score does not establish a statistically significant improvement for every model.

## Protocol

- **Standard** uses the most recent history that fits in chronological order. Each reader reserves 256 output tokens, space for the instructions and question, and a 400-token safety margin.
- **Ingra** uses multilingual E5-small, keyword search, a learned walk and a question-dependent passage filter. The nominal passage budgets were 1,292, 3,340 and 7,436 for 2k, 4k and 8k windows respectively. Prompts were trimmed to fit the reader. These runs used one retrieval pass. They excluded the calendar handler, a passage verifier and the fallback ladder.
- **Input tokens** include instructions, selected history and question. The figures come from the reader and exclude generated tokens, the embedding pass and any grading prompt. The summary chart uses a 4,000-token scale and the per-model charts use 8,000. Scores use a 0–100% scale.
- **Scoring** used Qwen3-32B after generation. Empty answers count as zero. The automated judge can accept an inadequate response or reject a valid paraphrase. These are local comparisons, with no official leaderboard claim.

Run `python benchmarks/summarize.py` from the repository root to reproduce the summary from the [per-model totals](../benchmarks/results.csv). The CSV stores the score as a fraction. It includes all ten readers for both methods. It does not contain prompts or answers. Repeating the generation and grading runs requires the original datasets, reader builds, templates, tokenizer settings, evaluation splits and judge. This release provides inference and aggregate verification.

## Benchmark: BEAM

[BEAM](https://huggingface.co/datasets/Mohammadta/BEAM) supplies 35 histories of about 500,000 tokens each, with 20 questions per history. We scored each rubric requirement with 0, ½ or 1, averaged within each question, then averaged across the 700 questions per reader. This adaptation uses a rubric even for ordering tasks.

![BEAM results for ten readers](assets/beam.png)

## Benchmark: LongMemEval-S

[LongMemEval-S](https://github.com/xiaowu0162/LongMemEval) tests memory across sessions. Earlier development used 376 of the 500 questions. This table uses the other 124, including 94 answerable and 30 unanswerable questions. Of the 30, 27 have a related question in the earlier training pool. Those 27 related questions were excluded from fitting the passage router. The transfer walk used no LongMemEval examples. The benchmark informed development, so this is a development-exposed subset.

![LongMemEval-S results for ten readers](assets/longmem.png)

## Benchmark: LoCoMo

[LoCoMo](https://github.com/snap-research/locomo) contributes 30 questions from each of ten conversations. The reported history length includes formatting and uses the mean across the ten reader tokenizers. Each conversation used the walk fitted without its half of the conversations.

![LoCoMo results for ten readers](assets/locomo.png)

## Runtime and failure cases

A separate incremental indexing test used three 100-turn histories on an RTX 3090 and a Ryzen 7 2700X. Adding 500 tokens, counted with E5-small across the question and answer, took 42.5 ms on average. This excludes question retrieval and generation. Indexing cost depends on history length. A provider charging a fixed rate per input token would charge less for the input portion. Prefill caching, indexing overhead and generated output affect total latency and cost.

The system can discard a necessary passage. In a separate synthetic test with plausible distractions, accuracy on 2,646 multiple-choice questions per reader was 20.9% with distracting history and 40.4% after retrieval. The 441 two-hop questions scored 20.0% and 19.7% respectively. The experiment changed both prompt length and content. It cannot establish that shorter prompts alone prevented context degradation.

## Readers

The reader names below identify the local GGUF builds. The windows are the limits used for these tests, which can differ from a model’s advertised maximum.

| Reader | GGUF file | Window |
| --- | --- | ---: |
| SmolLM | SmolLM-1.7B-Instruct-v0.2-Q8_0.gguf | 2k |
| Phi-2 | phi-2.Q8_0.gguf | 2k |
| OLMo 2 | OLMo-2-0425-1B-Instruct-Q8_0.gguf | 4k |
| StableLM 2 | stablelm-2-zephyr-1_6b.Q8_0.gguf | 4k |
| Granite 3.0 | granite-3.0-2b-instruct-Q8_0.gguf | 4k |
| Phi-3 Mini | Phi-3.1-mini-4k-instruct-Q8_0.gguf | 2k |
| Llama 2 | llama-2-7b-chat.Q4_K_M.gguf | 4k |
| Falcon 3 | Falcon3-1B-Instruct-Q8_0.gguf | 8k |
| SmolLM2 | SmolLM2-1.7B-Instruct-Q8_0.gguf | 8k |
| Gemma 2 | gemma-2-2b-it-Q8_0.gguf | 8k |
