# When does a shorter prompt help?

[Protocol and per-model results](VALIDATION.md) · [Counts behind the charts](../benchmarks/validation-groups.csv) · [Use Ingra locally](../README.md#run-locally)

We compared the same ten local GGUF readers on 300 held-out chats with generated questions. Each pair uses one reader and one question. **Standard** supplies the most recent text that fits. **Ingra** selects passages from the whole history with its default checkpoint. Both use the same instructions, sampling settings and answer allowance. We ran llama-server on an RTX 3090 and used Qwen3-32B for grading.

The charts are different views of the same experiment. They overlap. Do not sum rows across charts. Input bars run left from zero to 6,000 tokens and include the chat template, instructions and question. Accuracy bars run right from zero to 100%. Changes use unrounded scores in percentage points. The subgroup comparisons are exploratory. Some groups have more small readers or harder questions.

## Full conversations

Mean input fell from 3,015 to 536 tokens across the 3,000 pairs. On the 1,153 pairs where Standard included the **entire conversation**, accuracy went from **39.1% to 44.2%**. Ingra gained 189 correct answers and lost 130. Of the 59 net additional correct answers, 51 came from correctly identifying missing information. On answerable questions alone, the difference was 289 versus 297 correct out of 922.

![All questions, full histories and truncated histories, with the full-history cases split by answer availability](assets/validation/overview.png)

These results cannot establish that shorter prompts alone caused the gain. Passage selection also changes what the reader sees. The graders can make mistakes. This experiment measured reader input, without measuring end-to-end speed.

## History that already fit

The full prompt here includes all messages, the question and formatting before selection. In the longest group that fit, the readers were already seeing at least 4,096 tokens. The accuracy difference there was 0.6 points. Smaller windows cannot contribute to every length group.

![Full-history comparison by unfiltered prompt length](assets/validation/full-history.png)

## Reader windows

We used three 2k readers, four 4k readers and three 8k readers. Each model ran at one window size. A change across groups combines differences in models and window sizes. It does not predict the effect of resizing a particular model’s window.

![Matched accuracy and reader input by configured window](assets/validation/windows.png)

## Models below two billion parameters

These are desktop measurements on the five smallest models in the study. Mobile memory use, battery life, latency and native app support were outside the experiment.

![Five GGUF readers below two billion parameters](assets/validation/small.png)

## How far back was the evidence?

For the 240 answerable questions we counted the messages after the most recent annotated source turn. Each question contributes ten reader comparisons. When the latest source was at least 15 messages back, the readers got 113 of 670 answers right with Standard and 216 with Ingra.

![Input and accuracy by number of messages after the last source turn](assets/validation/recency.png)

## Current and previous information

Thirty questions ask for the current value and another 30 for a previous value. The final two rows use only cases where every message fit. The conversations and question mix differ between the current and previous groups.

![Accuracy on updates, split by current and previous facts](assets/validation/changes.png)

## Missing answers

The first three rows measure correct abstentions. The last row measures answer accuracy on questions with an answer. “Not mentioned” is useful only when the information is genuinely missing.

![Correct abstentions with complete and truncated histories, plus a comparison with answerable questions](assets/validation/missing.png)

## Question types

The largest gain among these categories was on changed information. Both methods scored 53 of 600 on event dates. Retrieving the right message can still leave the reader to interpret a relative date.

![Facts, changed information, multiple sources and event dates](assets/validation/questions.png)

## Multiple sources

For each of 60 questions requiring several messages, we checked the saved selection before any reader-specific trimming. We counted a source turn as found if any of its fragments was selected. This check uses annotations only after retrieval. The selector found every source turn for 30 questions. These may have been easier questions, so the two groups do not isolate the effect of retrieving one more passage.

![Multi-source questions split by whether every annotated source turn was selected](assets/validation/evidence.png)

## Full prompt length

Here the bucket is the token count of the complete templated conversation and question, even when too long for the reader. Each reader uses its own tokenizer. The bars show what the reader actually received after truncation or retrieval.

![Token counts and accuracy by original prompt length](assets/validation/length.png)

The experiment used the Python retrieval interface below. In an application, count the final templated prompt with your reader’s tokenizer. Both arms here reserved 256 output tokens and a 400-token margin. The public package can connect to an OpenAI-compatible server. The reported numbers were measured on llama-server.

```python
from ingra import Memory

def select_history(rows, question, date):
    memory = Memory()
    for turn, text, session, heading, speaker in rows:
        memory.add(turn, text, session, heading, speaker)
    context, info = memory.read(question, date=date)
    return context, info["chosen"]
```
