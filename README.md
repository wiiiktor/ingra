# Ingra

Ingra gives small language models memory across long conversations. It keeps every turn in a local graph and selects a few relevant passages for each question. The reader can be any model behind an OpenAI-compatible chat endpoint.

[Watch the graph](https://wiiiktor.github.io/ingra/) · [Run locally](#run-locally) · [Results by model](docs/RESULTS.md) · [How it works](docs/METHOD.md)

![Mean input tokens and results for Standard and Ingra across ten models. BEAM scores rose from 13.8 to 23.7 percent, LongMemEval-S accuracy from 18.2 to 40.6 percent, and LoCoMo accuracy from 19.4 to 53.2 percent.](docs/assets/card.png)

**Standard** sends the newest turns that fit the model’s window. **Ingra** searches the entire history and sends selected passages in chronological order. Each comparison uses the same reader and questions. The left bars show the full prompt, including instructions and the question. BEAM uses rubric scores. The other two benchmarks measure answer accuracy.

The 57–78% range compares mean input tokens across ten readers on each benchmark. These are local evaluations with 2k, 4k and 8k windows. LongMemEval-S uses a 124-question subset. The walk checkpoint varies by benchmark. [See the protocol, limitations and raw totals](docs/RESULTS.md).

## Try a conversation

A visitor asks where the spare key for the observatory dome is. The answer was recorded in the second session. Several sessions later, someone mentions fixing the dome motor.

In the [recorded example](https://wiiiktor.github.io/ingra/), the graph selects two of 24 messages. Granite 3.0 2B finds the blue atlas on the library desk with either prompt. It receives **117 tokens** with Ingra and **614** with the whole conversation. The example uses a fictional history and real model replies.

## Run locally

Use Python 3.10 or later in a virtual environment. The first call downloads [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small). The walk and routing weights ship with Ingra.

```bash
git clone https://github.com/wiiiktor/ingra.git
cd ingra
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ".[memory,web]"
python examples/observatory.py
```

The example prints selected passages without calling a chat model. To ask your own questions, point Ingra at a running chat server. It can discover the first model from the server’s `/models` endpoint, or you can set `INGRA_MODEL` explicitly.

```bash
INGRA_BASE_URL=http://127.0.0.1:8090/v1 ingra
```

Open [localhost:8765](http://127.0.0.1:8765/). The web app stores conversations as plain text in `~/.ingra/conversations/`. The configured reader receives the question and selected passages. Use a local endpoint for private conversations. The public demo only replays the fictional example.

## Retrieve passages in Python

```python
from ingra import Memory

memory = Memory(budget=1292)
memory.add(0, "I left the spare dome key inside the blue atlas.", 1, "2025-03-02", "user")
memory.add(1, "The atlas is on the library desk.", 1, "2025-03-02", "user")
memory.add(2, "We repaired the dome motor.", 2, "2025-03-05", "user")

context, info = memory.read("Where is the spare dome key?")
print(context)         # Selected passages in time order
print(info["chosen"])  # Graph part IDs in relevance order
```

The budget estimates the size of the retrieved passages. Use your reader’s tokenizer to enforce an exact context limit. Set `INGRA_BUDGET` and `INGRA_OUTPUT` to change the web app’s defaults of 1,292 estimated passage tokens and 256 output tokens.

## How it works

1. **Index the conversation.** Split long turns while preserving the original text. Connect neighboring messages, rare shared terms and similar passages.
2. **Find starting points.** Combine keyword matches with E5-small similarity. The embedder loads vocabulary rows as it encounters them.
3. **Follow the links.** A learned two-step walk weighs relationships such as speaker, session and distance between turns. It can retrieve a reply that never repeats the question’s keywords.
4. **Select the prompt.** A small router estimates which evidence the question needs. A passage filter removes less useful matches. The reader gets the remaining text in order.

The router and passage filter together occupy 83.5 KiB. The walk has 610,710 parameters. The embedder and your reader are separate. No extra language model grades passages during retrieval.

## Results and limitations

<details>
<summary>Benchmark: BEAM · 35 histories · 700 questions per reader</summary>

![Input tokens and BEAM rubric scores by model](docs/assets/beam.png)

</details>

<details>
<summary>Benchmark: LongMemEval-S · 124 evaluation questions per reader</summary>

![Input tokens and LongMemEval-S answer accuracy by model](docs/assets/longmem.png)

</details>

<details>
<summary>Benchmark: LoCoMo · 10 conversations · 300 questions per reader</summary>

![Input tokens and LoCoMo answer accuracy by model](docs/assets/locomo.png)

</details>

Fewer input tokens can reduce input charges. Indexing and retrieval also take time. In a separate test, adding a 500-token question and answer averaged **42.5 ms** on an RTX 3090 and Ryzen 7 2700X. We did not measure end-to-end speedup. Cached prompts can change the trade-off.

The graph can miss evidence, especially when an answer needs several distant messages. In a separate controlled test of 441 two-hop questions, accuracy was 19.7% with Ingra and 20.0% with distracting history. The benefit varies by task.

[All 60 results as CSV](benchmarks/results.csv) · [Evaluation details](docs/RESULTS.md) · [Model and data notes](docs/METHOD.md) · [Contributing](CONTRIBUTING.md)

## License

Ingra’s original source code is released under the [Unlicense](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for the bundled visualization, font, model and training data information.
