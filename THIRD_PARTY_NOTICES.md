# Third-party notices and data provenance

The [Unlicense](LICENSE) covers Ingra’s own source code. Third-party work retains its own terms.

## Local graph viewer

The graph viewer bundles Three.js, 3d-force-graph and related packages. [Full package notices](ingra/static/vendor/NOTICES.txt) accompany the JavaScript. The exact dependency versions are in the [lockfile](ingra/static/build/package-lock.json). The Ubuntu font is © Canonical Ltd and distributed under the [Ubuntu Font Licence](ingra/static/vendor/fonts/UBUNTU-FONT-COPYRIGHT.txt).

Model files for the reader, grader and pretrained embedder are not distributed here.

## Retrieval and training

- The [multilingual E5-small model](https://huggingface.co/intfloat/multilingual-e5-small) is downloaded on first use and has its own MIT license.
- The included numerical graph weights were trained using [LoCoMo](https://github.com/snap-research/locomo), Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*. The source dataset has [CC BY-NC 4.0 terms](https://github.com/snap-research/locomo/blob/main/LICENSE.txt). The transfer fit also used generated questions and planted facts in histories derived from [WildChat](https://huggingface.co/datasets/allenai/WildChat-1M).
- The passage filter used a training subset of [LongMemEval](https://github.com/xiaowu0162/LongMemEval), Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*.
- The opt-in project date ranker used [EverMemBench-Dynamic](https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic). The post-date checks used custom questions based on [GroupMemBench](https://huggingface.co/datasets/kimperyang/GroupMemBench). The main results also evaluate [BEAM](https://huggingface.co/datasets/Mohammadta/BEAM).
- The optional pair selector uses [MuSiQue](https://github.com/StonyBrookNLP/musique) training questions and supporting passages (Trivedi et al.), generated conversation questions and controlled examples. The question classifier also uses histories derived from WildChat. The controlled evaluation uses the [2WikiMultihopQA](https://github.com/Alab-NII/2wikimultihop) development split (Ho et al.) and constructed personal scenarios. The note retrieval check uses [SlayerLabs public documentation](https://github.com/slayerlabs/micro-models/tree/df1c984a9d3be6e5bb2092dbc89d2a220b2825f7/obsidian-experts), which is downloaded separately.

The repository includes aggregate evaluation statistics and learned parameters. It excludes the original datasets, raw training examples and reader logs. Review the applicable source terms when evaluating reuse of the trained weights, particularly for commercial purposes. The source-code dedication does not grant rights to third-party material.
