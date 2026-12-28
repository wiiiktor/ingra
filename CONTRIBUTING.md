# Contributing to Ingra

Run these commands in a Python 3.12 virtual environment from the repository root.

```bash
python -m pip install -e ".[memory,web,test]"
python -m pytest -q
python benchmarks/summarize.py
```

The unit tests use deterministic fixture vectors and bundled weights. They need no API key or reader. The observatory example downloads E5-small on first use.

For a retrieval change, include a small synthetic example, the expected source IDs and a test. Keep evaluation questions out of training. Report both the evidence found and the answer score whenever possible. State the checkpoint, input budget and reader settings. A change to cost or token count can matter even when the answer is unchanged.

The optional graph viewer is in `ingra/static`. To rebuild its JavaScript bundle, change to `ingra/static/build` and run `npm ci` followed by `npm run build`. Keep dependency notices in sync with the lockfile.

Please use invented examples in bug reports. Remove credentials, private messages, raw model logs and local file paths before sharing a reproduction.
