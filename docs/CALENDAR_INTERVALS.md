# Calendar intervals in Ingra

A question about the time between two posts can return a Python day count directly. The chat response includes the two posting dates and their source part IDs. This skips text generation for that answer. It still uses the graph’s existing embedder when one is configured.

```python
from ingra.chat import Chat
from ingra.memgraph import MemGraph

async def example(llm):
    graph = MemGraph(None)
    graph.add(0, "I am confirming release approval.", 1, "2024-02-28 · Ops", "Anne")
    graph.add(1, "We are announcing public launch.", 2, "2024-03-01 · Ops", "Peter")
    chat = Chat(llm, graph)
    result = await chat.answer(
        "How many days between the message confirming release approval "
        "and the message announcing public launch?"
    )
    assert result["reply"] == "2 days"
    assert result["interval"]["dates"] == ["2024-02-28", "2024-03-01"]
    assert result["interval"]["sources"] == [[0], [1]]
    assert result["prompt_tokens"] == []
```

## Choosing the route

- By default, the direct route handles a limited set of English questions about two messages, posts, reports or updates. It uses the date in each heading. It counts calendar days by subtraction, giving zero for posts on the same day. It does not interpret dates embedded in message bodies.
- Each description is searched independently using term frequencies, short phrases, start and finish cues, and the graph’s existing embedding vectors when available. Named authors restrict eligible results. The route can select a related post that is wrong. The scores are not probabilities.
- Missing evidence, tied dates across competing posts, reversed chronology, unsupported units and unsupported question formats fall through to the usual reader. Direct answers have level zero and empty prompt token counts. The `read` field includes every part of both source messages. `Chat.turn` still saves the question and reply.
- Set `direct_intervals=False` to run the original reader on every question.
- Set `project_intervals=True` to enable the experimental earlier project ranker for milestone and next-assignment questions. It needs multilingual E5-small, chronological messages with named authors and headings like `2025-03-07 · Engineering`. Its first request creates a separate cache of plain message vectors. This optional ranker can be inaccurate even with the correct project group.

## Evaluation boundaries

The new route was tested on 32 pairs of paraphrased posts from eight synthetic [GroupMemBench](https://huggingface.co/datasets/kimperyang/GroupMemBench) chats. Direct Python got 22 day counts right, with both intended source messages in 17. It declined two questions. With author names the same pairs yielded 23 correct intervals and 20 exact pairs of messages. These are custom questions on post dates. No claim is made for general milestone accuracy.

The optional project ranker uses the earlier fit that excluded topic 01 in the [EverMemBench-Dynamic](https://huggingface.co/datasets/EverMind-AI/EverMemBench-Dynamic) study. Its two decision tree ensembles are stored as JSON. The earlier evaluation used different fits for each excluded topic. The new post search only recovered one of ten named milestones when replayed on that study, so it is limited to explicit posting questions in chat.

Run `python3 -m pytest -q tests/test_calendar_answer.py` from the repository root.
