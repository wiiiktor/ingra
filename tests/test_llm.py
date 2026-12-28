"""The model client: empty replies are retried on another provider; refusals are not retried."""
import asyncio
import json

import httpx

import ingra.llm as llm_mod
from ingra.llm import LLM


def sse(*chunks: dict) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def chunk(provider: str, content: str = "", finish: str | None = None, **delta) -> dict:
    return {"provider": provider, "choices": [{"delta": {"content": content, **delta}, "finish_reason": finish}]}


def run(responses: list[bytes]) -> tuple[LLM, list[dict], tuple[str, str] | Exception]:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, content=responses[len(sent) - 1], headers={"content-type": "text/event-stream"})

    async def no_sleep(_):
        return None

    llm = LLM("https://openrouter.ai/api/v1", "some/model", "key")
    llm.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    real_sleep, llm_mod.asyncio.sleep = llm_mod.asyncio.sleep, no_sleep
    try:
        out = asyncio.run(llm.chat([{"role": "user", "content": "hi"}], max_tokens=50))
    except Exception as e:  # noqa: BLE001
        out = e
    finally:
        llm_mod.asyncio.sleep = real_sleep
    return llm, sent, out


def test_empty_reply_is_retried_without_that_provider():
    llm, sent, out = run([sse(chunk("HiddenThinker", finish="length")),
                          sse(chunk("GoodCo", '{"answer": "x"}'), chunk("GoodCo", finish="stop"))])
    assert out == ('{"answer": "x"}', "")
    assert len(sent) == 2
    assert "provider" not in sent[0]
    assert sent[1]["provider"]["ignore"] == ["HiddenThinker"]
    assert llm.avoid == {"HiddenThinker"}


def test_refusal_is_not_retried():
    llm, sent, out = run([sse(chunk("SafeCo", refusal="blocked"), chunk("SafeCo", finish="content_filter"))])
    assert out == ("", "")
    assert len(sent) == 1
    assert llm.errors.get("refused") == 1 and not llm.avoid
