"""A small client for any OpenAI-compatible chat endpoint (Strata, vLLM, llama.cpp, Ollama,
OpenRouter, OpenAI ...). Ingra stays model-agnostic: point INGRA_BASE_URL at any of them."""
from __future__ import annotations

import asyncio
import json
import re
import sys
from typing import Callable

import httpx


class Interrupted(Exception):
    """Raised from a delta callback to abandon a call (e.g. the operator changed the policy)."""


class Retryable(Exception):
    """A rate limit or server error: worth another try after a pause."""


class Looping(Exception):
    """Raised from a delta callback when the model repeats itself; carries the text so far."""


class LLM:
    def __init__(self, base_url: str, model: str | None = None, api_key: str | None = None, extra: dict | None = None):
        import os
        self.base = base_url.rstrip("/")
        # extra request fields, e.g. {"reasoning": {"enabled": false}} on OpenRouter (env INGRA_LLM_EXTRA as JSON).
        # On OpenRouter answers come without thinking unless told otherwise (the note edits ask for it per call).
        env = os.environ.get("INGRA_LLM_EXTRA")
        default = {"reasoning": {"enabled": False}} if "openrouter.ai" in base_url else {}
        self.extra = extra if extra is not None else (json.loads(env) if env else default)
        self.model = model
        self.key = api_key or "none"
        # a whole long log read in one call can take longer than 20 minutes on one GPU: INGRA_LLM_TIMEOUT in seconds
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(float(os.environ.get("INGRA_LLM_TIMEOUT", 1200)),
                                                              connect=10))
        self.tokens_in = 0
        self.tokens_out = 0
        self.errors: dict[str, int] = {}     # retried failures by kind, e.g. an upstream error inside the stream
        # OpenRouter serves a model through several providers, and some ignore "thinking off": the model then thinks
        # in a hidden channel and returns nothing when the token limit cuts it. Such a provider is skipped from then on.
        self.avoid: set[str] = set()

    def _h(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"}

    async def resolve(self) -> str:
        if not self.model:
            r = await self.client.get(self.base + "/models", headers=self._h())
            r.raise_for_status()
            self.model = r.json()["data"][0]["id"]
        return self.model

    async def chat(self, messages: list[dict], **kw) -> tuple[str, str]:
        """chat_once with retries for rate limits, server errors and dropped connections."""
        for attempt in range(4):
            try:
                return await self.chat_once(messages, **kw)
            except (httpx.TransportError, Retryable) as e:
                kind = str(e)[:120] or type(e).__name__
                self.errors[kind] = self.errors.get(kind, 0) + 1
                print(f"LLM retry {attempt + 1}: {kind}", file=sys.stderr, flush=True)
                if attempt == 3:
                    raise
                await asyncio.sleep((2, 6, 15)[attempt])
        raise RuntimeError("unreachable")

    async def chat_once(self, messages: list[dict], *, max_tokens: int = 4096, temperature: float = 0.6,
                        on_delta: Callable[[str, str], None] | None = None,
                        schema: dict | None = None, extra: dict | None = None,
                        usage: dict | None = None) -> tuple[str, str]:
        """Stream one completion. Returns (content, reasoning). `on_delta(kind, text)` sees every
        piece as it arrives; kind is "content" or "reasoning". `usage`, if given, receives this call's
        token counts ("in", "out") and finish reason, so concurrent calls on one client can be told apart."""
        body = {"model": await self.resolve(), "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True,
                "stream_options": {"include_usage": True}}
        if self.extra:
            body.update(self.extra)
        if extra:
            body.update(extra)
        if schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "schema": schema}}
        if self.avoid:
            prefs = dict(body.get("provider") or {})
            prefs["ignore"] = sorted(set(prefs.get("ignore") or []) | self.avoid)
            body["provider"] = prefs
        content, reasoning, raw = [], [], []
        provider = finish = refusal = None
        async with self.client.stream("POST", self.base + "/chat/completions", json=body,
                                      headers=self._h()) as r:
            if r.status_code >= 400:
                body = (await r.aread())[:400]
                if r.status_code in (408, 409, 425, 429) or r.status_code >= 500:
                    raise Retryable(f"LLM HTTP {r.status_code}: {body!r}")
                raise RuntimeError(f"LLM HTTP {r.status_code}: {body!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                if len(raw) < 4:
                    raw.append(line[:300])
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except json.JSONDecodeError:
                    continue
                err = j.get("error")
                if err:      # OpenRouter reports an upstream failure inside a stream that began with HTTP 200
                    msg = err.get("message", err) if isinstance(err, dict) else err
                    code = err.get("code", "") if isinstance(err, dict) else ""
                    raise Retryable(f"stream error {code}: {msg}")
                u = j.get("usage")
                if u:
                    self.tokens_in += u.get("prompt_tokens", 0) or 0
                    self.tokens_out += u.get("completion_tokens", 0) or 0
                    if usage is not None:
                        usage["in"] = usage.get("in", 0) + (u.get("prompt_tokens", 0) or 0)
                        usage["out"] = usage.get("out", 0) + (u.get("completion_tokens", 0) or 0)
                provider = j.get("provider") or provider
                for ch in j.get("choices", []):
                    finish = ch.get("finish_reason") or finish
                    d = ch.get("delta") or {}
                    refusal = d.get("refusal") or refusal
                    rc = d.get("reasoning_content") or d.get("reasoning")
                    if rc:
                        reasoning.append(rc)
                        if on_delta:
                            on_delta("reasoning", rc)
                    c = d.get("content")
                    if c:
                        content.append(c)
                        if on_delta:
                            on_delta("content", c)
        text, think = "".join(content), "".join(reasoning)
        if usage is not None:
            usage["finish"] = finish
        if refusal:                       # the provider's safety filter declined: asking again would not help
            self.errors["refused"] = self.errors.get("refused", 0) + 1
            print(f"LLM refused by {provider}: {str(refusal)[:200]}", file=sys.stderr, flush=True)
        elif not text.strip() and not think.strip():
            if provider and "openrouter.ai" in self.base:
                self.avoid.add(provider)
            print("LLM empty reply; stream began: " + " | ".join(raw), file=sys.stderr, flush=True)
            raise Retryable(f"empty reply from {provider or 'the server'} (finish: {finish})")
        if "</think>" in text:            # servers that inline the reasoning
            pre, text = text.split("</think>", 1)
            think = (think + pre.replace("<think>", "")).strip()
        return text.strip(), think


def _objects(text: str) -> list[str]:
    """Top-level balanced {...} spans, in order, ignoring braces inside strings."""
    spans, depth, start, in_str, esc = [], 0, 0, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"' and depth > 0:
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(text[start:i + 1])
    return spans


def extract_json(text: str, want: str | None = None) -> dict | None:
    """The last JSON object in a reply (fenced ```json blocks first, then any balanced object).
    With `want`, the last object that has that key wins over objects without it, so a stray
    tool-call-shaped object after the real answer does not hide it."""
    cands = [m.group(1) for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)]
    cands += _objects(text)
    found = []
    for s in reversed(cands):
        for t in (s, re.sub(r",\s*([}\]])", r"\1", s)):
            try:
                v = json.loads(t)
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict):
                if want is None or want in v:
                    return v
                found.append(v)
                break
    return None if want else (found[0] if found else None)
