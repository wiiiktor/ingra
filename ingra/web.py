"""Serve the local conversation graph at http://127.0.0.1:8765/."""
from __future__ import annotations

import argparse
import asyncio
import os
import re
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .chat import Chat
from .llm import LLM
from .memory import Memory

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "static"
CONV = Path(os.environ.get("INGRA_CONVERSATIONS", Path.home() / ".ingra" / "conversations"))
BASE_URL = os.environ.get("INGRA_BASE_URL", "http://127.0.0.1:8090/v1")
MODEL = os.environ.get("INGRA_MODEL", "") or None
API_KEY = os.environ.get("INGRA_API_KEY", "none")
EFFORT = os.environ.get("INGRA_EFFORT", "")
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")

app = FastAPI(title="Ingra")
state: dict = {"embedder": None, "chats": {}, "lock": asyncio.Lock()}


def embedder():
    if state["embedder"] is None:
        from .lazy_embedder import LazyE5
        state["embedder"] = LazyE5(device=os.environ.get("INGRA_EMBED_DEVICE") or None)
    return state["embedder"]


def llm() -> LLM:
    extra = {}
    if EFFORT:
        extra["chat_template_kwargs"] = {"reasoning_effort": EFFORT}
    return LLM(BASE_URL, MODEL, API_KEY, extra=extra)


def chat_of(name: str) -> Chat:
    if not NAME_RE.match(name):
        raise HTTPException(400, "a conversation name is 2-41 lowercase letters, digits or dashes")
    if name not in state["chats"]:
        graph = Memory(budget=int(os.getenv("INGRA_BUDGET", "1292")), embedder=embedder(),
                       selector=os.getenv("INGRA_SELECTOR", "default"))
        c = Chat(llm(), graph, max_tokens=int(os.getenv("INGRA_OUTPUT", "256")))
        p = CONV / f"{name}.jsonl"
        if p.exists():
            c.load(p)
        state["chats"][name] = c
    return state["chats"][name]


def part_dict(g: Memory, i: int) -> dict:
    p = g.parts[i]
    return {"i": p.i, "turn": p.turn, "k": p.k, "n": p.n, "session": p.session, "head": p.head, "who": p.who,
            "text": p.text}


class Msg(BaseModel):
    message: str
    date: str = ""
    conversation: str = "you"


@app.get("/")
async def index():
    return RedirectResponse("/web/")


@app.get("/api/info")
async def info():
    return {"live": True, "model": MODEL, "budget": int(os.getenv("INGRA_BUDGET", "1292"))}


@app.get("/api/conversation")
async def conversation(name: str = "you"):
    async with state["lock"]:
        c = chat_of(name)
        g = c.graph
        await asyncio.get_running_loop().run_in_executor(None, g._index)
    snap = g.snapshot(max_text=4000)
    return {"name": name, "turns": c.turns, "sessions": c.session, "parts": snap["parts"], "similar": snap["similar"],
            "hubs": {w: v for w, v in snap["hubs"].items() if len(v) <= 12}}


@app.post("/api/chat")
async def chat(m: Msg):
    text = m.message.strip()
    if not text:
        raise HTTPException(400, "empty message")
    if len(text) > 8000:
        raise HTTPException(400, "a message is at most 8,000 characters")
    date = m.date or time.strftime("%Y/%m/%d (%a) %H:%M")
    async with state["lock"]:                       # one turn at a time: the graph is rebuilt between turns
        c = chat_of(m.conversation)
        t0 = time.time()
        out = await c.turn(text, date=date[:10] if not m.date else date)
        await asyncio.get_running_loop().run_in_executor(None, c.graph._index)
        CONV.mkdir(parents=True, exist_ok=True)
        path = CONV / f"{m.conversation}.jsonl"
        temp = path.with_suffix(".tmp")
        c.save(temp)
        temp.replace(path)
    g = c.graph
    return {"reply": out["reply"], "read": out["read"], "prompt_tokens": out["prompt_tokens"],
            "level": out["level"], "levels": out["levels"], "full": out["full"],
            **({"interval": out["interval"]} if "interval" in out else {}),
            "parts": [part_dict(g, i) for i in out["added"]],
            "similar": {i: [(j, round(s, 3)) for j, s in g.sim[i]] for i in out["added"]},
            "turns": c.turns, "sec": round(time.time() - t0, 1)}


app.mount("/web", StaticFiles(directory=WEB, html=True), name="web")


def main() -> None:
    import uvicorn
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", choices=["127.0.0.1", "localhost"])
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", timeout_graceful_shutdown=3)


if __name__ == "__main__":
    main()
