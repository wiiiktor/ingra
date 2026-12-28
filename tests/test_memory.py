import asyncio
import hashlib
import json

import numpy as np
import pytest

from ingra import Memory,Chat
from ingra.memory import WEIGHTS
from ingra.memgraph import MemGraph
from test_memgraph import BagEmbedder


class Vectors(BagEmbedder):
    def _v(self, s):
        return np.tile(super()._v(s),6) / np.sqrt(6)


def test_weight_manifest():
    for key, entry in json.loads((WEIGHTS / "manifest.json").read_text()).items():
        assert hashlib.sha256((WEIGHTS / (key+".npz")).read_bytes()).hexdigest()==entry["sha256"]


@pytest.mark.parametrize("checkpoint", ["fold0","fold1","transfer"])
def test_routed(checkpoint):
    import torch
    torch.set_num_threads(2)
    g = Memory(embedder=Vectors(),checkpoint=checkpoint)
    b = MemGraph(None)
    q = "Where are the project plans?"
    assert g.read(q)[1]["chosen"] == []
    for i, t in enumerate(["I need the project plans.", "They are in the attic.", "Prepare the bins."] + ["News about the weather."] * 21):
        for graph in (g,b):
            graph.add(i,t,i//2, f"Week {i//2}","Sam")
        if i==0:
            assert g.read(q)[1]["chosen"]==[0]
    assert g.read(q,"lexical",budget=90)[1]["chosen"]==b.read(q,"search",budget=90)[1]["chosen"]
    text, info = g.read(q,budget=150)
    assert text==g.show(info["chosen"])
    assert 2<=len(info["chosen"])<=len(info["packed"])<len(g.parts)
    assert set(info["chosen"])<=set(info["packed"])
    assert g.read(q,budget=150)[0]==text
    assert g.read(q,budget=1)[0]==""
    assert g.read(q,exclude=set(info["chosen"]))[1]["chosen"]


def test_single_reader_call():
    class Reader:
        calls = 0
        async def chat(self,msgs,**kwargs):
            self.calls+=1
            return "OK", ""
    c = Chat(Reader(),Memory(embedder=Vectors()))
    asyncio.run(c.turn("Remember the blue notebook."))
    out=asyncio.run(c.turn("Which notebook?"))
    assert out["read"] and not out["full"] and c.llm.calls==2
