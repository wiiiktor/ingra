import json

from fastapi.testclient import TestClient
from ingra import web
from test_memory import Vectors

def test_local_viewer_and_history(tmp_path, monkeypatch):
    class LocalReader:
        async def chat(self,messages,**kwargs):
            return "OK", ""

    monkeypatch.setattr(web,"CONV",tmp_path)
    monkeypatch.setattr(web,"llm",lambda:LocalReader())
    monkeypatch.setattr(web,"embedder",Vectors)
    monkeypatch.setitem(web.state,"chats",{})
    with TestClient(web.app) as client:
        assert client.get("/").status_code==200
        assert client.get("/web/memory/observatory.json").json()["evidence"]==[4]
        assert client.get("/api/conversation",params={"name":"../invalid"}).status_code==400
        assert client.post("/api/chat",json={"message":" "}).status_code==400
        assert client.post("/api/chat",json={"message":"Remember my compass."}).json()["reply"]=="OK"
        web.state["chats"].clear()
        assert client.get("/api/conversation").json()["turns"]==2
        response=client.post("/api/chat",json={"message":"Where is my compass?"}).json()
        assert response["read"] and response["turns"]==4 and not response["full"]
        assert len((tmp_path/"you.jsonl").read_text().splitlines())==4


def test_example_sources():
    data=json.loads((web.WEB/"memory"/"observatory.json").read_text())
    arm=data["questions"][0]["arms"]["graph"]
    assert arm["tokens"]==117 and data["turns"]==len(data["parts"])==24
    assert set(data["evidence"])<=set(arm["chosen"])
    assert "blue atlas" in data["parts"][4]["text"]
