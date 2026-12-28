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
        page = client.get("/")
        assert page.status_code == 200 and 'id="liveSend"' in page.text
        assert 'id="btnPlay"' not in page.text
        assert client.get("/web/memory/index.json").status_code == 404
        assert client.get("/api/conversation",params={"name":"../invalid"}).status_code==400
        assert client.post("/api/chat",json={"message":" "}).status_code==400
        assert client.post("/api/chat",json={"message":"Remember my compass."}).json()["reply"]=="OK"
        web.state["chats"].clear()
        assert client.get("/api/conversation").json()["turns"]==2
        response=client.post("/api/chat",json={"message":"Where is my compass?"}).json()
        assert response["read"] and response["turns"]==4 and not response["full"]
        assert len((tmp_path/"you.jsonl").read_text().splitlines())==4
