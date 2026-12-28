"""multilingual-e5-small with a vocabulary that loads itself as the conversation goes.

The model is 118M parameters, but 96M of them are its vocabulary (250k tokens x 384). A conversation uses a few
thousand distinct tokens. So only the 12 layers (~21M) are loaded; a token's row is read from the weight file (memory
mapped, nothing else read) the first time a text uses it and kept from then on. Every language works, and the vectors
are exactly those of the full model.

    emb = LazyE5()                     # ~21M parameters in memory
    emb.docs(["Moja siostra przeprowadziła się do Denver."])
    emb.loaded                         # vocabulary rows read so far
"""
import numpy as np

BASE = "intfloat/multilingual-e5-small"
WORDS = "embeddings.word_embeddings.weight"


class LazyE5:
    def __init__(self, model: str = BASE, device: str | None = None, batch: int = 32, max_len: int = 512):
        import torch
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        self.torch, self.name, self.batch, self.max_len = torch, model, batch, max_len
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        cfg = AutoConfig.from_pretrained(model)
        cfg.vocab_size = 1                                   # the vocabulary is not built: its rows come lazily
        self.model = AutoModel.from_config(cfg)
        self._file = safe_open(hf_hub_download(model, "model.safetensors"), "pt")
        state = {k: self._file.get_tensor(k) for k in self._file.keys() if k != WORDS and not k.startswith("pooler")}
        state[WORDS] = self.model.embeddings.word_embeddings.weight.data
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device).eval()
        self._rows = self._file.get_slice(WORDS)
        self._slot = {}                                       # token id -> row in self._table
        self._table = torch.zeros(0, cfg.hidden_size, device=self.device)

    @property
    def loaded(self) -> int:
        return len(self._slot)

    def _load(self, ids) -> None:
        new = sorted({int(i) for i in ids} - self._slot.keys())
        if not new:
            return
        rows = self.torch.stack([self._rows[i:i + 1][0] for i in new]).to(self.device)
        for k, i in enumerate(new):
            self._slot[i] = len(self._table) + k
        self._table = self.torch.cat([self._table, rows])

    def _run(self, texts: list[str]) -> np.ndarray:
        torch, out = self.torch, []
        for lo in range(0, len(texts), self.batch):
            b = self.tok(texts[lo:lo + self.batch], padding=True, truncation=True, max_length=self.max_len,
                         return_tensors="pt")
            self._load(b["input_ids"].flatten().tolist())
            idx = torch.tensor([[self._slot[int(i)] for i in row] for row in b["input_ids"]], device=self.device)
            mask = b["attention_mask"].to(self.device)
            with torch.inference_mode():
                h = self.model(inputs_embeds=self._table[idx], attention_mask=mask,
                               token_type_ids=torch.zeros_like(mask)).last_hidden_state
                v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)     # mean pooling, as the model card
                out.append(torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self._table.shape[1]), dtype=np.float32)

    def docs(self, texts: list[str]) -> np.ndarray:
        return self._run(["passage: " + t for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self._run(["query: " + text])[0]
