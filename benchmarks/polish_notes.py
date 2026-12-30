"""Score note retrieval on three public files. Run from obsidian-experts."""

from pathlib import Path
from itertools import permutations
import re
import numpy as np
import torch
from ingra import Memory
from ingra.lazy_embedder import LazyE5

torch.set_num_threads(1)
totals = np.zeros(6, dtype=int)
print("File order / BM25 / E5 / hybrid / learned / E5 first / interleaved")
pliki = ["README.md", "docs/Koncepcja.md", "docs/Wyniki.md"]
proby = [
    ("344 766", "Ile znaków ma zbiór testowy?"),
    ("20260627", "Jakie ziarno losowania ustalono przy podziale notatek?"),
    ("2,99", "Ile znaków przypada na token w surowym tekście?"),
    ("128", "Ile tokenów naraz widzi sieć?"),
    ("2,0458", "Jaki wynik w bitach na znak uzyskał model n-gramowy?"),
    ("77,1", "Jaką perpleksję na zbiorze walidacyjnym miał GPT uczony na rozłożonych notatkach?"),
    ("865", "Ile tysięcy kontekstów pamięta model szóstego rzędu?"),
    ("0,7", "Jaką temperaturę ustawiono przy generowaniu próbek?"),
    ("0,45", "Jak duża była początkowa przewaga n-gramu przed wydłużeniem treningu?"),
    ("256", "Jaki wymiar wektora zaproponowano na kolejną iterację?"),
]
model = LazyE5(device="cpu")
for kolejnosc in permutations(pliki):
    m = Memory(embedder=model)
    akapit = [
        a for p in kolejnosc for a in re.split(r"\n\s*\n", Path(p).read_text(encoding="utf-8").strip())
    ]
    for i, a in enumerate(akapit):
        indeksy = m.add(i, a)
        assert indeksy == [i]
    assert len(akapit) == 30, "Check the document revision"
    wyniki = []
    for liczba, pytanie in proby:
        cel = {
            i for i, a in enumerate(akapit) if re.search(r"(?<!\d)" + re.escape(liczba) + r"(?!\d)", a)
        }
        assert cel
        bm = m.rank(pytanie, "lexical")[0]
        e5 = np.argsort(-(m.vecs @ m.embedder.query(pytanie)), kind="stable").tolist()
        graf, razem, _ = m.rank(pytanie, "learned")
        wspolnie = list(dict.fromkeys(i for para in zip(e5, graf) for i in para))
        pinned = m.rank(pytanie, "e5_first")[0]
        assert pinned == list(dict.fromkeys([e5[0]] + list(graf)))
        wyniki.append(
            [1 + min(r.index(i) for i in cel) for r in (bm, e5, razem, graf, pinned, wspolnie)]
        )
    hits = (np.array(wyniki) <= 3).sum(axis=0)
    print("".join(Path(x).name[0] for x in kolejnosc), *hits)
    totals += hits
print("Total", *totals)
