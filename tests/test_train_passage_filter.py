"""Small fully synthetic intervention dataset covering split protection and export."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    from scripts.train_passage_filter import fit, validate
except ModuleNotFoundError as ex:
    if ex.name != "sklearn":
        raise
    fit = None

from ingra.passage_filter import PassageFilter


@unittest.skipIf(fit is None, "optional scikit-learn training dependency")
class TrainingTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.split = {
            "fit": [str(i) for i in range(25)],
            "test": ["held_abs"], "dev": ["dev"], "quarantine": [],
        }
        self.records = []
        for j, q in enumerate(self.split["fit"]):
            query = rng.normal(size=14).tolist()
            for model in ["a", "b"]:
                x = rng.normal(size=(6, 38))
                x[0, 0] = 100
                self.records.append(dict(
                    qid=q, reader=model, query=query, features=x.tolist(),
                    ids=[4, 8, 0, 1, 2, 9], turns=[2, 3, 0, 1, 1, 4],
                    marked=[2, 4] if j % 2 else [2],
                    tasks=[j % 2, j % 3 == 0, j % 4 == 0], full=j % 2,
                    trials={"risk": dict(keep=[4, 0, 1, 2, 9], grade=1),
                            "half_a": dict(keep=[4, 0, 2], grade=0),
                            "half_b": dict(keep=[8, 1, 9], grade=1)},
                ))

    def test_refuses_unexpected_or_duplicate_rows(self):
        for wrong in ("held_abs", "dev", "1"):
            with self.assertRaises(ValueError):
                validate([dict(self.records[0], qid=wrong)] + self.records[1:], self.split)
        with self.assertRaises(ValueError):
            validate(self.records[:-1], self.split)

    def test_related_and_overlapping_ids_fail_closed(self):
        for wrong in ("0_abs", "0"):
            with self.assertRaises(ValueError):
                validate(self.records, dict(self.split, test=[wrong]))

    def test_rejects_mismatched_deletions(self):
        self.records[0]["trials"]["half_b"]["keep"] = [4, 1, 9]
        with self.assertRaises(ValueError):
            validate(self.records, self.split)

    def test_numpy_checkpoint_round_trip(self):
        params = fit(self.records, self.split)
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "policy.npz"
            np.savez(file, **params)
            policy = PassageFilter(file)
            r = self.records[0]
            choices = policy.decide(np.array(r["features"]), np.array(r["query"]))
            self.assertEqual(set(choices), {"answer", "exclude", "route"})
            for ids in choices.values():
                self.assertEqual(ids, sorted(set(ids)))
                self.assertEqual(ids[0], 0)
                self.assertLess(max(ids), 6)
