"""Small synthetic tests keep the evaluation data and checkpoints private."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ingra.passage_filter import Passage, PassageFilter, boosted, choose, features
from ingra.question_walk import routed_walk, source_probability


def make_policy(root):
    # A single tree rewards a BM25 match. Synthetic harm offsets penalize
    # assistant messages, allowing the two scores to disagree.
    tree = np.array([[5, .5, 1, 2, 0], [0, 0, 1, 1, -1], [0, 0, 2, 2, 1]])
    harm = np.zeros(51)
    harm[16] = 2.
    path = root / "tiny.npz"
    np.savez(path, format=1, base_trees=tree[None], routed_trees=tree[None],
             base_bias=0., routed_bias=0., center=np.zeros(51), scale=np.ones(51),
             harm=harm, cut=np.zeros(3), router=np.zeros((3, 11)),
             intercept=np.array([2., 0., 0.]))
    return PassageFilter(path)


class PassageSelectionTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.policy = make_policy(Path(tmp.name))
        self.ps = [
            Passage(9, 7, 3, "user", "2020/04/12", "What did I reserve?"),
            Passage(2, 2, 1, "assistant", "2020/03/01", "Maybe a flight."),
            Passage(5, 5, 2, "user", "2020/04/10", "I booked a room."),
            Passage(3, 2, 1, "user", "2020/03/01", "The room has two beds."),
        ]
        self.args = ("What did I book?", "2020/04/14", np.array([1., 0.]),
                     self.ps, np.array([[1., 0.], [0., 1.], [1., 0.], [1., 0.]]), [2, 5])

    def test_selects_only_existing_passages_in_rank_order(self):
        result = self.policy.select(*self.args)
        self.assertEqual(result, dict(short=[9, 2], exclude=[9, 2, 5],
                                      route=[9, 2, 5], answer=[9, 5]))
        self.assertEqual(result, self.policy.select(*self.args))
        self.assertAlmostEqual(source_probability(self.policy, self.args[0], self.args[2]),
                               1/(1+np.exp(-2)))

    def test_minimum_and_first_passage_survive_high_cut(self):
        self.assertEqual(choose(np.array([-5.]), 50), [0])
        self.assertEqual(choose(np.array([-1., -2., -2.]), 0), [0, 1])
        self.assertEqual(choose(np.array([-3., -2., -1.]), 4), [0, 2])

    def test_missing_dates_and_no_lexical_hits_are_valid(self):
        p = Passage(2, 0, 0, "user", "", "")
        result = self.policy.select("", "", np.zeros(2), [p], np.zeros((1, 2)), [])
        self.assertTrue(all(ids == [2] for ids in result.values()))

    def test_invalid_candidates_are_rejected(self):
        for passages, vectors in [([], []), ([self.ps[0]]*2, np.ones((2, 2))),
                                  (self.ps, np.ones((3, 2))),
                                  (self.ps, np.full((4, 2), np.nan))]:
            with self.assertRaises(ValueError):
                features(*self.args[:3], passages, vectors, [])

    def test_tree_threshold_uses_float32(self):
        x = np.zeros((3, 38))
        x[:, 5] = [0.5, 0.5+1e-10, 0.5001]
        scores = boosted(x, self.policy.params, "base")
        np.testing.assert_equal(scores, [-1., -1., 1.])

    def test_graph_integration_is_read_only(self):
        from ingra.memgraph import MemGraph
        from ingra.question_walk import filter_packed

        class Embedder:
            def docs(self, texts):
                return np.tile([0., 1.], (len(texts), 1))

            def query(self, question):
                return np.array([0., 1.])

        graph = MemGraph(Embedder())
        self.assertTrue(all(not v for v in filter_packed(self.policy, graph, "", "", [], []).values()))
        for p in self.ps:
            graph.add(p.turn, p.text, p.session, p.date, p.speaker)
        with self.assertRaises(ValueError):
            filter_packed(self.policy, graph, "room", "", [0], [1])
        graph.read("room", "search")
        before = graph.show([0, 1, 2, 3])
        selected = filter_packed(self.policy, graph, "room", "", [0, 1, 2, 3], [1, 2])
        self.assertEqual(selected["answer"], [0, 2])
        self.assertNotIn("flight", graph.show(selected["answer"]))
        self.assertEqual(before, graph.show([0, 1, 2, 3]))

    def test_unknown_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.npz"
            np.savez(path, format=2)
            with self.assertRaises(ValueError):
                PassageFilter(path)


class QuestionWalkTest(unittest.TestCase):
    def test_restores_model_on_success_and_failure(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch dependency")

        class Dummy:
            hop2 = 50
            mix = torch.nn.Identity()

            def __call__(self, fail, qvec, search, walk):
                if fail:
                    raise RuntimeError("interrupted walk")
                return self.hop2, self.mix(qvec).tolist()

        m = Dummy()
        for p, count, bonus in [(0, 8, -1.5), (1, 92, 1.5), (.5, 50, 0)]:
            out = routed_walk(m, False, torch.zeros(4), None, None, p)
            self.assertEqual(out, (count, [0, 0, 0, bonus]))
            self.assertEqual(m.hop2, 50)
        with self.assertRaises(RuntimeError):
            routed_walk(m, True, None, None, None, 1)
        self.assertEqual(m(False, torch.zeros(4), None, None), (50, [0]*4))
        for p in (1.01, -.2, float("nan")):
            with self.assertRaises(ValueError):
                routed_walk(m, False, None, None, None, p)
