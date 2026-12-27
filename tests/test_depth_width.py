"""Fast CPU tests for fixed search controls, independent of model downloads."""
import copy
import unittest

import torch

from scripts.depth_width.analysis import paired, rank
from scripts.depth_width.prepare import check_splits
from src.models.qwen35_surgery import channel_map, layer_map


class DepthWidthTests(unittest.TestCase):
    def test_maps_reject_bad_groups_and_break_channel_ties_stably(self):
        self.assertEqual(layer_map(24, 20, 2), (list(range(8)) + list(range(12, 24)), []))
        self.assertEqual(layer_map(24, 28, 5)[1], [24, 25, 26, 27])
        with self.assertRaises(ValueError):
            layer_map(24, 22, 1)
        with self.assertRaises(ValueError):
            layer_map(24, 20, -1)
        self.assertEqual(channel_map(torch.ones(3), 5).tolist(), [0, 1, 2, 0, 1])
        self.assertEqual(channel_map(torch.tensor([4., 1., 4.]), 2).tolist(), [0, 2])
        with self.assertRaises(ValueError):
            channel_map(torch.tensor([1., float("nan")]), 1)

    def test_split_overlap_uses_normalized_prompts(self):
        with self.assertRaisesRegex(ValueError, "Overlap"):
            check_splits({"dev": [{"prompt": "Ａ  B"}], "final": [{"prompt": "a\tb"}]})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            check_splits({"dev": [{"prompt": "a"}, {"prompt": "A"}]})

    def test_selection_and_best_variant_when_control_wins(self):
        scores = {"original": {"sampled": 310, "greedy": 61}, "shallow": {"sampled": 309, "greedy": 63},
                  "deep": {"sampled": 309, "greedy": 64}}
        self.assertEqual(rank(scores), ("original", "deep"))
        scores["shallow"]["sampled"] += 2
        self.assertEqual(rank(scores), ("shallow", "shallow"))

    def test_question_paired_bootstrap_aligns_ids_and_weights_gold_tokens(self):
        scores = [dict(id=str(i), family="dev_complex", correct=i, samples=6,
                       nll_sum=2, gold_tokens=2 + 4 * i, no_eos=0) for i in (0, 1)]
        base = {"split_sha256": "abc", "sampled": {"scores": scores},
                "greedy": {"scores": [{**s, "samples": 1} for s in scores]}}
        changed = copy.deepcopy(base)
        for mode in ("greedy", "sampled"):
            changed[mode]["scores"].reverse()
        for s in changed["sampled"]["scores"]:
            s["correct"] += 2
            s["nll_sum"] += 1
        stats = paired(base, changed, draws=100)
        self.assertAlmostEqual(stats["all"]["gold_nll"]["delta"], .25)
        self.assertAlmostEqual(stats["all"]["pass6"]["delta"], .5)
        for bound in stats["complex"]["pass1"]["ci95"]:
            self.assertAlmostEqual(bound, 1 / 3)
        changed["split_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "different questions"):
            paired(base, changed, draws=100)
