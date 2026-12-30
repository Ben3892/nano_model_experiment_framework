"""Check nested maps, copy exclusion and exact FFN-only tensor transfer."""
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.ffn_only.prepare import nested_maps
from scripts.ffn_only.study import counts, verify_slices
from src.models.hf_model import HFCausalLM
from src.models.qwen35_surgery import transplant


class FFNOnlyTests(unittest.TestCase):
    def test_change_in_pass1_gains_pairs_all_four_measurements(self):
        from scripts.ffn_only.analysis import gain_difference

        def doc(pairs):
            return {"sampled": {"scores": [{"id": i, "correct": hits} for i, hits in pairs]}}

        # After matching the shuffled IDs, both questions gained one fewer hit.
        control = (doc([(1, 1), (2, 3)]), doc([(2, 6), (1, 3)]))
        pruned = (doc([(2, 1), (1, 0)]), doc([(1, 1), (2, 3)]))
        result = gain_difference(control, pruned)
        self.assertAlmostEqual(result["delta"], -1 / 6)
        for bound in result["ci95"]:
            self.assertAlmostEqual(bound, -1 / 6)

    def test_nested_maps_ignore_inserted_copies_and_reject_wrong_original(self):
        deep = dict(layer_sources=[0, 1, 0, 1], zero_residual_layers=[2, 3],
                    channel_sources=[[0, 2], [0, 1], [], []])
        scores = torch.tensor([[3., 1., 3., 1.], [2., 1., 0., 0.]])
        maps = nested_maps(scores, (4, 3, 2), deep)
        self.assertEqual(maps[3], [[0, 1, 2], [0, 1, 2]])
        self.assertEqual(maps[2], deep["channel_sources"][:2])
        deep["channel_sources"][0] = [0, 3]
        with self.assertRaisesRegex(ValueError, "Historical"):
            nested_maps(scores, (4, 3, 2), deep)

    def test_same_depth_exact_slicing_and_identity(self):
        from test_hf_qwen35 import _create_tiny_qwen35_fixture, _HAS_TRANSFORMERS
        if not _HAS_TRANSFORMERS:
            self.skipTest("Requires Transformers")
        with tempfile.TemporaryDirectory() as tmp:
            seed = HFCausalLM.from_pretrained(_create_tiny_qwen35_fixture(Path(tmp) / "tiny")).model
            scores = torch.arange(96).repeat(4, 1)
            for width in (96, 80, 64):
                model, mapping = transplant(seed, 4, width, 0, scores)
                ids = [list(range(96 - width, 96)) for _ in range(4)]
                self.assertEqual(mapping["channel_sources"], ids)
                self.assertEqual(mapping["layer_sources"], list(range(4)))
                self.assertEqual(verify_slices(seed, model, ids), len(seed.state_dict()))
                budget = counts(seed, model)
                self.assertAlmostEqual(budget["ffn_reduction"], 1 - width / 96)
                self.assertEqual(budget["parameters"], sum(p.numel() for p in seed.parameters())
                                 - (96 - width) * 4 * 3 * 48)
                with torch.no_grad():
                    model.model.layers[1].mlp.up_proj.weight[0, 0].add_(1.)
                with self.assertRaisesRegex(ValueError, "up_proj"):
                    verify_slices(seed, model, ids)
