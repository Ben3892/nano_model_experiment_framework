from itertools import product
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.ffn_only.study import verify_slices
from scripts.nonuniform.allocate import allocate
from src.models.hf_model import HFCausalLM, save_hf_checkpoint
from src.models.qwen35_surgery import structure, transplant


class AllocationTests(unittest.TestCase):
    def test_exact_budget_with_signed_costs(self):
        curves = [{1: 4., 2: 1., 3: 0.}, {1: -1., 2: 1., 3: 0.}, {1: 4., 2: 2., 3: 0.}]
        feasible = [(sum(row[w] for row, w in zip(curves, widths)), widths)
                    for widths in product(*curves) if sum(widths) == 6 and len(set(widths)) > 1]
        sol = allocate(curves, 2)
        self.assertEqual((sol["objective_B"], tuple(sol["B"])), min(feasible))
        self.assertFalse(sol["uniform_global_optimum"])

    def test_uniform_fallback_and_lexicographic_ties(self):
        sol = allocate([{3: 2., 2: 0., 1: 2.}] * 3, 2)
        self.assertTrue(sol["uniform_global_optimum"])
        self.assertEqual(sol["B"], [1, 2, 3])
        self.assertEqual(sol["global_widths"], sol["A"])
        self.assertEqual(allocate([{3: 0., 2: 0., 1: 0.}] * 4, 2)["B"], [1, 1, 3, 3])
        with self.assertRaises(ValueError):
            allocate([{2: 0., 3: 2.}] * 3, 2)

    def test_physical_reload_cache_backward_and_second_export(self):
        from test_hf_qwen35 import _create_tiny_qwen35_fixture, _HAS_TRANSFORMERS
        if not _HAS_TRANSFORMERS:
            self.skipTest("Requires Transformers")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = HFCausalLM.from_pretrained(_create_tiny_qwen35_fixture(root / "seed"))
            scores = torch.arange(96).repeat(4, 1)
            from scripts.nonuniform.study import sweep
            from scripts.depth_width.transform import gold_losses, nll
            rows = [{"prompt": "2+2", "response": "4"}]
            original = [block.mlp for block in src.model.model.layers]
            base, tokens, curves = sweep(src.eval(), rows, scores, widths=(64, 80, 96))
            self.assertEqual(original, [block.mlp for block in src.model.model.layers])
            self.assertEqual(tokens, 2)
            self.assertEqual([c[96] for c in curves], [0.] * 4)
            self.assertEqual(nll(gold_losses(src, rows)), base)
            with self.assertRaises(ValueError):
                transplant(src.model, 4, [64, 80], 0, scores)
            widths = [64, 96, 80, 80]
            student, mapping = transplant(src.model, 4, widths, 0, scores)
            uniform, _ = transplant(src.model, 4, 80, 0, scores)
            self.assertEqual(structure(student)["parameters"], structure(uniform)["parameters"])
            self.assertNotEqual(structure(student)["sha256"], structure(uniform)["sha256"])
            x = torch.tensor([[1, 4, 7, 5, 2]])
            adapter = HFCausalLM.from_model_and_tokenizer(student, src.tokenizer, source_dir=root / "seed")
            for index in range(2):
                target = root / str(index)
                before = adapter.eval()(x).detach()
                save_hf_checkpoint(adapter, target, stage="sft" if not index else "opd", step=index + 1)
                adapter = HFCausalLM.from_pretrained(target, gradient_checkpointing=True)
                self.assertEqual(structure(adapter.model), mapping["structure"])
                torch.testing.assert_close(adapter.eval()(x), before, rtol=0, atol=0)
                if not index:
                    verify_slices(src.model, adapter.model, mapping["channel_sources"])
                self.assertTrue(torch.equal(adapter.generate(x, 3, temperature=0, use_cache=True),
                                            adapter.generate(x, 3, temperature=0, use_cache=False)))
                mask = x.ne(4)
                torch.testing.assert_close(adapter.forward_masked_logits(x, mask), before[mask])
                loss = adapter.train().forward_masked_logits(x, mask).float().square().mean()
                loss.backward()
                for layer, width in zip(adapter.model.model.layers, widths):
                    self.assertEqual(layer.mlp.down_proj.weight.shape, (48, width))
                    for p in layer.mlp.parameters():
                        self.assertTrue(p.grad.isfinite().all() and p.grad.count_nonzero())
                torch.optim.AdamW(adapter.parameters()).step()
