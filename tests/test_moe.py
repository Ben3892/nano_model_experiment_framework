"""Unit tests for Sparse MoE (`src/models/moe_model.py`) and `src/models/registry.py`."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from src.experiment_data import EOS, VOCAB_SIZE, builtin_rows, byte_tokens
from src.models.dense_model import DenseGPT, DenseGPTConfig
from src.models.moe_model import MoEGPT, MoEGPTConfig
from src.models.registry import (
    MODEL_REGISTRY,
    build_model,
    infer_arch_from_model,
    load_model_from_checkpoint,
    serialize_model_checkpoint,
)


def _tiny_moe_config(**overrides) -> MoEGPTConfig:
    defaults = dict(
        vocab_size=VOCAB_SIZE,
        max_seq_len=64,
        num_layers=2,
        num_heads=4,
        hidden_size=64,
        intermediate_size=128,
        num_experts=4,
        top_k_experts=2,
        aux_loss_coef=0.02,
        dropout=0.0,
    )
    defaults.update(overrides)
    return MoEGPTConfig(**defaults)


class MoEModelTest(unittest.TestCase):
    def test_config_validation_rejects_invalid_hyperparams(self) -> None:
        with self.assertRaises(ValueError):
            _tiny_moe_config(num_experts=4, top_k_experts=5)
        with self.assertRaises(ValueError):
            _tiny_moe_config(num_experts=4, top_k_experts=0)
        with self.assertRaises(ValueError):
            _tiny_moe_config(hidden_size=65, num_heads=4)
        with self.assertRaises(ValueError):
            _tiny_moe_config(aux_loss_coef=-0.1)
        with self.assertRaises(ValueError):
            _tiny_moe_config(aux_loss_coef=float("nan"))
        with self.assertRaises(ValueError):
            _tiny_moe_config(num_experts=True)  # type: ignore[arg-type]

    def test_true_sparse_top_k_routing_and_expert_isolation(self) -> None:
        torch.manual_seed(7)
        config = _tiny_moe_config(num_layers=1, num_experts=4, top_k_experts=2)
        model = MoEGPT(config).eval()
        ffn = model.blocks[0].ffn

        # Attach forward hooks to verify each expert runs ONLY on routed tokens.
        expert_token_counts = [0 for _ in range(config.num_experts)]
        handles = []
        for idx, expert in enumerate(ffn.experts):
            def _hook(_mod, inputs, _out, expert_idx=idx):
                expert_token_counts[expert_idx] += inputs[0].size(0)
            handles.append(expert.register_forward_hook(_hook))

        try:
            batch_size, seq_len = 2, 12
            x = torch.randn(batch_size, seq_len, config.hidden_size)
            top_k_indices, top_k_weights, aux_loss, stats = ffn.router(x)
            self.assertEqual(top_k_indices.shape, (batch_size * seq_len, config.top_k_experts))
            self.assertTrue(
                torch.allclose(top_k_weights.sum(dim=-1), torch.ones(batch_size * seq_len), atol=1e-5)
            )
            self.assertAlmostEqual(sum(stats["expert_fractions"]), 1.0, places=5)
            self.assertTrue(torch.isfinite(aux_loss))

            out_before, _, _ = ffn(x)
        finally:
            for handle in handles:
                handle.remove()

        # Exact total dispatched token-expert pairs = N * top_k (NOT N * num_experts).
        self.assertEqual(sum(expert_token_counts), batch_size * seq_len * config.top_k_experts)
        for expert_idx in range(config.num_experts):
            expected_count = int((top_k_indices == expert_idx).sum().item())
            self.assertEqual(expert_token_counts[expert_idx], expected_count)

        # Force every token to route ONLY to expert 0 (top_k=1) and verify unrouted experts
        # are never invoked and mutating their weights has zero impact on outputs.
        single_k_cfg = _tiny_moe_config(num_layers=1, num_experts=4, top_k_experts=1)
        single_model = MoEGPT(single_k_cfg).eval()
        single_ffn = single_model.blocks[0].ffn
        with torch.no_grad():
            single_ffn.router.gate.weight.zero_()
            # Give expert 0 strongly positive logit for positive input.
            single_ffn.router.gate.weight[0].fill_(10.0)
            single_ffn.router.gate.weight[1:].fill_(-10.0)

        invoked = [0 for _ in range(4)]
        hooks = [
            expert.register_forward_hook(lambda _m, _i, _o, idx=i: invoked.__setitem__(idx, invoked[idx] + 1))
            for i, expert in enumerate(single_ffn.experts)
        ]
        try:
            pos_x = torch.ones(2, 5, single_k_cfg.hidden_size)
            ref_out, _, _ = single_ffn(pos_x)
        finally:
            for h in hooks:
                h.remove()

        self.assertEqual(invoked, [1, 0, 0, 0])
        with torch.no_grad():
            for unrouted in single_ffn.experts[1:]:
                for param in unrouted.parameters():
                    param.add_(999.0)
        after_out, _, _ = single_ffn(pos_x)
        self.assertTrue(torch.equal(ref_out, after_out))

    def test_aux_loss_nonzero_finite_and_backpropagates_to_router_gate(self) -> None:
        torch.manual_seed(13)
        config = _tiny_moe_config(num_layers=2, num_experts=4, top_k_experts=2)
        model = MoEGPT(config)
        input_ids = torch.randint(0, VOCAB_SIZE, (3, 16))

        logits, aux_loss = model(input_ids, return_aux_loss=True)
        self.assertEqual(logits.shape, (3, 16, VOCAB_SIZE))
        self.assertTrue(torch.isfinite(aux_loss))
        self.assertGreater(aux_loss.item(), 0.0)
        self.assertIs(model.last_aux_loss, aux_loss)
        self.assertEqual(len(model.last_router_stats), config.num_layers)

        # Verify pure aux_loss backprop produces non-zero gradients on every router gate.
        model.zero_grad(set_to_none=True)
        aux_loss.backward()
        for layer_idx, block in enumerate(model.blocks):
            grad = block.ffn.router.gate.weight.grad
            self.assertIsNotNone(grad, f"layer {layer_idx} router gate grad is None")
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0.0)

        # Default forward returns logits only (DenseGPT compatible).
        plain_logits = model(input_ids)
        self.assertIsInstance(plain_logits, torch.Tensor)
        self.assertTrue(torch.allclose(plain_logits, logits, atol=1e-6))

    def test_active_parameters_strictly_less_than_total_parameters(self) -> None:
        sparse_cfg = _tiny_moe_config(num_experts=4, top_k_experts=2)
        sparse_model = MoEGPT(sparse_cfg)
        self.assertLess(sparse_model.active_parameters(), sparse_model.num_parameters())
        self.assertLess(
            sparse_model.active_parameters(exclude_position_embeddings=True),
            sparse_model.num_parameters(exclude_position_embeddings=True),
        )

        # When top_k == num_experts, all parameters are active.
        full_cfg = _tiny_moe_config(num_experts=4, top_k_experts=4)
        full_model = MoEGPT(full_cfg)
        self.assertEqual(full_model.active_parameters(), full_model.num_parameters())

    def test_kv_cache_equivalence_eos_early_stop_vocab_mask_and_greedy(self) -> None:
        torch.manual_seed(21)
        config = _tiny_moe_config(max_seq_len=32, num_layers=2, num_experts=4, top_k_experts=2)
        model = MoEGPT(config).eval()

        prompt = torch.randint(0, 256, (2, 10))
        extra = torch.randint(0, 256, (2, 5))
        full_seq = torch.cat((prompt, extra), dim=1)

        with torch.no_grad():
            full_logits = model(full_seq, use_cache=False)

            # Prefill prompt, then decode token-by-token with KV Cache.
            prefill_logits, kv_cache = model(prompt, use_cache=True)
            step_logits = [prefill_logits]
            for pos in range(extra.size(1)):
                next_logits, kv_cache = model(
                    extra[:, pos : pos + 1],
                    past_key_values=kv_cache,
                    use_cache=True,
                )
                step_logits.append(next_logits)
            cached_logits = torch.cat(step_logits, dim=1)

            # Also verify multi-token chunked continuation with KV Cache.
            _, chunk_cache = model(prompt, use_cache=True)
            chunk_logits, _ = model(extra, past_key_values=chunk_cache, use_cache=True)

        max_diff_step = (full_logits - cached_logits).abs().max().item()
        max_diff_chunk = (full_logits[:, 10:, :] - chunk_logits).abs().max().item()
        self.assertLess(max_diff_step, 1e-5)
        self.assertLess(max_diff_chunk, 1e-5)

        # Explicitly verify q_len=1, k_len>1 decode attends to ALL past keys (not just key 0,
        # which would happen if is_causal=True were erroneously passed to SDPA).
        prompt_mutated = prompt.clone()
        prompt_mutated[:, -1] = (prompt_mutated[:, -1] + 7) % 256
        with torch.no_grad():
            _, kv_orig = model(prompt, use_cache=True)
            _, kv_mut = model(prompt_mutated, use_cache=True)
            dec_orig, _ = model(extra[:, :1], past_key_values=kv_orig, use_cache=True)
            dec_mut, _ = model(extra[:, :1], past_key_values=kv_mut, use_cache=True)
        self.assertGreater((dec_orig - dec_mut).abs().max().item(), 1e-3)

        # Deterministic temperature sampling with same seed matches across use_cache=True/False.
        torch.manual_seed(1234)
        gen_cached = model.generate(
            prompt, max_new_tokens=8, temperature=0.8, top_k=16, max_token_id=EOS, use_cache=True
        )
        torch.manual_seed(1234)
        gen_nocache = model.generate(
            prompt, max_new_tokens=8, temperature=0.8, top_k=16, max_token_id=EOS, use_cache=False
        )
        self.assertTrue(torch.equal(gen_cached, gen_nocache))

        # Greedy decoding (temperature=0) is identical across use_cache=True/False and repeated calls.
        greedy_cached = model.generate(
            prompt, max_new_tokens=8, temperature=0.0, max_token_id=EOS, use_cache=True
        )
        greedy_nocache = model.generate(
            prompt, max_new_tokens=8, temperature=0.0, max_token_id=EOS, use_cache=False
        )
        self.assertTrue(torch.equal(greedy_cached, greedy_nocache))

        # Sliding window generation beyond max_seq_len works seamlessly with KV Cache.
        long_prompt = torch.randint(0, 256, (1, 28))
        gen_wrap_cached = model.generate(
            long_prompt, max_new_tokens=8, temperature=0.0, max_token_id=EOS, use_cache=True
        )
        gen_wrap_nocache = model.generate(
            long_prompt, max_new_tokens=8, temperature=0.0, max_token_id=EOS, use_cache=False
        )
        self.assertEqual(gen_wrap_cached.shape, (1, 36))
        self.assertTrue(torch.equal(gen_wrap_cached, gen_wrap_nocache))

        # max_token_id masking blocks PAD/UNK even when their lm_head logits are huge.
        masked_cfg = _tiny_moe_config(tie_word_embeddings=False)
        masked_model = MoEGPT(masked_cfg).eval()
        with torch.no_grad():
            masked_model.lm_head.weight.zero_()
            masked_model.lm_head.weight[EOS + 1 :].fill_(100.0)
            masked_model.lm_head.weight[EOS].fill_(1.0)
        masked_out = masked_model.generate(
            torch.tensor([[65, 66, 67]]),
            max_new_tokens=5,
            temperature=0.0,
            max_token_id=EOS,
            use_cache=True,
        )
        self.assertTrue(bool((masked_out[:, 3:] <= EOS).all()))

        # eos_token_id stops generation early as soon as all rows emit EOS.
        eos_out = masked_model.generate(
            torch.tensor([[65, 66, 67], [68, 69, 70]]),
            max_new_tokens=10,
            temperature=0.0,
            eos_token_id=EOS,
            max_token_id=EOS,
            use_cache=True,
        )
        # Should stop immediately after 1 generated token (all rows emit EOS).
        self.assertEqual(eos_out.shape, (2, 4))
        self.assertTrue(bool((eos_out[:, -1] == EOS).all()))

    def test_eight_step_pretrain_converges_and_registry_roundtrip(self) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(42)

        seq_len = 48
        batch_size = 4
        config = _tiny_moe_config(
            max_seq_len=seq_len,
            num_layers=2,
            num_heads=4,
            hidden_size=64,
            intermediate_size=128,
            num_experts=4,
            top_k_experts=2,
            aux_loss_coef=0.01,
        )
        model = build_model("moe", asdict(config))
        self.assertIsInstance(model, MoEGPT)
        self.assertEqual(infer_arch_from_model(model), "moe")

        train_rows = builtin_rows("pretrain", "train")
        valid_rows = builtin_rows("pretrain", "valid")
        train_stream = torch.tensor(
            [tok for row in train_rows for tok in byte_tokens(row) + [EOS]], dtype=torch.long
        )
        valid_stream = torch.tensor(
            [tok for row in valid_rows for tok in byte_tokens(row) + [EOS]], dtype=torch.long
        )
        offsets = torch.arange(seq_len + 1)
        train_gen = torch.Generator().manual_seed(42)
        valid_gen = torch.Generator().manual_seed(43)

        def sample_batch(stream: torch.Tensor, gen: torch.Generator):
            starts = torch.randint(len(stream) - seq_len, (batch_size, 1), generator=gen)
            batch = stream[starts + offsets]
            return batch[:, :-1], batch[:, 1:]

        valid_batches = [sample_batch(valid_stream, valid_gen) for _ in range(3)]

        @torch.no_grad()
        def eval_valid() -> float:
            model.eval()
            losses = []
            for inputs, labels in valid_batches:
                logits = model(inputs)
                losses.append(F.cross_entropy(logits.transpose(1, 2), labels).item())
            model.train()
            return sum(losses) / len(losses)

        initial_valid = eval_valid()
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)

        for step in range(8):
            optimizer.zero_grad(set_to_none=True)
            inputs, labels = sample_batch(train_stream, train_gen)
            logits, aux_loss = model(inputs, return_aux_loss=True)
            ce_loss = F.cross_entropy(logits.transpose(1, 2), labels)
            total_loss = ce_loss + config.aux_loss_coef * aux_loss
            self.assertAlmostEqual(
                total_loss.item(),
                ce_loss.item() + config.aux_loss_coef * aux_loss.item(),
                places=5,
            )
            self.assertTrue(torch.isfinite(total_loss))
            total_loss.backward()
            if step == 0:
                for layer_idx, block in enumerate(model.blocks):
                    gate_grad = block.ffn.router.gate.weight.grad
                    self.assertIsNotNone(gate_grad, f"layer {layer_idx} router grad missing")
                    self.assertTrue(torch.isfinite(gate_grad).all())
                    self.assertGreater(gate_grad.abs().max().item(), 0.0)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        final_valid = eval_valid()
        self.assertLess(final_valid, initial_valid - 0.5)

        # Save and reload via registry.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp).resolve() / "moe_ckpt.pt"
            payload = serialize_model_checkpoint(model, stage="pretrain", step=8)
            self.assertEqual(payload["arch"], "moe")
            torch.save(payload, ckpt_path)

            loaded_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            reloaded = load_model_from_checkpoint(loaded_dict)
            self.assertIsInstance(reloaded, MoEGPT)
            reloaded.eval()
            model.eval()
            probe = valid_batches[0][0]
            with torch.no_grad():
                self.assertTrue(torch.allclose(model(probe), reloaded(probe), atol=1e-6))

    def test_registry_supports_dense_and_legacy_checkpoints(self) -> None:
        self.assertIn("dense", MODEL_REGISTRY)
        self.assertIn("moe", MODEL_REGISTRY)

        dense_cfg = DenseGPTConfig(
            vocab_size=VOCAB_SIZE,
            max_seq_len=32,
            num_layers=1,
            num_heads=4,
            hidden_size=32,
            intermediate_size=64,
        )
        dense_model = build_model("dense", dense_cfg)
        self.assertIsInstance(dense_model, DenseGPT)
        self.assertEqual(infer_arch_from_model(dense_model), "dense")

        # Legacy checkpoint without "arch" key defaults to "dense".
        legacy_state = {
            "stage": "pretrain",
            "step": 4,
            "model_config": asdict(dense_cfg),
            "model": dense_model.state_dict(),
        }
        reloaded_dense = load_model_from_checkpoint(legacy_state)
        self.assertIsInstance(reloaded_dense, DenseGPT)
        probe = torch.randint(0, VOCAB_SIZE, (1, 8))
        dense_model.eval()
        reloaded_dense.eval()
        with torch.no_grad():
            self.assertTrue(torch.allclose(dense_model(probe), reloaded_dense(probe), atol=1e-6))

        # Unknown architecture or mismatched config raises cleanly.
        with self.assertRaises(ValueError):
            build_model("unknown", {})
        with self.assertRaises(TypeError):
            build_model("dense", _tiny_moe_config())


if __name__ == "__main__":
    unittest.main()
