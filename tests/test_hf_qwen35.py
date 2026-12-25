"""Unit and end-to-end tests for HuggingFace CausalLM adapter, split-device OPD, and HF RSI."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from scripts.external_train import check_hf_model, check_hf_tokenizer_alignment
from src.contracts import (
    validate_checkpoint_ref,
    validate_run_summary,
    validate_track_summary,
)
from src.experiment_data import IGNORE
from src.models.dense_model import DenseGPT, DenseGPTConfig
from src.models.hf_model import (
    HFCausalLM,
    HFCausalLMConfig,
    compute_hf_tokenizer_fingerprint,
    hf_checkpoint_manifest,
    is_hf_checkpoint_dir,
    save_hf_checkpoint,
)
from src.models.registry import MODEL_REGISTRY, infer_arch_from_model, load_model_from_checkpoint
from src.opd.align import compute_hf_tokenizer_sha256, verify_tokenizer_alignment
from src.opd.losses import distillation_loss, masked_distillation_loss
from src.opd.run_opd import main as opd_main, resolve_opd_devices
from src.rsi.data import make_demo, write_jsonl
from src.rsi.evaluate import sample as rsi_sample
from src.rsi.run_round import main as rsi_main
from src.train import main as train_main, validate_device_spec

_HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class _MockHFTokenizer:
    """Pure-Python ASCII mock HF tokenizer usable without `transformers` installed."""

    def __init__(self, *, vocab_offset: int = 0, pad_is_none: bool = False) -> None:
        self._vocab = {chr(i): i + vocab_offset for i in range(32, 127)}
        self._vocab["\n"] = 10 + vocab_offset
        self._vocab["<|eos|>"] = 200 + vocab_offset
        self._inv = {v: k for k, v in self._vocab.items()}
        self.eos_token = "<|eos|>"
        self.eos_token_id = self._vocab["<|eos|>"]
        self.pad_token = None if pad_is_none else self.eos_token
        self.pad_token_id = None if pad_is_none else self.eos_token_id
        self.bos_token_id = None
        self.vocab_size = len(self._vocab)
        self.special_tokens_map = {"eos_token": self.eos_token}

    def __len__(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [self._vocab.get(ch, self._vocab["?"]) for ch in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out = []
        for idx in ids:
            if skip_special_tokens and idx == self.eos_token_id:
                continue
            out.append(self._inv.get(int(idx), ""))
        return "".join(out)

    def save_pretrained(self, out_dir: Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "tokenizer_config.json").write_text(
            json.dumps({"eos_token": self.eos_token, "pad_token": self.pad_token}),
            encoding="utf-8",
        )
        (out / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": self._vocab}}),
            encoding="utf-8",
        )


class _MockHFCausalModel(nn.Module):
    """Minimal pure-Torch duck-typed HF CausalLM for CI without `transformers`."""

    def __init__(self, vocab_size: int = 256, max_pos: int = 128, eos_id: int = 200) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            max_position_embeddings=max_pos,
            eos_token_id=eos_id,
            pad_token_id=None,
            model_type="mock_hf",
            architectures=["MockForCausalLM"],
        )
        self.embed = nn.Embedding(vocab_size, 16)
        self.head = nn.Linear(16, vocab_size, bias=False)
        self.generation_config = None
        self.forced_reply_ids: list[int] = [ord("5"), eos_id]

    def get_input_embeddings(self) -> nn.Module:
        return self.embed

    def get_output_embeddings(self) -> nn.Module:
        return self.head

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False):
        del attention_mask, past_key_values
        logits = self.head(self.embed(input_ids))
        return SimpleNamespace(logits=logits, past_key_values=("cache",) if use_cache else None)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, **kwargs):
        del kwargs
        reply = self.forced_reply_ids[:max_new_tokens]
        suffix = torch.tensor([reply], dtype=torch.long, device=input_ids.device).expand(
            input_ids.size(0), -1
        )
        return torch.cat((input_ids, suffix), dim=1)

    def save_pretrained(self, out_dir: Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(
            json.dumps({"model_type": "mock_hf", "vocab_size": self.config.vocab_size}),
            encoding="utf-8",
        )
        (out / "model.safetensors").write_bytes(b"mock-safetensors-payload")


class HFAdapterPureTorchTest(unittest.TestCase):
    """Pure-PyTorch tests that run in every CI environment (with or without `transformers`)."""

    def test_adapter_pad_fallback_sft_shift_and_checkpoint_manifest(self) -> None:
        self.assertIn("hf", MODEL_REGISTRY)
        tok = _MockHFTokenizer(pad_is_none=True)
        raw_model = _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok.eos_token_id)
        adapter = HFCausalLM.from_model_and_tokenizer(raw_model, tok, model_name_or_path="<mock>")
        self.assertEqual(infer_arch_from_model(adapter), "hf")
        self.assertEqual(adapter.pad_token_id, tok.eos_token_id)
        self.assertEqual(adapter.eos_token_id, tok.eos_token_id)
        self.assertEqual(adapter.config.vocab_size, 256)
        self.assertEqual(adapter.config.max_seq_len, 128)

        # Prompt prefix, SFT shift, IGNORE mask, and explicit attention_mask (even with PAD == EOS).
        row = {"prompt": "2+3=?", "response": "5"}
        prefix = adapter.encode_prompt(row["prompt"])
        resp = adapter.encode_response(row["response"], add_eos=True)
        inputs, labels, attn_mask = adapter.encode_sft_example(row, seq_len=40)
        self.assertEqual(len(inputs), 40)
        self.assertEqual(len(labels), 40)
        self.assertEqual(len(attn_mask), 40)
        self.assertEqual(inputs[: len(prefix)], prefix)
        self.assertEqual(labels[: len(prefix) - 1], [IGNORE] * (len(prefix) - 1))
        self.assertEqual(labels[len(prefix) - 1 : len(prefix) - 1 + len(resp)], resp)
        self.assertTrue(all(v == IGNORE for v in labels[len(prefix) - 1 + len(resp) :]))
        self.assertEqual(sum(attn_mask), len(prefix) + len(resp))
        self.assertEqual(attn_mask[len(prefix) + len(resp) :], [0] * (40 - len(prefix) - len(resp)))

        # Forward returns logits tensor directly or (logits, cache) with use_cache=True.
        x = torch.tensor([inputs], dtype=torch.long)
        m = torch.tensor([attn_mask], dtype=torch.long)
        logits = adapter(x, attention_mask=m)
        self.assertEqual(logits.shape, (1, 40, 256))
        cached_logits, pkv = adapter(x, attention_mask=m, use_cache=True)
        self.assertEqual(cached_logits.shape, (1, 40, 256))
        self.assertEqual(pkv, ("cache",))

        # Save HF checkpoint and verify CheckpointRef + manifest + check_hf_model.
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp).resolve() / "hf_ckpt"
            ckpt_ref, meta = save_hf_checkpoint(adapter, ckpt_dir, stage="sft", step=10)
            self.assertTrue(is_hf_checkpoint_dir(ckpt_dir))
            validate_checkpoint_ref(ckpt_ref)
            self.assertEqual(ckpt_ref.format, "hf")
            self.assertEqual(ckpt_ref.step, 10)
            self.assertEqual(ckpt_ref.sha256, meta["sha256"])
            check_hf_model(ckpt_dir)
            manifest = hf_checkpoint_manifest(ckpt_dir)
            self.assertEqual(manifest["sha256"], ckpt_ref.sha256)

    def test_hf_tokenizer_alignment_accepts_identical_and_rejects_mismatched(self) -> None:
        tok_a = _MockHFTokenizer(vocab_offset=0)
        tok_b = _MockHFTokenizer(vocab_offset=0)
        tok_shifted = _MockHFTokenizer(vocab_offset=1)

        teacher = HFCausalLM.from_model_and_tokenizer(
            _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok_a.eos_token_id),
            tok_a,
        )
        student_ok = HFCausalLM.from_model_and_tokenizer(
            _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok_b.eos_token_id),
            tok_b,
        )
        student_bad_tok = HFCausalLM.from_model_and_tokenizer(
            _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok_shifted.eos_token_id),
            tok_shifted,
        )
        dense_student = DenseGPT(
            DenseGPTConfig(vocab_size=256, max_seq_len=128, num_layers=1, num_heads=4, hidden_size=32)
        )

        aligned = verify_tokenizer_alignment(teacher, student_ok, 256, 64)
        self.assertEqual(aligned.mode, "exact_vocab")
        self.assertEqual(aligned.vocab_size, 256)
        self.assertEqual(
            aligned.vocab_sha256,
            compute_hf_tokenizer_sha256(tok_a, model_vocab_size=256),
        )
        fp, meta = compute_hf_tokenizer_fingerprint(tok_a, model_vocab_size=256)
        self.assertEqual(fp, aligned.vocab_sha256)
        self.assertEqual(meta["model_vocab_size"], 256)

        with self.assertRaisesRegex(ValueError, "HuggingFace tokenizers differ"):
            verify_tokenizer_alignment(teacher, student_bad_tok, 256, 64)
        with self.assertRaisesRegex(ValueError, "both use HuggingFace"):
            verify_tokenizer_alignment(teacher, dense_student, 256, 64)

    def test_opd_device_placement_auto_split_colocate_and_explicit_overrides(self) -> None:
        # Default CPU -> colocated cpu/cpu.
        s, t, mode = resolve_opd_devices("cpu", cuda_available=True, cuda_device_count=4)
        self.assertEqual((str(s), str(t), mode), ("cpu", "cpu", "colocated_single_device"))

        # --device auto with 0 GPUs -> cpu/cpu.
        s, t, mode = resolve_opd_devices("auto", cuda_available=False, cuda_device_count=0, mps_available=False)
        self.assertEqual((str(s), str(t), mode), ("cpu", "cpu", "colocated_single_device"))

        # --device auto or --device cuda with 1 GPU -> colocated cuda:0 / cuda:0.
        for base in ("auto", "cuda"):
            s, t, mode = resolve_opd_devices(base, cuda_available=True, cuda_device_count=1)
            self.assertEqual((str(s), str(t), mode), ("cuda:0", "cuda:0", "colocated_single_device"))

        # --device auto or --device cuda with >=2 GPUs -> auto-split cuda:0 (student) / cuda:1 (teacher).
        for base in ("auto", "cuda"):
            s, t, mode = resolve_opd_devices(base, cuda_available=True, cuda_device_count=2)
            self.assertEqual((str(s), str(t), mode), ("cuda:0", "cuda:1", "split_devices"))

        # Explicit multi-GPU split.
        s, t, mode = resolve_opd_devices(
            "auto", student_device="cuda:0", teacher_device="cuda:1",
            cuda_available=True, cuda_device_count=2,
        )
        self.assertEqual((str(s), str(t), mode), ("cuda:0", "cuda:1", "split_devices"))

        # Explicit heterogeneous split (GPU student + CPU teacher).
        s, t, mode = resolve_opd_devices(
            "auto", student_device="cuda:0", teacher_device="cpu",
            cuda_available=True, cuda_device_count=1,
        )
        self.assertEqual((str(s), str(t), mode), ("cuda:0", "cpu", "split_devices"))

        # Explicit single-GPU colocation even on multi-GPU host.
        s, t, mode = resolve_opd_devices(
            "auto", student_device="cuda:0", teacher_device="cuda:0",
            cuda_available=True, cuda_device_count=4,
        )
        self.assertEqual((str(s), str(t), mode), ("cuda:0", "cuda:0", "colocated_single_device"))

        # Out-of-range CUDA device rejected cleanly.
        with self.assertRaisesRegex(ValueError, "only 1 CUDA"):
            resolve_opd_devices(
                "auto", student_device="cuda:0", teacher_device="cuda:1",
                cuda_available=True, cuda_device_count=1,
            )

        # Device spec parser accepts cuda:N and rejects garbage.
        for valid in ("auto", "cpu", "cuda", "cuda:0", "cuda:7", "mps"):
            self.assertEqual(validate_device_spec(valid), valid)
        with self.assertRaises(Exception):
            validate_device_spec("tpu:0")

    def test_masked_distillation_loss_matches_3d_loss(self) -> None:
        torch.manual_seed(11)
        s = torch.randn(2, 5, 16, requires_grad=True)
        t = torch.randn(2, 5, 16)
        mask = torch.tensor([[False, True, True, False, False], [False, False, True, True, False]])
        labels = torch.randint(0, 16, (2, 5))
        for obj in ("reverse_kl", "forward_kl", "jsd"):
            l3d, st3d = distillation_loss(s, t, mask, objective=obj, temperature=1.3, labels=labels, sft_alpha=0.1)
            l2d, st2d = masked_distillation_loss(
                s[mask], t[mask], objective=obj, temperature=1.3, target_tokens=labels[mask], sft_alpha=0.1
            )
            self.assertAlmostEqual(l3d.item(), l2d.item(), places=6)
            self.assertEqual(st3d["supervised_tokens"], st2d["supervised_tokens"])
            self.assertAlmostEqual(st3d["kl_loss"], st2d["kl_loss"], places=6)

    def test_rsi_sample_with_hf_adapter_verifies_integer_and_no_eos(self) -> None:
        tok = _MockHFTokenizer()
        raw = _MockHFCausalModel(vocab_size=256, max_pos=128, eos_id=tok.eos_token_id)
        adapter = HFCausalLM.from_model_and_tokenizer(raw, tok)
        question = {"id": "q1", "family": "A", "prompt": "2+3=?", "answer": 5}
        args = SimpleNamespace(seq_len=64, max_new_tokens=4, temperature=0.8, top_k=8, amp="none")

        raw.forced_reply_ids = [ord("5"), tok.eos_token_id]
        recs = rsi_sample(adapter, [question], 2, args, 42, verifier="integer")
        self.assertEqual([r["result"] for r in recs], ["correct", "correct"])
        self.assertEqual([r["response"] for r in recs], ["5", "5"])

        # Without EOS -> no_eos.
        raw.forced_reply_ids = [ord("5"), ord("5"), ord("5"), ord("5")]
        recs_no_eos = rsi_sample(adapter, [question], 1, args, 42, verifier="integer")
        self.assertEqual(recs_no_eos[0]["result"], "no_eos")

    def test_external_train_canonical_hf_tokenizer_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base_dir = root / "base"
            export_dir = root / "export"
            mismatch_dir = root / "mismatch"
            for d in (base_dir, export_dir, mismatch_dir):
                d.mkdir()
                (d / "config.json").write_text("{}", encoding="utf-8")
                (d / "model.safetensors").write_bytes(b"weights")

            tok_json = {"model": {"vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": 2, "content": "<|eos|>"}]}
            # Base dir includes extra legacy vocab.json + merges.txt and compact JSON.
            (base_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
            (base_dir / "tokenizer_config.json").write_text('{"eos_token":"<|eos|>","pad_token":"<|eos|>"}', encoding="utf-8")
            (base_dir / "vocab.json").write_text('{"a":0,"b":1}', encoding="utf-8")
            (base_dir / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")

            # Exported dir omits redundant vocab.json/merges.txt and pretty-prints JSON.
            (export_dir / "tokenizer.json").write_text(json.dumps(tok_json, indent=2), encoding="utf-8")
            (export_dir / "tokenizer_config.json").write_text(
                '{\n  "pad_token": "<|eos|>",\n  "eos_token": "<|eos|>"\n}\n', encoding="utf-8"
            )
            aligned = check_hf_tokenizer_alignment(base_dir, export_dir)
            self.assertEqual(aligned["alignment_mode"], "canonical_hf_tokenizer_json")

            # Altered vocab still fails strictly.
            bad_tok = {"model": {"vocab": {"a": 0, "c": 1}}, "added_tokens": [{"id": 2, "content": "<|eos|>"}]}
            (mismatch_dir / "tokenizer.json").write_text(json.dumps(bad_tok), encoding="utf-8")
            (mismatch_dir / "tokenizer_config.json").write_text('{"eos_token":"<|eos|>"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "misaligned"):
                check_hf_tokenizer_alignment(base_dir, mismatch_dir)


def _create_tiny_qwen35_fixture(model_dir: Path) -> Path:
    """Create a tiny real Qwen3_5ForCausalLM + GPT2/BPE-style HF tokenizer fixture on disk."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    chars = ["<|endoftext|>", "<unk>"] + [chr(i) for i in range(32, 127)] + ["\n"]
    vocab = {tok: idx for idx, tok in enumerate(chars)}
    # Pad model vocab to 128 just like Qwen3.5 pads 248077 -> 248320!
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    backend.decoder = decoders.Fuse()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
        unk_token="<unk>",
    )

    torch.manual_seed(7)
    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=12,
        linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        max_position_embeddings=256,
        eos_token_id=0,
        pad_token_id=0,
        tie_word_embeddings=True,
    )
    model = Qwen3_5ForCausalLM(cfg)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return model_dir


@unittest.skipUnless(_HAS_TRANSFORMERS, "transformers not installed")
class TinyQwen35EndToEndCPUTest(unittest.TestCase):
    """End-to-end Pretrain -> SFT -> Resume -> OPD -> RSI tests using real Qwen3_5ForCausalLM."""

    def test_tiny_qwen35_sft_resume_opd_and_rsi_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            base_dir = _create_tiny_qwen35_fixture(root / "tiny_qwen35")
            check_hf_model(base_dir)

            # 1) Pretrain -> SFT warmstart -> SFT resume continuity.
            pt_dir = root / "pt"
            self.assertEqual(
                train_main([
                    "--stage", "pretrain", "--arch", "hf", "--hf-model", str(base_dir),
                    "--steps", "3", "--seq-len", "64", "--batch-size", "2", "--lr", "0.005",
                    "--output", str(pt_dir),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            pt_summary = json.loads((pt_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_track_summary(pt_summary).backend, "torch")
            self.assertEqual(pt_summary["checkpoint_ref"]["format"], "hf")
            pt_ckpt = Path(pt_summary["checkpoint"])
            check_hf_model(pt_ckpt)
            check_hf_tokenizer_alignment(base_dir, pt_ckpt)

            # Reload via unified registry.
            reloaded_pt = load_model_from_checkpoint(pt_ckpt)
            self.assertIsInstance(reloaded_pt, HFCausalLM)

            # SFT initialized from pretrain HF checkpoint, plus resume-from check.
            sft_part1 = root / "sft_p1"
            self.assertEqual(
                train_main([
                    "--stage", "sft", "--arch", "hf", "--init-from", str(pt_ckpt),
                    "--steps", "6", "--seq-len", "64", "--batch-size", "4", "--lr", "0.01",
                    "--output", str(sft_part1),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            sft1_summary = json.loads((sft_part1 / "summary.json").read_text(encoding="utf-8"))
            self.assertLess(sft1_summary["valid_loss"], sft1_summary["initial_valid_loss"])
            sft1_ckpt = Path(sft1_summary["checkpoint"])

            sft_part2 = root / "sft_p2"
            self.assertEqual(
                train_main([
                    "--stage", "sft", "--arch", "hf", "--resume-from", str(sft1_ckpt),
                    "--steps", "4", "--seq-len", "64", "--batch-size", "4", "--lr", "0.01",
                    "--output", str(sft_part2),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            sft2_summary = json.loads((sft_part2 / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(sft2_summary["resumed_from_step"], 6)
            self.assertEqual(sft2_summary["total_steps"], 10)
            sft2_ckpt = Path(sft2_summary["checkpoint"])

            # 2) OPD: frozen Teacher = sft2_ckpt, Student = base_dir.
            opd_dir = root / "opd"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_opd = opd_main([
                    "--teacher-checkpoint", str(sft2_ckpt),
                    "--student-checkpoint", str(base_dir),
                    "--trajectory-mode", "student_on_policy",
                    "--objective", "reverse_kl",
                    "--max-new-tokens", "8",
                    "--steps", "6", "--seq-len", "64", "--batch-size", "4",
                    "--lr", "0.01", "--output", str(opd_dir),
                ])
            self.assertEqual(rc_opd, 0)
            opd_summary = json.loads((opd_dir / "summary.json").read_text(encoding="utf-8"))
            validate_run_summary(opd_summary)
            self.assertEqual(opd_summary["placement_mode"], "colocated_single_device")
            self.assertEqual(opd_summary["student_device"], "cpu")
            self.assertEqual(opd_summary["teacher_device"], "cpu")
            self.assertTrue(opd_summary["extra"]["teacher_weights_unchanged"])
            self.assertLess(
                opd_summary["metrics"]["valid_kl_loss"],
                opd_summary["metrics"]["initial_valid_kl_loss"],
            )
            opd_ckpt = Path(opd_summary["checkpoint"]["path"])
            check_hf_model(opd_ckpt)
            check_hf_tokenizer_alignment(base_dir, opd_ckpt)

            # 3) RSI: run 1 round on tiny math data using HF adapter.
            rsi_data = root / "rsi_data"
            make_demo(rsi_data)
            # Bootstrap a tiny SFT seed on replay split so it solves some math prompts.
            rsi_seed_train = root / "rsi_seed_train.jsonl"
            rsi_seed_valid = root / "rsi_seed_valid.jsonl"
            replay_rows = [
                json.loads(line)
                for line in (rsi_data / "replay.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            monitor_rows = [
                json.loads(line)
                for line in (rsi_data / "monitor.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            write_jsonl(rsi_seed_train, [{"prompt": r["prompt"], "response": str(r["answer"])} for r in replay_rows])
            write_jsonl(rsi_seed_valid, [{"prompt": r["prompt"], "response": str(r["answer"])} for r in monitor_rows])
            rsi_seed = root / "rsi_seed"
            self.assertEqual(
                train_main([
                    "--stage", "sft", "--arch", "hf", "--hf-model", str(base_dir),
                    "--train-data", str(rsi_seed_train), "--valid-data", str(rsi_seed_valid),
                    "--steps", "12", "--seq-len", "64", "--batch-size", "4", "--lr", "0.015",
                    "--output", str(rsi_seed),
                ], stdout=io.StringIO(), stderr=io.StringIO()),
                0,
            )
            rsi_out = root / "rsi_run"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_rsi = rsi_main([
                    "--arch", "hf",
                    "--data-dir", str(rsi_data),
                    "--init-from", str(rsi_seed / "checkpoint"),
                    "--rounds", "1", "--steps", "3", "--seq-len", "64", "--batch-size", "4",
                    "--samples", "2", "--eval-samples", "2", "--max-new-tokens", "4",
                    "--min-positive-prompts", "1", "--min-fresh-supervised-tokens", "2",
                    "--skip-blind", "--output", str(rsi_out),
                ])
            self.assertEqual(rc_rsi, 0)
            rsi_summary = json.loads((rsi_out / "summary.json").read_text(encoding="utf-8"))
            validate_run_summary(rsi_summary)
            self.assertEqual(rsi_summary["arch"], "hf")
            self.assertEqual(rsi_summary["checkpoint"]["format"], "hf")
            self.assertTrue(is_hf_checkpoint_dir(Path(rsi_summary["best_checkpoint"])))


if __name__ == "__main__":
    unittest.main()
