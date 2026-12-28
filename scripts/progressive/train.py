"""Train one arm, physically remove the group, verify the export and score dev."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch

from scripts.depth_width.evaluate import evaluate
from scripts.depth_width.transform import check_model
from scripts.progressive.prepare import ARMS, GROUP, PARAMETERS, read, write
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import HFCausalLM
from src.models.qwen35_progressive import FrozenGroup, gate_value
from src.models.qwen35_surgery import structure
from src.opd.run_opd import model_weights_sha256, parse_args, run_opd


@torch.no_grad()
def probe(student, prompt):
    ids = student.encode_prompt(prompt)[:24]
    x = torch.tensor([ids], device=student.model.device)
    return student.eval()(x)[:, [1, -2, -1]].squeeze(0)


def compare(a, b):
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    return (a - b).abs().max().item()


class Transition:
    validation_steps = (16,)

    def __init__(self, arm, seed, prompt):
        self.arm = arm
        self.seed = seed
        self.prompt = prompt

    def prepare(self, student):
        reference = probe(student, self.prompt)
        seed = HFCausalLM.from_pretrained(self.seed, device=student.model.device, use_kernels=False)
        self.group = FrozenGroup(student.model, seed.model, GROUP)
        self.initial_error = compare(reference, probe(student, self.prompt))
        self.frozen_sha = model_weights_sha256(self.group.blocks)
        self.start_sha = model_weights_sha256(student)
        self.parameters = student.num_parameters()
        self.trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        if self.trainable != PARAMETERS:
            raise ValueError(f"Wrong trainable parameter count: {self.trainable}")
        print(self.arm, "initial closed gate max error", self.initial_error, self.start_sha)

    def begin_step(self, step):
        self.group.set_gate(gate_value(self.arm, step))

    def end_step(self, step):
        gate = self.group
        calls = gate.calls.copy()
        # Four KL and four independent replay forwards. Checkpoint backward may stop
        # early before the terminal MLP hook, so count attention recomputations.
        if (gate.z != gate_value(self.arm, step) or len(calls) != 16
                or any(v < 8 for k, v in calls.items() if k.endswith(".grad"))
                or any(v < 16 for k, v in calls.items() if k.endswith(".attention.grad"))
                or any(p.requires_grad or p.grad is not None for p in gate.blocks.parameters())):
            raise RuntimeError(f"Missing decode, gradient checkpointing or freeze at {step}: {calls}")
        result = {"arm": self.arm, "z": gate.z, "branch_calls": calls}
        gate.set_gate(0.0)  # Validation and export must always use the hard gate.
        return result

    def compact(self, student):
        if model_weights_sha256(self.group.blocks) != self.frozen_sha:
            raise RuntimeError("Frozen group changed")
        self.reference = probe(student, self.prompt)
        self.group.remove()
        self.export_error = compare(self.reference, probe(student, self.prompt))
        self.layout = structure(student.model)
        del self.group


def train(old, out, data, arm):
    folder = out / arm
    folder.mkdir()
    prompt = _read_jsonl_strict(data / "sft_train.jsonl")[0]["prompt"]
    schedule = Transition(arm, old / "seed/checkpoint", prompt)
    args = parse_args([
        "--teacher-checkpoint", str(old / "teacher/checkpoint"),
        "--student-checkpoint", str(old / "shallow/checkpoint"),
        "--train-data", str(data / "rsi/rollout.jsonl"), "--valid-data", str(data / "sft_valid.jsonl"),
        "--replay-data", str(data / "rsi/replay.jsonl"), "--sft-alpha", "0.15",
        "--trajectory-mode", "mixed", "--student-ratio", "0.5", "--objective", "forward_kl",
        "--distill-temperature", "1.5", "--rollout-temperature", "0.8", "--rollout-top-k", "40",
        "--max-new-tokens", "192", "--steps", "60", "--seq-len", "384", "--batch-size", "4",
        "--grad-accum-steps", "4", "--rollout-batch-size", "16", "--eval-batches", "32",
        "--lr", "2e-5", "--lr-schedule", "cosine", "--warmup-steps", "6", "--amp", "bf16",
        "--student-device", "cuda:0", "--teacher-device", "cuda:0", "--gradient-checkpointing",
        "--loss-chunk-size", "256", "--seed", "42", "--output", str(folder / "opd"),
    ])
    manifest = read(out / "splits/manifest.json")
    write(folder / "schedule.json", dict(arm=arm, frozen_layers=[8, 9, 10, 11],
          validation_gate=0, z=[gate_value(arm, i) for i in range(1, 61)],
          mapping_sha256=manifest["mapping_sha256"], checkpoints=manifest["checkpoints"]))
    summary = run_opd(args, schedule=schedule)
    gc.collect()
    exported = HFCausalLM.from_pretrained(folder / "opd/checkpoint", device="cuda:0", use_kernels=False)
    if (structure(exported.model) != schedule.layout
            or schedule.layout != read(old / "shallow/mapping.json")["structure"]
            or exported.num_parameters() != PARAMETERS
            or model_weights_sha256(exported) != summary["student"]["weights_sha256"]):
        raise RuntimeError("Wrong export layout or weights")
    checks = check_model(exported, prompt, schedule.reference)
    write(folder / "mapping.json", dict(
        structure=schedule.layout, checks=checks, trainable=schedule.trainable,
        training_parameters=schedule.parameters, training_init_sha256=schedule.start_sha,
        frozen_unchanged_sha256=schedule.frozen_sha, initial_closed_error=schedule.initial_error,
        hard_export_error=schedule.export_error, mapping_sha256=manifest["mapping_sha256"],
    ))
    print(arm, "export checks", checks)
    del exported, schedule
    gc.collect()
    evaluate(out, data, arm, "post", "dev")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("old", "data", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    train(**vars(parser.parse_args()))
