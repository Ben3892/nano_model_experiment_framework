"""P1-2 Stage 1: Uniform 3072 FFN pruning closed-form Ridge `down_proj` 0-step screening.

Pipeline (zero leakage):
  1. Calibrate channel importance and FP64 `(G, C)` statistics ONLY on `calib_fit` (256).
  2. Grid-search `B1 (b1_shrink)` vs `B2 (b2_zero)` x `independent` vs `sequential` x
     `alpha in {1e-4, 1e-3, 1e-2, 1e-1}` and select the unique `B_best` ONLY by gold NLL
     on `calib_val` (128).
  3. Export physical checkpoints for direct truncation `3072-A` and `3072-B_best`, verify
     exact reload parity, and run 0-step 3-way paired evaluation on `dev_v2` (200).
  4. Apply explicit GO / NO-GO gate:
     - GO: `B_best - A` gold NLL 95% paired CI upper bound < 0 AND NLL initial-loss
       compression `>= 50%` relative to unpruned `3584` (without abnormal accuracy /
       truncation collapse).
     - NO-GO: NLL compression `< 30%` (or CI upper bound >= 0).
     - BORDERLINE: 30% <= compression < 50% with negative CI upper bound.
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import torch

from scripts.exp_e.eval_suite import (
    _guard_not_locked_confirm,
    e1_decomposition,
    evaluate_model_on_split,
    stratified_paired_bootstrap,
)
from src.contracts import file_sha256, manifest_sha256
from src.datasets.gsm8k import _read_jsonl_strict
from src.models.hf_model import HFCausalLM, hf_checkpoint_manifest, save_hf_checkpoint
from src.models.qwen35_ridge import (
    DEFAULT_ALPHAS,
    accumulate_independent_stats,
    build_compensated_model,
    compute_channel_importance,
    compute_channel_maps,
    evaluate_gold_nll,
    evaluate_weights_on_calib_val,
    solve_independent_weights,
    solve_sequential_weights,
)
from src.models.qwen35_surgery import structure


def evaluate_ridge_gate(
    *,
    nll_3584: float,
    nll_a: float,
    nll_b: float,
    paired_b_vs_a: Mapping[str, Any],
    paired_b_vs_3584: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Evaluate the explicit P1-2 Stage 1 GO / NO-GO / BORDERLINE gate."""
    initial_loss = nll_a - nll_3584
    recovered = nll_a - nll_b
    compression = (recovered / initial_loss) if initial_loss > 0.0 else 0.0

    nll_ci = paired_b_vs_a["all"]["gold_nll"]["ci95"]
    ci_upper_lt_zero = bool(nll_ci[1] < 0.0)

    pass1_delta_vs_a = paired_b_vs_a["all"]["pass1"]["delta"]
    no_eos_delta_vs_a = paired_b_vs_a["all"]["no_eos"]["delta"]
    no_abnormal_degradation = bool(pass1_delta_vs_a >= -0.02 and no_eos_delta_vs_a <= 0.05)

    if ci_upper_lt_zero and compression >= 0.50 and no_abnormal_degradation:
        verdict = "GO"
    elif (not ci_upper_lt_zero) or compression < 0.30 or (not no_abnormal_degradation):
        verdict = "NO-GO"
    else:
        verdict = "BORDERLINE"

    return {
        "verdict": verdict,
        "dev_v2_nll_3584": float(nll_3584),
        "dev_v2_nll_3072_A": float(nll_a),
        "dev_v2_nll_3072_B_best": float(nll_b),
        "initial_nll_loss_A_minus_3584": float(initial_loss),
        "nll_recovered_A_minus_B": float(recovered),
        "nll_loss_compression_ratio": float(compression),
        "b_vs_a_nll_ci95": list(nll_ci),
        "ci_upper_lt_zero": ci_upper_lt_zero,
        "pass1_delta_B_minus_A": float(pass1_delta_vs_a),
        "no_eos_delta_B_minus_A": float(no_eos_delta_vs_a),
        "no_abnormal_degradation": no_abnormal_degradation,
        "paired_B_vs_A": paired_b_vs_a,
        "paired_B_vs_3584": paired_b_vs_3584,
    }


def _reload_verify(adapter: HFCausalLM, ckpt_dir: Path, prompt: str, device: str) -> dict[str, Any]:
    ids = torch.tensor([adapter.encode_prompt(prompt)[:24]], device=device)
    with torch.no_grad():
        ref = adapter.eval()(ids)[:, [1, -2, -1]].squeeze(0).float().cpu()
    reloaded = HFCausalLM.from_pretrained(ckpt_dir, device=device, use_kernels=False).eval()
    with torch.no_grad():
        got = reloaded(ids)[:, [1, -2, -1]].squeeze(0).float().cpu()
    max_err = float((got - ref).abs().max().item())
    desc = structure(reloaded.model)
    del reloaded
    if max_err > 1e-4:
        raise RuntimeError(f"Reload logit mismatch {max_err} for {ckpt_dir}")
    return {"max_reload_error": max_err, "structure_sha256": desc["sha256"]}


def run_ridge_screening(
    *,
    seed_checkpoint: Path,
    calib_fit_path: Path,
    calib_val_path: Path,
    dev_v2_path: Path,
    results_dir: Path,
    tmp_ckpt_dir: Path,
    width: int = 3072,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    device: str = "cuda:0",
    amp: str = "bf16",
    seq_len: int = 384,
    max_new_tokens: int = 192,
    batch_size: int = 8,
    eval_samples: int = 6,
    sample_temperature: float = 0.6,
    top_k: int = 40,
    rollout_batch_size: int = 200,
    eval_seed: int = 10042,
) -> dict[str, Any]:
    _guard_not_locked_confirm(dev_v2_path)
    results_dir.mkdir(parents=True, exist_ok=True)
    tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_total = time.monotonic()
    fit_rows = _read_jsonl_strict(calib_fit_path)
    val_rows = _read_jsonl_strict(calib_val_path)
    dev_rows = _read_jsonl_strict(dev_v2_path)

    # Load FP32 master weights on GPU for exact Ridge calibration & clean export.
    torch.manual_seed(42)
    source = HFCausalLM.from_pretrained(
        seed_checkpoint, device=device, dtype="float32", use_kernels=False
    ).eval()
    src_desc = structure(source.model)
    seed_sha = hf_checkpoint_manifest(seed_checkpoint)["sha256"]

    t0 = time.monotonic()
    importance, fit_base_nll, fit_tokens = compute_channel_importance(
        source, fit_rows, seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16")
    )
    channel_ids = compute_channel_maps(importance, width)
    channel_sha = manifest_sha256({"width": width, "channel_ids": channel_ids})

    val_nll_3584, _ = evaluate_gold_nll(
        source, val_rows, seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16")
    )

    # Direct truncation A weights & calib_val NLL.
    w_trunc_a = [
        block.mlp.down_proj.weight.detach().index_select(
            1, torch.tensor(channel_ids[i], dtype=torch.long, device=block.mlp.down_proj.weight.device)
        ).clone()
        for i, block in enumerate(source.model.model.layers)
    ]
    val_nll_a, _ = evaluate_weights_on_calib_val(
        source, val_rows, channel_ids, w_trunc_a,
        seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16"),
    )
    print(
        f"[Ridge] calib_fit tokens={fit_tokens}, fit_nll_3584={fit_base_nll:.5f} | "
        f"calib_val_nll: 3584={val_nll_3584:.5f}, 3072-A={val_nll_a:.5f} "
        f"(+{val_nll_a - val_nll_3584:.5f})",
        flush=True,
    )

    # Independent FP64 streaming statistics (single pass over calib_fit).
    t_ind = time.monotonic()
    ind_stats = accumulate_independent_stats(
        source, fit_rows, channel_ids,
        seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16"),
    )
    ind_stats_seconds = time.monotonic() - t_ind
    layer0_gc = (ind_stats["grams"][0], ind_stats["crosses"][0])

    grid_records: list[dict[str, Any]] = []
    best_entry: Optional[dict[str, Any]] = None
    best_weights: Optional[list[torch.Tensor]] = None

    # 1) Independent grid: 2 modes x len(alphas)
    for mode in ("b1_shrink", "b2_zero"):
        for alpha in alphas:
            t_c = time.monotonic()
            w_cand, diags = solve_independent_weights(
                source.model, ind_stats, alpha=float(alpha), mode=mode
            )
            val_nll, _ = evaluate_weights_on_calib_val(
                source, val_rows, channel_ids, w_cand,
                seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16"),
            )
            elapsed = time.monotonic() - t_c
            init_loss = val_nll_a - val_nll_3584
            comp = (val_nll_a - val_nll) / init_loss if init_loss > 0 else 0.0
            rec = {
                "strategy": "independent",
                "mode": mode,
                "alpha": float(alpha),
                "calib_val_nll": float(val_nll),
                "calib_val_delta_vs_A": float(val_nll - val_nll_a),
                "calib_val_compression": float(comp),
                "mean_rel_weight_delta": float(
                    sum(d["rel_weight_delta"] for d in diags) / len(diags)
                ),
                "all_cholesky_ok": all(d["cholesky_ok"] for d in diags),
                "seconds": round(elapsed, 3),
            }
            grid_records.append(rec)
            print(
                f"  [independent/{mode}/alpha={alpha:g}] val_nll={val_nll:.5f} "
                f"(comp={comp * 100:.1f}%, rel_dw={rec['mean_rel_weight_delta']:.4f}, {elapsed:.1f}s)",
                flush=True,
            )
            if best_entry is None or val_nll < best_entry["calib_val_nll"]:
                best_entry = rec
                best_weights = [w.detach().cpu().clone() for w in w_cand]

    # Free independent stats except layer 0 before sequential loop.
    del ind_stats
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    # 2) Sequential covariate-shift-corrected grid: 2 modes x len(alphas)
    for mode in ("b1_shrink", "b2_zero"):
        for alpha in alphas:
            t_c = time.monotonic()
            w_cand, diags, _ = solve_sequential_weights(
                source, fit_rows, channel_ids,
                alpha=float(alpha), mode=mode,
                seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16"),
                layer0_gram_cross=layer0_gc,
            )
            val_nll, _ = evaluate_weights_on_calib_val(
                source, val_rows, channel_ids, w_cand,
                seq_len=seq_len, batch_size=batch_size, amp_bf16=(amp == "bf16"),
            )
            elapsed = time.monotonic() - t_c
            init_loss = val_nll_a - val_nll_3584
            comp = (val_nll_a - val_nll) / init_loss if init_loss > 0 else 0.0
            rec = {
                "strategy": "sequential",
                "mode": mode,
                "alpha": float(alpha),
                "calib_val_nll": float(val_nll),
                "calib_val_delta_vs_A": float(val_nll - val_nll_a),
                "calib_val_compression": float(comp),
                "mean_rel_weight_delta": float(
                    sum(d["rel_weight_delta"] for d in diags) / len(diags)
                ),
                "all_cholesky_ok": all(d["cholesky_ok"] for d in diags),
                "seconds": round(elapsed, 3),
            }
            grid_records.append(rec)
            print(
                f"  [sequential/{mode}/alpha={alpha:g}] val_nll={val_nll:.5f} "
                f"(comp={comp * 100:.1f}%, rel_dw={rec['mean_rel_weight_delta']:.4f}, {elapsed:.1f}s)",
                flush=True,
            )
            if best_entry is None or val_nll < best_entry["calib_val_nll"]:
                best_entry = rec
                best_weights = [w.detach().cpu().clone() for w in w_cand]

    assert best_entry is not None and best_weights is not None
    del layer0_gc
    print(f"[Ridge] Selected unique B_best on calib_val: {best_entry}", flush=True)

    # Export physical checkpoints for 3072-A and 3072-B_best, verify reload parity.
    ckpt_a_dir = tmp_ckpt_dir / f"pruned_{width}_A"
    ckpt_b_dir = tmp_ckpt_dir / f"pruned_{width}_B_best"
    prompt0 = fit_rows[0]["prompt"]

    model_a, map_a = build_compensated_model(source.model, width, importance, None)
    adapter_a = HFCausalLM.from_model_and_tokenizer(model_a, source.tokenizer, source_dir=seed_checkpoint).eval()
    save_hf_checkpoint(adapter_a, ckpt_a_dir, stage="sft", step=36, extra={
        "source_sha256": seed_sha, "arm": "3072-A", "mapping_sha256": map_a["mapping_sha256"],
    })
    reload_a = _reload_verify(adapter_a, ckpt_a_dir, prompt0, device)
    del adapter_a, model_a

    model_b, map_b = build_compensated_model(source.model, width, importance, best_weights)
    adapter_b = HFCausalLM.from_model_and_tokenizer(model_b, source.tokenizer, source_dir=seed_checkpoint).eval()
    save_hf_checkpoint(adapter_b, ckpt_b_dir, stage="sft", step=36, extra={
        "source_sha256": seed_sha, "arm": "3072-B_best",
        "ridge_config": best_entry, "mapping_sha256": map_b["mapping_sha256"],
    })
    reload_b = _reload_verify(adapter_b, ckpt_b_dir, prompt0, device)
    del adapter_b, model_b, source
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    selection_doc = {
        "seed_checkpoint": str(seed_checkpoint.resolve()),
        "seed_sha256": seed_sha,
        "source_structure": src_desc,
        "width": width,
        "calib_fit_sha256": file_sha256(calib_fit_path),
        "calib_val_sha256": file_sha256(calib_val_path),
        "calib_fit_tokens": fit_tokens,
        "calib_fit_nll_3584": float(fit_base_nll),
        "channel_map_sha256": channel_sha,
        "calib_val_nll_3584": float(val_nll_3584),
        "calib_val_nll_3072_A": float(val_nll_a),
        "independent_stats_seconds": round(ind_stats_seconds, 3),
        "grid_results": grid_records,
        "selected_B_best": best_entry,
        "reload_checks": {"3072_A": reload_a, "3072_B_best": reload_b},
        "calibration_elapsed_seconds": round(time.monotonic() - t0, 3),
    }
    (results_dir / "ridge_calib_selection.json").write_text(
        json.dumps(selection_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3-way 0-step paired evaluation on dev_v2 (200).
    eval_docs: dict[str, dict[str, Any]] = {}
    for arm_name, ckpt_path in (
        ("unpruned_3584", seed_checkpoint),
        (f"pruned_{width}_A", ckpt_a_dir),
        (f"pruned_{width}_B_best", ckpt_b_dir),
    ):
        print(f"[Ridge] Evaluating {arm_name} on dev_v2 ({len(dev_rows)} questions)...", flush=True)
        eval_model = HFCausalLM.from_pretrained(
            ckpt_path, device=device, amp=amp, frozen=True, use_kernels=False
        ).eval()
        eval_docs[arm_name] = evaluate_model_on_split(
            eval_model,
            dev_rows,
            split_path=dev_v2_path,
            checkpoint_path=ckpt_path,
            output_prefix=results_dir / f"dev_v2_{arm_name}",
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            eval_samples=eval_samples,
            sample_temperature=sample_temperature,
            top_k=top_k,
            rollout_batch_size=rollout_batch_size,
            seed=eval_seed,
            amp=amp,
            compute_gold_nll=True,
        )
        del eval_model
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    doc_3584 = eval_docs["unpruned_3584"]
    doc_a = eval_docs[f"pruned_{width}_A"]
    doc_b = eval_docs[f"pruned_{width}_B_best"]

    paired_b_vs_a = stratified_paired_bootstrap(doc_a, doc_b)
    paired_b_vs_3584 = stratified_paired_bootstrap(doc_3584, doc_b)
    paired_a_vs_3584 = stratified_paired_bootstrap(doc_3584, doc_a)

    gate = evaluate_ridge_gate(
        nll_3584=doc_3584["gold_nll"],
        nll_a=doc_a["gold_nll"],
        nll_b=doc_b["gold_nll"],
        paired_b_vs_a=paired_b_vs_a,
        paired_b_vs_3584=paired_b_vs_3584,
    )

    samples_a = _read_jsonl_strict(Path(doc_a["sampled"]["samples_file"]))
    samples_b = _read_jsonl_strict(Path(doc_b["sampled"]["samples_file"]))
    e1_a_to_b = e1_decomposition(dev_rows, samples_a, samples_b, repeats=eval_samples)

    summary = {
        "selection": selection_doc,
        "dev_v2_summary": {
            arm: {
                "gold_nll": d["gold_nll"],
                "greedy_pass1": d["greedy"]["metrics"]["pass@1"],
                "sampled_pass1": d["sampled"]["metrics"]["pass@1"],
                f"sampled_pass{eval_samples}": d["sampled"]["metrics"].get(f"pass@{eval_samples}"),
                "sampled_counts": d["sampled"]["counts"],
                "mean_generated_tokens": d["sampled"]["mean_generated_tokens"],
                "by_family": d["sampled"]["by_family"],
            }
            for arm, d in eval_docs.items()
        },
        "paired_A_vs_3584": paired_a_vs_3584,
        "paired_B_vs_A": paired_b_vs_a,
        "paired_B_vs_3584": paired_b_vs_3584,
        "e1_A_to_B_best": e1_a_to_b,
        "gate": gate,
        "total_elapsed_seconds": round(time.monotonic() - t_total, 3),
    }
    (results_dir / "ridge_stage1_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[Ridge] Gate verdict={gate['verdict']} | "
        f"dev_v2 NLL: 3584={gate['dev_v2_nll_3584']:.5f}, A={gate['dev_v2_nll_3072_A']:.5f}, "
        f"B_best={gate['dev_v2_nll_3072_B_best']:.5f} "
        f"(compression={gate['nll_loss_compression_ratio'] * 100:.1f}%, "
        f"B-A CI95={gate['b_vs_a_nll_ci95']})",
        flush=True,
    )
    return summary


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-checkpoint", type=Path, required=True)
    parser.add_argument("--calib-fit", type=Path, required=True)
    parser.add_argument("--calib-val", type=Path, required=True)
    parser.add_argument("--dev-v2", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--tmp-ckpt-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=3072)
    parser.add_argument("--alphas", type=float, nargs="+", default=list(DEFAULT_ALPHAS))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--amp", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--seq-len", type=int, default=384)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-samples", type=int, default=6)
    parser.add_argument("--sample-temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--rollout-batch-size", type=int, default=200)
    parser.add_argument("--eval-seed", type=int, default=10042)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_ridge_screening(
        seed_checkpoint=args.seed_checkpoint,
        calib_fit_path=args.calib_fit,
        calib_val_path=args.calib_val,
        dev_v2_path=args.dev_v2,
        results_dir=args.results_dir,
        tmp_ckpt_dir=args.tmp_ckpt_dir,
        width=args.width,
        alphas=args.alphas,
        device=args.device,
        amp=args.amp,
        seq_len=args.seq_len,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        eval_samples=args.eval_samples,
        sample_temperature=args.sample_temperature,
        top_k=args.top_k,
        rollout_batch_size=args.rollout_batch_size,
        eval_seed=args.eval_seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
