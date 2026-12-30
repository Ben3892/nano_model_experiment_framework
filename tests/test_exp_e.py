"""Unit tests for Exp E zero-leakage splits, FP64 Ridge compensation, E1/E2/E3 tools, and pure-PyTorch CI imports."""
from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

import torch

from scripts.exp_e.e2_crossover import (
    _sync_contrast_bootstrap,
    analyze_length_relaxation,
    freeze_e2_datasets,
)
from scripts.exp_e.e3_prefix_probe import (
    analyze_e3_results,
    build_prefix_cutpoints,
    detect_first_arithmetic_error,
    safe_eval_arithmetic,
    select_e3_questions,
    strip_final_answer,
)
from scripts.exp_e.e4_routing import (
    ARM_KEYS_MAIN,
    TIER_BOUNDARY,
    TIER_STABLE,
    TIER_UNSOLVED,
    analyze_e4_experiment,
    build_e4_routed_datasets,
    classify_student_mastery_tiers,
    compute_equal_gpu_time_steps,
    estimate_pure_seconds_per_step,
    evaluate_e4_gates,
    stratified_deterministic_downsample,
    sync_e4_contrasts_bootstrap,
)
from scripts.exp_e.e4_v2_synthesis import (
    analyze_e4_v2_experiment,
    build_round2_student_dataset,
    build_v2a_curriculum_datasets,
    compute_v2a_curriculum_budget,
    compute_v2b_equal_time_budget,
    evaluate_v2_win_win_gates,
    train_in_memory_two_phase_sft,
)
from scripts.exp_e.p2_2_confirm import (
    analyze_confirm_results,
    create_final_lock,
    run_locked_confirm_eval,
    verify_confirm_seal,
    verify_final_lock,
)
from scripts.exp_e.eval_suite import (
    _guard_not_locked_confirm,
    e1_decomposition,
    stratified_paired_bootstrap,
)
from scripts.exp_e.prepare import audit_pairwise_zero_overlap, build_exp_e_dataset
from scripts.exp_e.ridge_screen import evaluate_ridge_gate
from src.datasets.gsm8k import _write_jsonl
from src.models.qwen35_ridge import (
    accumulate_independent_stats,
    build_compensated_model,
    compute_channel_importance,
    compute_channel_maps,
    evaluate_weights_on_calib_val,
    ridge_lambda,
    solve_down_proj_ridge,
    solve_independent_weights,
    solve_sequential_weights,
)


def _make_raw_math_row(idx: int, *, simple: bool) -> dict[str, str]:
    ans = idx + 10
    if simple:
        cot = f"Start with {idx}.\nAdd 10: {idx} + 10 = {ans}.\n#### {ans}"
    else:
        cot = (
            f"Step 1: {idx} + 2 = {idx + 2}.\n"
            f"Step 2: {idx + 2} + 3 = {idx + 5}.\n"
            f"Step 3: {idx + 5} + 2 = {idx + 7}.\n"
            f"Step 4: {idx + 7} + 3 = {ans}.\n"
            f"#### {ans}"
        )
    return {"question": f"Unique question number {idx} ({'simple' if simple else 'complex'})?", "answer": cot}


class ExpEPrepareTests(unittest.TestCase):
    def test_exp_e_zero_overlap_stratification_and_confirm_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_train = [_make_raw_math_row(i, simple=(i % 2 == 0)) for i in range(60)]
            raw_test = [_make_raw_math_row(1000 + i, simple=(i % 2 == 0)) for i in range(40)]
            # Inject an overlap between raw_train[59] and raw_test[0] to verify test-priority exclusion.
            raw_train[59]["question"] = raw_test[0]["question"]
            _write_jsonl(root / "raw_train.jsonl", raw_train)
            _write_jsonl(root / "raw_test.jsonl", raw_test)

            # Build synthetic Exp D splits using first 10 train rows.
            exp_d = root / "exp_d"
            (exp_d / "rsi").mkdir(parents=True)
            def _to_sft(r):
                return {"prompt": r["question"], "response": r["answer"]}
            def _to_q(r, split, idx):
                ans = r["answer"].rsplit("####", 1)[1].strip()
                return {"id": f"{split}-{idx}", "family": f"{split}_simple", "prompt": r["question"], "answer": ans, "response": r["answer"]}

            _write_jsonl(exp_d / "sft_train.jsonl", [_to_sft(raw_train[0]), _to_sft(raw_train[1])])
            _write_jsonl(exp_d / "sft_valid.jsonl", [_to_sft(raw_train[2]), _to_sft(raw_train[3])])
            _write_jsonl(exp_d / "rsi/rollout.jsonl", [_to_q(raw_train[4], "rollout", 0), _to_q(raw_train[5], "rollout", 1)])
            _write_jsonl(exp_d / "rsi/replay.jsonl", [_to_q(raw_train[6], "replay", 0), _to_q(raw_train[7], "replay", 1)])
            _write_jsonl(exp_d / "rsi/monitor.jsonl", [_to_q(raw_train[8], "monitor", 0), _to_q(raw_train[9], "monitor", 1)])

            # Historical test exclusion covers raw_test[0..7] (including mixed whitespace/case variant).
            hist_file = root / "hist_dev.jsonl"
            hist_rows = [{"id": f"h-{i}", "family": "dev_simple", "prompt": raw_test[i]["question"].upper() + "  ", "answer": "0"} for i in range(8)]
            _write_jsonl(hist_file, hist_rows)

            out_dir = root / "exp_e"
            manifest = build_exp_e_dataset(
                raw_train_file=root / "raw_train.jsonl",
                raw_test_file=root / "raw_test.jsonl",
                exp_d_dir=exp_d,
                output_dir=out_dir,
                historical_eval_files=[hist_file],
                prompt_token_counter=lambda s: len(s.split()),
                text_token_counter=lambda s: len(s.split()),
                seed=20261230,
                seq_len=384,
                max_new_tokens=192,
                calib_fit_size=12,
                calib_val_size=8,
                dev_v2_size=10,
                confirm_v2_size=12,
                lock_confirm=True,
            )

            self.assertTrue(manifest["zero_overlap_verified"])
            self.assertEqual(manifest["splits"]["calib_fit"], 12)
            self.assertEqual(manifest["splits"]["calib_val"], 8)
            self.assertEqual(manifest["splits"]["dev_v2"], 10)
            self.assertEqual(manifest["splits"]["confirm_v2"], 12)
            self.assertEqual(manifest["family_counts"]["calib_fit"], {"calib_fit_complex": 6, "calib_fit_simple": 6})
            self.assertEqual(manifest["family_counts"]["dev_v2"], {"dev_v2_complex": 5, "dev_v2_simple": 5})
            self.assertEqual(manifest["family_counts"]["confirm_v2"], {"confirm_v2_complex": 6, "confirm_v2_simple": 6})
            self.assertTrue(all(v == 0 for v in manifest["pairwise_overlap"].values()))
            self.assertTrue(all(v == 0 for v in manifest["historical_eval_overlap"].values()))

            confirm_path = out_dir / "confirm_v2.jsonl"
            mode = stat.S_IMODE(confirm_path.stat().st_mode)
            self.assertEqual(mode, 0o444)
            with self.assertRaises(PermissionError):
                _guard_not_locked_confirm(confirm_path)
            # Cleanup read-only file before TemporaryDirectory exits.
            os.chmod(confirm_path, 0o644)

    def test_audit_detects_nfkc_casefold_leakage(self):
        with self.assertRaisesRegex(ValueError, "non-zero overlap"):
            audit_pairwise_zero_overlap({
                "calib_fit": [{"prompt": "Hello   World!"}],
                "dev_v2": [{"prompt": "hello world!"}],
            })


class RidgeCompensationTests(unittest.TestCase):
    def test_closed_form_fp64_numerical_precision_and_alpha_infinity_limit(self):
        gen = torch.Generator().manual_seed(123)
        n_tok, d_full, d_keep, d_hid = 256, 32, 24, 16
        h_full = torch.randn(n_tok, d_full, generator=gen, dtype=torch.float64)
        w_orig = torch.randn(d_hid, d_full, generator=gen, dtype=torch.float64)
        kept = list(range(d_keep))
        h_sub = h_full[:, kept]
        w_sub = w_orig[:, kept]
        y_orig = h_full @ w_orig.T

        gram = h_sub.T @ h_sub
        cross = h_sub.T @ y_orig

        for mode in ("b1_shrink", "b2_zero"):
            alpha = 1e-2
            w_sol, info = solve_down_proj_ridge(gram, cross, w_sub, alpha=alpha, mode=mode)
            lam = ridge_lambda(gram, alpha)
            eye = torch.eye(d_keep, dtype=torch.float64)
            rhs = (cross + lam * w_sub.T) if mode == "b1_shrink" else cross
            expected = torch.linalg.solve(gram + lam * eye, rhs).T
            torch.testing.assert_close(w_sol, expected, rtol=1e-12, atol=1e-12)
            self.assertTrue(info["cholesky_ok"])
            if mode == "b1_shrink":
                self.assertLessEqual(info["quad_obj_delta"], 1e-12)

        # Alpha -> infinity: B1 converges to truncated weights W_sub; B2 converges to zero.
        w_b1_inf, _ = solve_down_proj_ridge(gram, cross, w_sub, alpha=1e12, mode="b1_shrink")
        torch.testing.assert_close(w_b1_inf, w_sub, rtol=1e-9, atol=1e-9)

        w_b2_inf, _ = solve_down_proj_ridge(gram, cross, w_sub, alpha=1e12, mode="b2_zero")
        torch.testing.assert_close(w_b2_inf, torch.zeros_like(w_sub), rtol=0.0, atol=1e-9)

        # Unpruned identity: when d_keep == d_full, B1 returns exact W_orig for any alpha > 0.
        g_full = h_full.T @ h_full
        c_full = h_full.T @ y_orig
        w_id, _ = solve_down_proj_ridge(g_full, c_full, w_orig, alpha=1e-1, mode="b1_shrink")
        torch.testing.assert_close(w_id, w_orig, rtol=1e-11, atol=1e-11)

    def test_independent_and_sequential_ridge_on_tiny_qwen35(self):
        try:
            from tests.test_hf_qwen35 import _HAS_TRANSFORMERS, _create_tiny_qwen35_fixture
        except ImportError:
            from test_hf_qwen35 import _HAS_TRANSFORMERS, _create_tiny_qwen35_fixture
        if not _HAS_TRANSFORMERS:
            self.skipTest("Requires Transformers")
        from src.models.hf_model import HFCausalLM

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = _create_tiny_qwen35_fixture(Path(tmp) / "tiny")
            adapter = HFCausalLM.from_pretrained(ckpt, device="cpu", dtype="float32").eval()
            orig_state = {k: v.clone() for k, v in adapter.state_dict().items()}

            fit_rows = [
                {"prompt": f"Compute {i} + 2", "response": f"{i} + 2 = {i + 2}\n#### {i + 2}"}
                for i in range(6)
            ]
            val_rows = [
                {"prompt": f"Compute {10 + i} + 3", "response": f"{10 + i} + 3 = {13 + i}\n#### {13 + i}"}
                for i in range(4)
            ]

            imp, base_nll, n_tok = compute_channel_importance(adapter, fit_rows, seq_len=64, batch_size=2, amp_bf16=False)
            self.assertGreater(n_tok, 0)
            self.assertTrue(torch.isfinite(imp).all())

            width = 64  # tiny fixture has intermediate_size=96
            ch_ids = compute_channel_maps(imp, width)
            ind_stats = accumulate_independent_stats(adapter, fit_rows, ch_ids, seq_len=64, batch_size=2, amp_bf16=False)
            w_ind, _ = solve_independent_weights(adapter.model, ind_stats, alpha=1e-2, mode="b1_shrink")
            w_seq, _, seq_tok = solve_sequential_weights(
                adapter, fit_rows, ch_ids, alpha=1e-2, mode="b1_shrink",
                seq_len=64, batch_size=2, amp_bf16=False,
                layer0_gram_cross=(ind_stats["grams"][0], ind_stats["crosses"][0]),
            )
            self.assertEqual(seq_tok, ind_stats["total_tokens"])
            # Layer 0 has identical input distribution so independent == sequential exactly.
            torch.testing.assert_close(w_ind[0], w_seq[0], rtol=1e-6, atol=1e-6)

            # Original adapter weights and MLP modules must be 100% untouched after sequential fit & val eval.
            val_nll, _ = evaluate_weights_on_calib_val(
                adapter, val_rows, ch_ids, w_seq, seq_len=64, batch_size=2, amp_bf16=False
            )
            self.assertGreater(val_nll, 0.0)
            for k, v in adapter.state_dict().items():
                self.assertTrue(torch.equal(v, orig_state[k]), f"source weight mutated: {k}")

            pruned_model, rec = build_compensated_model(adapter.model, width, imp, w_seq)
            self.assertEqual(rec["structure"]["intermediate_size"], width)
            torch.testing.assert_close(pruned_model.model.layers[0].mlp.down_proj.weight, w_seq[0])

    def test_ridge_gate_verdicts(self):
        paired_go = {"all": {"gold_nll": {"delta": -0.06, "ci95": [-0.08, -0.04]}, "pass1": {"delta": 0.02}, "no_eos": {"delta": -0.01}}}
        res_go = evaluate_ridge_gate(nll_3584=0.60, nll_a=0.70, nll_b=0.64, paired_b_vs_a=paired_go)
        self.assertEqual(res_go["verdict"], "GO")
        self.assertAlmostEqual(res_go["nll_loss_compression_ratio"], 0.60)

        paired_nogo = {"all": {"gold_nll": {"delta": -0.02, "ci95": [-0.03, -0.01]}, "pass1": {"delta": 0.0}, "no_eos": {"delta": 0.0}}}
        res_nogo = evaluate_ridge_gate(nll_3584=0.60, nll_a=0.70, nll_b=0.68, paired_b_vs_a=paired_nogo)
        self.assertEqual(res_nogo["verdict"], "NO-GO")


class E1E2E3Tests(unittest.TestCase):
    def test_e1_decomposition_accounting_identity(self):
        qs = [{"id": f"q{i}", "family": "dev_v2_simple" if i < 2 else "dev_v2_complex"} for i in range(4)]
        # q0: 0->2 (new +2), q1: 3->0 (lost -3), q2: 2->5 (common +3), q3: 6->5 (common -1, 6/6 regressed)
        before_hits = [0, 3, 2, 6]
        after_hits = [2, 0, 5, 5]
        def _mk(hits_list):
            rows = []
            for q, h in zip(qs, hits_list):
                for s in range(6):
                    rows.append({"id": q["id"], "sample": s, "result": "correct" if s < h else "wrong", "generated_tokens": 50})
            return rows

        dec = e1_decomposition(qs, _mk(before_hits), _mk(after_hits), repeats=6)
        self.assertTrue(dec["correct_hits_delta"]["identity_verified"])
        self.assertEqual(dec["new_solvable_questions"], 1)
        self.assertEqual(dec["lost_solvable_questions"], 1)
        self.assertEqual(dec["common_solvable_questions"], 2)
        self.assertEqual(dec["correct_hits_delta"]["from_new_solvable"], 2)
        self.assertEqual(dec["correct_hits_delta"]["from_lost_solvable"], -3)
        self.assertEqual(dec["correct_hits_delta"]["from_common_solvable"], 2)
        self.assertEqual(dec["correct_hits_delta"]["total"], 1)
        self.assertEqual(dec["full_hit_regressed_questions"], 1)

    def test_e2_freeze_datasets_intersection_matching_and_2x2_bootstrap(self):
        qs = [
            {"id": f"r-{i}", "family": "rollout_simple", "prompt": f"P{i}?", "answer": str(i)}
            for i in range(6)
        ]
        replay = [
            {"id": f"rep-{i}", "family": "replay_simple", "prompt": f"R{i}?", "answer": str(i), "response": f"gold {i}\n#### {i}"}
            for i in range(4)
        ]
        monitor = replay[:2]
        # S solves r-0, r-1, r-2; O solves r-1, r-2, r-3, r-4. Intersection = {r-1, r-2}.
        roll_s = []
        roll_o = []
        for i, q in enumerate(qs):
            for s in range(3):
                if i in (0, 1, 2):
                    txt = ("short step " * (s + 1)) + f"\n#### {i}"
                    roll_s.append({"id": q["id"], "sample": s, "response": txt, "result": "correct"})
                else:
                    roll_s.append({"id": q["id"], "sample": s, "response": "wrong\n#### 999", "result": "wrong"})
                if i in (1, 2, 3, 4):
                    txt = ("short step " * (s + 2)) + f"\n#### {i}"
                    roll_o.append({"id": q["id"], "sample": s, "response": txt, "result": "correct"})
                else:
                    roll_o.append({"id": q["id"], "sample": s, "response": "wrong\n#### 999", "result": "wrong"})

        with tempfile.TemporaryDirectory() as tmp:
            m = freeze_e2_datasets(
                rollout_questions=qs,
                replay_questions=replay,
                monitor_questions=monitor,
                rollouts_s=roll_s,
                rollouts_o=roll_o,
                output_dir=Path(tmp),
                token_counter=lambda text: len(text.split()) + 1,
            )
            self.assertEqual(m["coverage"]["S_positive_prompts"], 3)
            self.assertEqual(m["coverage"]["O_positive_prompts"], 4)
            self.assertEqual(m["coverage"]["intersection_prompts"], 2)
            self.assertEqual(m["coverage"]["O_only_prompts"], 2)
            self.assertEqual(m["D_inter"]["mean_abs_token_diff"], 0.0)

        # Verify synchronized 2x2 contrast bootstrap exact algebra.
        def _mk_table(a_val, b_val, c_val, d_val):
            return {
                arm: {
                    f"q{i}": {"family": "dev_v2_simple" if i < 2 else "dev_v2_complex",
                              "pass1": val, "pass_k": val, "greedy": val, "no_eos": 0.0}
                    for i in range(4)
                }
                for arm, val in (("A", a_val), ("B", b_val), ("C", c_val), ("D", d_val))
            }

        by_seed = {42: _mk_table(0.2, 0.3, 0.4, 0.6), 43: _mk_table(0.2, 0.3, 0.4, 0.6)}
        res = _sync_contrast_bootstrap(by_seed, draws=200, seed=42)
        pooled = res["pooled_3seed"]
        self.assertAlmostEqual(pooled["weight_effect_on_DS__C_minus_A"]["pass1"]["delta"], 0.2)
        self.assertAlmostEqual(pooled["data_effect_from_S__B_minus_A"]["pass1"]["delta"], 0.1)
        self.assertAlmostEqual(pooled["synergy_interaction__(D-C)-(B-A)"]["pass1"]["delta"], 0.1)

    def test_length_relaxation_pairs_with_skip_gold_nll_docs(self):
        def _mk_doc(pass_counts, with_nll=True):
            sampled_scores, greedy_scores = [], []
            for i, c in enumerate(pass_counts):
                fam = "dev_v2_simple" if i < 2 else "dev_v2_complex"
                s = {"id": f"q{i}", "family": fam, "correct": c, "samples": 6, "no_eos": 0, "tokens": 600}
                if with_nll:
                    s["nll_sum"] = 50.0
                    s["gold_tokens"] = 100
                sampled_scores.append(s)
                greedy_scores.append({"id": f"q{i}", "family": fam, "correct": int(c >= 3), "samples": 1})
            return {
                "split_sha256": "abc",
                "sampled": {
                    "metrics": {"pass@1": sum(pass_counts) / (6 * len(pass_counts)), "pass@6": sum(c > 0 for c in pass_counts) / len(pass_counts)},
                    "counts": {"correct": sum(pass_counts)},
                    "mean_generated_tokens": 100.0,
                    "scores": sampled_scores,
                },
                "greedy": {"metrics": {"pass@1": 0.5}, "scores": greedy_scores},
            }

        docs_192 = {"O": _mk_doc([1, 2, 1, 2], True), "D": _mk_doc([3, 4, 3, 4], True)}
        docs_384 = {"O": _mk_doc([2, 2, 2, 2], False), "D": _mk_doc([4, 4, 4, 4], False)}
        res = analyze_length_relaxation(docs_192, docs_384, pairs=(("O", "D"),), draws=200, seed=42)
        self.assertAlmostEqual(res["pair_retention"]["O_to_D"]["retained_fraction"], 1.0)

    def test_e3_arithmetic_error_detector_and_prefix_slicing(self):
        # Clean reasoning with final answer stripped
        raw = "First 3 + 5 = 8.\nThen 8 * 2 = 16.\n#### 16"
        self.assertEqual(strip_final_answer(raw), "First 3 + 5 = 8.\nThen 8 * 2 = 16.")
        self.assertIsNone(detect_first_arithmetic_error(strip_final_answer(raw)))

        # Colloquial chained run-on equality must NOT trigger false positive
        runon = "Compute: 3 + 5 = 8 + 2 = 10 apples."
        self.assertIsNone(detect_first_arithmetic_error(runon))

        # Benign rounding and % unit conventions must NOT trigger false positive
        benign = "Ratio is 10 / 3 = 3.33.\nPercent is 20 / 100 = 20%.\nDiscount: 100 - 20% = 80."
        self.assertIsNone(detect_first_arithmetic_error(benign))

        # Genuine arithmetic error detected with accurate pre/post cutpoints
        buggy = "First he buys 3 + 5 = 8 pens.\nThen he pays 8 * 4 = 36 dollars.\nTotal is 36 + 2 = 38."
        err = detect_first_arithmetic_error(buggy)
        self.assertIsNotNone(err)
        self.assertEqual(err["lhs_value"], "32")
        self.assertEqual(err["rhs_value"], "36")
        self.assertIn("8 * 4 = 36", err["equation_text"])

        encode_words = lambda s: s.split()
        cuts = build_prefix_cutpoints(buggy, encode_words)
        self.assertTrue(cuts["error_detected"])
        self.assertEqual(cuts["label_to_cut"]["ratio_0"], 0)
        self.assertLess(cuts["label_to_cut"]["pre_error"], cuts["label_to_cut"]["post_error"])
        # Pre-error prefix does not contain '36'; post-error prefix includes '36'.
        pre_words = " ".join(cuts["reasoning_ids"][: cuts["label_to_cut"]["pre_error"]])
        post_words = " ".join(cuts["reasoning_ids"][: cuts["label_to_cut"]["post_error"]])
        self.assertNotIn("36", pre_words)
        self.assertIn("36", post_words)

        # Safe arithmetic evaluator rejects non-arithmetic / variable strings
        self.assertIsNone(safe_eval_arithmetic("2x + 3"))
        self.assertIsNone(safe_eval_arithmetic("__import__('os')"))
        from decimal import Decimal
        self.assertEqual(safe_eval_arithmetic("50% of 80"), Decimal("40"))

    def test_e3_tier_selection_and_analysis_gate(self):
        qs = [
            {"id": f"q-{i:02d}", "family": "rollout_simple" if i % 2 == 0 else "rollout_complex",
             "prompt": f"Q{i}?", "answer": "42"}
            for i in range(12)
        ]
        # 6 questions with 0/6, 4 questions with 1/6, 2 questions with 3/6
        hit_map = [0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 3, 4]
        rollouts = []
        for q, h in zip(qs, hit_map):
            for s in range(6):
                rollouts.append({
                    "id": q["id"], "sample": s,
                    "response": "3 + 5 = 8\n#### 42" if s < h else "Step: 3 + 5 = 9\n#### 9",
                    "result": "correct" if s < h else "wrong",
                })
        selected = select_e3_questions(qs, rollouts, tier_targets={"0": 4, "1-2": 3, "3-4": 2}, seed=42)
        self.assertEqual(len(selected), 9)
        self.assertTrue(all(item["selected_result"] == "wrong" for item in selected))

        specs = []
        for item in selected:
            cut_info = build_prefix_cutpoints(strip_final_answer(item["student_response"]), lambda s: s.split())
            specs.append({**item, **cut_info})

        # Synthetic continuations: Teacher succeeds on post_error at identical length, Student fails.
        t_recs, s_recs = [], []
        for sp in specs:
            for cut in sp["unique_cuts"]:
                for rep in range(3):
                    t_recs.append({
                        "id": sp["id"], "cut": cut, "sample": rep, "generated_tokens": 40,
                        "result": "correct", "continuation": "Actually 3+5=8, answer 42\n#### 42",
                    })
                    s_recs.append({
                        "id": sp["id"], "cut": cut, "sample": rep, "generated_tokens": 42,
                        "result": "wrong", "continuation": "So 9\n#### 9",
                    })
        ana = analyze_e3_results(specs, t_recs, s_recs, draws=200, seed=42)
        self.assertTrue(ana["e4_routing_gate"]["gate_passed"])
        self.assertEqual(ana["e4_routing_gate"]["recommended_e4_route_for_0_of_6"], "student_trajectory_opd")
        self.assertAlmostEqual(ana["e4_routing_gate"]["post_error_length_matched_tol16"], 1.0)

    def test_pure_pytorch_ci_imports_without_transformers_or_safetensors(self):
        code = (
            "import sys\n"
            "for mod in ('transformers', 'safetensors', 'datasets', 'pyarrow'):\n"
            "    sys.modules[mod] = None\n"
            "import src.models.qwen35_ridge\n"
            "import scripts.exp_e.prepare\n"
            "import scripts.exp_e.eval_suite\n"
            "import scripts.exp_e.ridge_screen\n"
            "import scripts.exp_e.e2_crossover\n"
            "import scripts.exp_e.e3_prefix_probe\n"
            "import scripts.exp_e.e4_routing\n"
            "import scripts.exp_e.e4_v2_synthesis\n"
            "import scripts.exp_e.p2_2_confirm\n"
            "print('OK')\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"Pure-Torch import failed:\n{proc.stderr}")
        self.assertIn("OK", proc.stdout)


class E4RoutingTests(unittest.TestCase):
    def test_e4_tier_classification_and_stratified_downsampling(self):
        qs = [
            {"id": f"r-{i:02d}", "family": "rollout_simple" if i % 2 == 0 else "rollout_complex"}
            for i in range(30)
        ]
        # 10 unsolved (0/6), 10 boundary (1-4/6), 10 stable (5-6/6)
        hit_counts = [0] * 10 + [1, 2, 3, 4, 1, 2, 3, 4, 2, 3] + [5, 6] * 5
        rollouts = []
        for q, h in zip(qs, hit_counts, strict=True):
            for s in range(6):
                rollouts.append({
                    "id": q["id"],
                    "sample": s,
                    "response": "ok\n#### 1" if s < h else "bad\n#### 0",
                    "result": "correct" if s < h else "wrong",
                })

        tiers = classify_student_mastery_tiers(qs, rollouts, repeats=6)
        self.assertEqual(tiers["tier_counts"], {TIER_UNSOLVED: 10, TIER_BOUNDARY: 10, TIER_STABLE: 10})

        fam_by_id = {q["id"]: q["family"] for q in qs}
        stable_ids = tiers["ids_by_tier"][TIER_STABLE]
        kept = stratified_deterministic_downsample(stable_ids, fam_by_id, keep_rate=0.10, seed=42)
        self.assertEqual(len(kept), 1)
        self.assertEqual(
            kept,
            stratified_deterministic_downsample(stable_ids, fam_by_id, keep_rate=0.10, seed=42),
        )

        # 20 stable questions (10 simple, 10 complex) -> 10% keeps 2 (1 simple, 1 complex).
        stable20 = [f"s-{i:02d}" for i in range(20)]
        fam20 = {qid: ("simple" if i < 10 else "complex") for i, qid in enumerate(stable20)}
        kept20 = stratified_deterministic_downsample(stable20, fam20, keep_rate=0.10, seed=42)
        self.assertEqual(len(kept20), 2)
        self.assertEqual({fam20[qid] for qid in kept20}, {"simple", "complex"})

        # Missing sample triggers strict error.
        with self.assertRaisesRegex(ValueError, "expected exactly 6 rollouts"):
            classify_student_mastery_tiers(qs, rollouts[:-1], repeats=6)

    def test_e4_build_routed_datasets_exact_quotas_and_non_degenerate_random_matched(self):
        # 50 questions: 20 in 0/6, 10 in 1-4/6, 20 in 5-6/6
        qs = [
            {
                "id": f"r-{i:02d}",
                "family": "rollout_simple" if i % 2 == 0 else "rollout_complex",
                "prompt": f"Solve problem {i}?",
                "answer": str(i),
            }
            for i in range(50)
        ]
        replay = [
            {
                "id": f"rep-{i:02d}",
                "family": "replay_simple",
                "prompt": f"Gold problem {i}?",
                "answer": str(i),
                "response": f"gold step one two three {i}\n#### {i}",
            }
            for i in range(20)
        ]
        monitor = replay[:4]

        student_rollouts = []
        teacher_rollouts = []
        for i, q in enumerate(qs):
            if i < 20:
                s_hits = 0
            elif i < 30:
                s_hits = 2
            else:
                s_hits = 6
            for s in range(6):
                student_rollouts.append({
                    "id": q["id"],
                    "sample": s,
                    "response": f"student cot {i} v{s}\n#### {i}" if s < s_hits else "wrong\n#### -1",
                    "result": "correct" if s < s_hits else "wrong",
                })
            # Teacher rescues 14/20 of 0/6 (i=0..13), fails on i=14..19 (both zero),
            # and solves all 1-6/6 (i=20..49). Inject one overlength sample on i=0 sample 0.
            t_ok = (i < 14) or (i >= 20)
            for s in range(3):
                if i == 0 and s == 0:
                    resp = ("overflow " * 60) + f"\n#### {i}"
                else:
                    resp = f"teacher cot {i} v{s}\n#### {i}"
                teacher_rollouts.append({
                    "id": q["id"],
                    "sample": s,
                    "response": resp if t_ok else "t_wrong\n#### -1",
                    "result": "correct" if t_ok else "wrong",
                })

        tok_resp = lambda text: len(text.split()) + 1
        tok_prompt = lambda text: len(text.split()) + 4

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            manifest = build_e4_routed_datasets(
                rollout_questions=qs,
                replay_questions=replay,
                monitor_questions=monitor,
                student_rollouts=student_rollouts,
                teacher_rollouts=teacher_rollouts,
                output_dir=out_dir,
                token_counter=tok_resp,
                prompt_token_counter=tok_prompt,
                seq_len=32,
                replay_fraction=0.4,
                stable_keep_rate=0.10,
                routing_seed=42,
                random_matched_seeds=(42, 43, 44),
            )
            self.assertEqual(manifest["student_tiers"]["tier_counts"], {"0/6": 20, "1-4/6": 10, "5-6/6": 20})
            self.assertEqual(manifest["teacher_probe"]["tier0_teacher_rescued"], 14)
            self.assertEqual(manifest["teacher_probe"]["tier0_both_unsolved_skipped"], 6)
            self.assertEqual(manifest["teacher_probe"]["teacher_filter_stats"]["overlength_correct_dropped"], 1)
            self.assertLessEqual(manifest["stable_keep_actual_rate"], 0.10)

            a1 = manifest["arms"]["arm1_baseline_fixed"]
            a3 = manifest["arms"]["arm3_student_only"]
            a4 = manifest["arms"]["arm4_student_teacher"]
            self.assertEqual((a1["student_examples"], a1["teacher_examples"]), (30, 0))
            self.assertEqual((a3["student_examples"], a3["teacher_examples"]), (12, 0))
            self.assertEqual((a4["student_examples"], a4["teacher_examples"]), (12, 14))
            self.assertEqual(a4["tier_by_source"]["0/6"], {"student": 0, "teacher": 14})
            self.assertEqual(a4["tier_by_source"]["1-4/6"], {"student": 10, "teacher": 0})
            self.assertEqual(a4["tier_by_source"]["5-6/6"], {"student": 2, "teacher": 0})
            self.assertAlmostEqual(a4["actual_replay_fraction"], 0.4, delta=0.05)

            for s in ("42", "43", "44"):
                a2 = manifest["arms"]["arm2_random_matched_by_seed"][s]
                self.assertEqual(a2["teacher_examples"], a4["teacher_examples"])
                self.assertEqual(a2["student_examples"], a4["student_examples"])
                self.assertEqual(a2["unique_fresh_prompts"], a4["unique_fresh_prompts"])
                self.assertTrue(a2["randomization_audit"]["non_degenerate_teacher_swap"])
                self.assertGreater(a2["randomization_audit"]["teacher_demos_diverted_to_student_solvable"], 0)
                self.assertGreater(a2["randomization_audit"]["tier56_total_retained"], 2)

            with self.assertRaisesRegex(ValueError, "<= 10%"):
                build_e4_routed_datasets(
                    rollout_questions=qs,
                    replay_questions=replay,
                    monitor_questions=monitor,
                    student_rollouts=student_rollouts,
                    teacher_rollouts=teacher_rollouts,
                    output_dir=out_dir / "bad",
                    token_counter=tok_resp,
                    stable_keep_rate=0.25,
                )

    def test_e4_equal_gpu_time_budget_and_marginal_step_estimator(self):
        # True model: C_fixed = 16.0s, t_pure = 1.5s/step -> 1 step = 17.5s, 40 steps = 76.0s
        est = estimate_pure_seconds_per_step(
            steps_short=1, elapsed_short=17.5, steps_long=40, elapsed_long=76.0
        )
        self.assertAlmostEqual(est["marginal_seconds_per_step"], 1.5, places=6)
        self.assertAlmostEqual(est["estimated_fixed_overhead_seconds"], 16.0, places=4)
        self.assertFalse(est["used_fallback_average"])

        plan = compute_equal_gpu_time_steps(
            n_base_steps=40,
            teacher_probe_seconds=120.0,
            seconds_per_step=est["marginal_seconds_per_step"],
            safety_factor=1.05,
        )
        # ceil(120 * 1.05 / 1.5) = 84 -> N_eqtime = 124
        self.assertEqual(plan["delta_steps"], 84)
        self.assertEqual(plan["n_equal_time_steps"], 124)
        t_arm4 = 264.8 + 120.0 + (16.0 + 40 * 1.5)
        t_arm1 = 264.8 + 0.0 + (16.0 + plan["n_equal_time_steps"] * 1.5)
        self.assertGreaterEqual(t_arm1, t_arm4)

    def test_e4_analyze_end_to_end_and_gate_verdicts(self):
        qs = [
            {
                "id": f"d-{i:02d}",
                "family": "dev_v2_simple" if i < 10 else "dev_v2_complex",
                "prompt": f"Q{i}?",
                "answer": str(i),
            }
            for i in range(20)
        ]

        def _write_eval_artifacts(res_dir: Path, tag: str, split_sha: str, hits_per_q: list[int]):
            samples = []
            scores = []
            g_scores = []
            for q, h in zip(qs, hits_per_q, strict=True):
                for s in range(6):
                    samples.append({
                        "id": q["id"],
                        "family": q["family"],
                        "sample": s,
                        "response": "ok" if s < h else "bad",
                        "generated_tokens": 60,
                        "ended": True,
                        "result": "correct" if s < h else "wrong",
                    })
                scores.append({
                    "id": q["id"], "family": q["family"], "correct": h, "samples": 6,
                    "no_eos": 0, "unparseable": 0, "too_long": 0, "wrong": 6 - h,
                    "tokens": 360, "nll_sum": 40.0 - 0.5 * h, "gold_tokens": 50,
                })
                g_scores.append({
                    "id": q["id"], "family": q["family"], "correct": int(h >= 3), "samples": 1,
                })
            samples_path = res_dir / f"dev_v2_{tag}.sampled.samples.jsonl"
            _write_jsonl(samples_path, samples)
            doc = {
                "split_sha256": split_sha,
                "gold_nll": sum(s["nll_sum"] for s in scores) / sum(s["gold_tokens"] for s in scores),
                "sampled": {
                    "samples_file": str(samples_path.resolve()),
                    "metrics": {
                        "pass@1": sum(hits_per_q) / (6.0 * len(qs)),
                        "pass@6": sum(h > 0 for h in hits_per_q) / float(len(qs)),
                    },
                    "by_family": {},
                    "counts": {"correct": sum(hits_per_q), "wrong": 6 * len(qs) - sum(hits_per_q)},
                    "mean_generated_tokens": 60.0,
                    "scores": scores,
                },
                "greedy": {
                    "metrics": {"pass@1": sum(g["correct"] for g in g_scores) / float(len(qs))},
                    "scores": g_scores,
                },
            }
            (res_dir / f"dev_v2_{tag}.json").write_text(json.dumps(doc), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_path = root / "dev_v2.jsonl"
            _write_jsonl(dev_path, qs)
            from src.contracts import file_sha256
            split_sha = file_sha256(dev_path)
            res_dir = root / "exp4"
            res_dir.mkdir()

            s_meta = root / "rollouts_O.meta.json"
            t_meta = root / "rollouts_teacher_0of6.meta.json"
            s_meta.write_text(json.dumps({"elapsed_seconds": 260.0, "total_generated_tokens": 400000}))
            t_meta.write_text(json.dumps({"elapsed_seconds": 120.0, "total_generated_tokens": 100000}))

            _write_eval_artifacts(res_dir, "O", split_sha, [1] * 10 + [0] * 10)
            arm_hits = {
                "arm1_eqtime": [2] * 10 + [1] * 10,
                "arm1_eqstep": [2] * 10 + [1] * 10,
                "arm2":        [2] * 10 + [2] * 10,
                "arm3_eqtime": [3] * 10 + [1] * 10,
                "arm3_eqstep": [3] * 10 + [1] * 10,
                "arm4":        [5] * 10 + [4] * 10,
            }
            arm_train_time = {
                "arm1_eqtime": (124, 200.0),
                "arm1_eqstep": (40, 75.0),
                "arm2": (40, 74.0),
                "arm3_eqtime": (124, 202.0),
                "arm3_eqstep": (40, 75.0),
                "arm4": (40, 75.0),
            }
            for seed in (42, 43, 44):
                for arm in ARM_KEYS_MAIN:
                    tag = f"{arm}_seed{seed}"
                    _write_eval_artifacts(res_dir, tag, split_sha, arm_hits[arm])
                    td = res_dir / "train_logs" / tag
                    td.mkdir(parents=True)
                    steps, elapsed = arm_train_time[arm]
                    (td / "summary.json").write_text(json.dumps({
                        "steps": steps,
                        "elapsed_seconds": elapsed,
                        "train_token_slots": steps * 16 * 384,
                        "supervised_tokens": steps * 1200,
                        "peak_memory_mb": 30000.0,
                    }))

            out = analyze_e4_experiment(
                dev_v2_path=dev_path,
                results_dir=res_dir,
                student_probe_meta_path=s_meta,
                teacher_probe_meta_path=t_meta,
                seeds=(42, 43, 44),
                draws=300,
            )
            self.assertEqual(out["p2_1_gates"]["verdict"], "PASS_ARM4_FULL_ROUTING")
            self.assertEqual(out["p2_1_gates"]["winner"], "arm4_student_teacher")
            self.assertTrue(out["p2_1_gates"]["arm4_all_primary_gates_passed"])
            self.assertTrue(out["cost_ledger"]["equal_gpu_time_fairness_audit"]["all_seeds_arm1_eqtime_ge_arm4"])
            self.assertTrue(out["cost_ledger"]["equal_gpu_time_fairness_audit"]["all_seeds_arm3_eqtime_ge_arm4"])
            self.assertTrue(all(v["all_identities_verified"] for v in out["e1_decompositions_mean"].values()))

            # Also verify Student-Only winner branch when Arm 3 beats Arm 1 and Arm 4 == Arm 3.
            def _mk_rows(val: float):
                return {
                    f"d-{i:02d}": {
                        "family": "dev_v2_simple" if i < 10 else "dev_v2_complex",
                        "pass1": val, "pass_k": val, "greedy": val, "no_eos": 0.0,
                        "tokens": 60.0, "nll_sum": None, "gold_tokens": 0,
                    }
                    for i in range(20)
                }

            by_seed_a3 = {
                s: {
                    "arm1_eqtime": _mk_rows(0.25),
                    "arm2": _mk_rows(0.26),
                    "arm3_eqtime": _mk_rows(0.32),
                    "arm4": _mk_rows(0.32),
                }
                for s in (42, 43, 44)
            }
            c_a3 = sync_e4_contrasts_bootstrap(
                by_seed_a3,
                [
                    ("arm4_vs_arm1_eqtime", "arm1_eqtime", "arm4"),
                    ("arm4_vs_arm2", "arm2", "arm4"),
                    ("arm4_vs_arm3_eqtime", "arm3_eqtime", "arm4"),
                    ("arm3_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm3_eqtime"),
                ],
                draws=200,
                seed=42,
            )
            g_a3 = evaluate_e4_gates(c_a3)
            self.assertEqual(g_a3["verdict"], "PASS_ARM3_STUDENT_ONLY")
            self.assertEqual(g_a3["winner"], "arm3_student_only")

            # Baseline-retained branch when all arms tie.
            by_seed_tie = {
                s: {k: _mk_rows(0.28) for k in ("arm1_eqtime", "arm2", "arm3_eqtime", "arm4")}
                for s in (42, 43, 44)
            }
            c_tie = sync_e4_contrasts_bootstrap(
                by_seed_tie,
                [
                    ("arm4_vs_arm1_eqtime", "arm1_eqtime", "arm4"),
                    ("arm4_vs_arm2", "arm2", "arm4"),
                    ("arm4_vs_arm3_eqtime", "arm3_eqtime", "arm4"),
                    ("arm3_eqtime_vs_arm1_eqtime", "arm1_eqtime", "arm3_eqtime"),
                ],
                draws=200,
                seed=42,
            )
            g_tie = evaluate_e4_gates(c_tie)
            self.assertEqual(g_tie["verdict"], "NO_ROUTING_GATE_PASSED_KEEP_BASELINE")
            self.assertEqual(g_tie["winner"], "arm1_baseline_fixed")


class E4v2SynthesisAndConfirmTests(unittest.TestCase):
    def test_v2a_curriculum_datasets_and_equal_time_budget_planner(self):
        qs = [
            {
                "id": f"r-{i:02d}",
                "family": "rollout_simple" if i % 2 == 0 else "rollout_complex",
                "prompt": f"Solve problem {i}?",
                "answer": str(i),
            }
            for i in range(40)
        ]
        replay = [
            {
                "id": f"rep-{i:02d}",
                "family": "replay_simple",
                "prompt": f"Gold problem {i}?",
                "answer": str(i),
                "response": f"gold step one two {i}\n#### {i}",
            }
            for i in range(16)
        ]
        monitor = replay[:4]

        # 20 unsolved (0/6), 10 boundary (1-4/6), 10 stable (5-6/6)
        student_rollouts = []
        teacher_k1_rollouts = []
        for i, q in enumerate(qs):
            s_hits = 0 if i < 20 else (2 if i < 30 else 6)
            for s in range(6):
                student_rollouts.append({
                    "id": q["id"],
                    "sample": s,
                    "response": f"stu {i} v{s}\n#### {i}" if s < s_hits else "bad\n#### -1",
                    "result": "correct" if s < s_hits else "wrong",
                })
            if i < 20:
                t_ok = i < 9  # k=1 greedy rescues 9/20 of 0/6
                teacher_k1_rollouts.append({
                    "id": q["id"],
                    "sample": 0,
                    "response": f"teacher greedy {i}\n#### {i}" if t_ok else "bad\n#### -1",
                    "result": "correct" if t_ok else "wrong",
                })

        tok_resp = lambda t: len(t.split()) + 1
        tok_prompt = lambda t: len(t.split()) + 4

        with tempfile.TemporaryDirectory() as tmp:
            m = build_v2a_curriculum_datasets(
                rollout_questions=qs,
                replay_questions=replay,
                monitor_questions=monitor,
                student_rollouts=student_rollouts,
                teacher_k1_rollouts=teacher_k1_rollouts,
                output_dir=Path(tmp),
                token_counter=tok_resp,
                prompt_token_counter=tok_prompt,
                seq_len=64,
                replay_fraction=0.4,
                stable_keep_rate=0.10,
                routing_seed=42,
            )
            self.assertEqual(m["teacher_k1_probe"]["tier0_teacher_k1_rescued"], 9)
            self.assertEqual(m["teacher_k1_probe"]["tier0_unrescued_skipped"], 11)
            self.assertEqual(m["phase1"]["teacher_examples"], 9)
            self.assertEqual(m["phase1"]["student_examples"], 11)  # 10 boundary + 1 stable
            self.assertEqual(m["phase2"]["teacher_examples"], 0)
            self.assertEqual(m["phase2"]["student_examples"], 11)
            self.assertLessEqual(m["stable_keep_actual_rate"], 0.10)

        plan = compute_v2a_curriculum_budget(
            target_total_seconds=531.95,
            student_probe_seconds=264.847,
            teacher_k1_probe_seconds=55.0,
            fixed_overhead_seconds=36.6065,
            marginal_seconds_per_step=0.778469,
            safety_buffer_seconds=10.0,
            phase1_fraction=0.55,
            max_total_steps=210,
        )
        self.assertEqual(plan["phase1_steps"] + plan["phase2_steps"], plan["total_steps"])
        self.assertLessEqual(plan["estimated_total_seconds"], 531.95 - 10.0 + 1e-6)
        self.assertGreaterEqual(plan["total_steps"], 180)
        self.assertLessEqual(plan["total_steps"], 210)

    def test_v2b_round2_internalization_audit_and_equal_time_budget(self):
        qs = [
            {
                "id": f"r-{i:02d}",
                "family": "rollout_simple" if i % 2 == 0 else "rollout_complex",
                "prompt": f"Q{i}?",
                "answer": str(i),
            }
            for i in range(30)
        ]
        replay = [
            {
                "id": f"rep-{i:02d}",
                "family": "replay_simple",
                "prompt": f"G{i}?",
                "answer": str(i),
                "response": f"gold cot {i}\n#### {i}",
            }
            for i in range(12)
        ]
        # R0: i=0..14 are 0/6 (15 items); i=15..24 are 1-4/6 (10); i=25..29 are 5-6/6 (5).
        # Teacher rescues i=0..9 (10 of the 15 0/6 items); i=10..14 are doubly unsolved (5).
        # After R1: student internalizes 7/10 teacher-rescued (i=0..5 -> 2/6, i=6 -> 5/6)
        #           and cracks 1/5 doubly-unsolved (i=10 -> 1/6); keeps i=15..29 (i=20..29 -> 6/6).
        r0_roll, r1_roll, t_roll = [], [], []
        for i, q in enumerate(qs):
            h0 = 0 if i < 15 else (2 if i < 25 else 6)
            if i < 6:
                h1 = 2
            elif i == 6:
                h1 = 5
            elif i == 10:
                h1 = 1
            elif i < 15:
                h1 = 0
            elif i < 20:
                h1 = 3
            else:
                h1 = 6
            for s in range(6):
                r0_roll.append({
                    "id": q["id"], "sample": s,
                    "response": f"r0 {i}\n#### {i}" if s < h0 else "x\n#### -1",
                    "result": "correct" if s < h0 else "wrong",
                })
                r1_roll.append({
                    "id": q["id"], "sample": s,
                    "response": f"r1 {i}\n#### {i}" if s < h1 else "x\n#### -1",
                    "result": "correct" if s < h1 else "wrong",
                })
            if i < 15:
                t_ok = i < 10
                t_roll.append({
                    "id": q["id"], "sample": 0,
                    "response": f"t {i}\n#### {i}" if t_ok else "x\n#### -1",
                    "result": "correct" if t_ok else "wrong",
                })

        tok_resp = lambda t: len(t.split()) + 1
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m_routed = build_round2_student_dataset(
                rollout_questions=qs,
                replay_questions=replay,
                r0_student_rollouts=r0_roll,
                r1_student_rollouts=r1_roll,
                r0_teacher_rollouts=t_roll,
                output_jsonl=root / "r2_routed.jsonl",
                manifest_json=root / "r2_routed.manifest.json",
                mode="student_routed",
                token_counter=tok_resp,
                replay_fraction=0.4,
                stable_keep_rate=0.10,
                routing_seed=42,
            )
            audit = m_routed["internalization_audit"]
            self.assertEqual(audit["r0_0of6_total"], 15)
            self.assertEqual(audit["r0_0of6_now_solved_by_student"], 8)
            tb = audit["teacher_rescued_breakdown"]
            self.assertEqual(tb["teacher_rescued_0of6_total"], 10)
            self.assertEqual(tb["teacher_rescued_now_solved_by_student"], 7)
            self.assertEqual(tb["teacher_rescued_now_boundary_1to4"], 6)
            self.assertEqual(tb["teacher_rescued_now_stable_5to6"], 1)
            self.assertEqual(tb["doubly_unsolved_0of6_total"], 5)
            self.assertEqual(tb["doubly_unsolved_now_cracked_by_student"], 1)
            self.assertEqual(m_routed["dataset_stats"]["teacher_examples"], 0)
            # 11 stable (i=6 and i=20..29) -> 10% keeps 1; boundary = 6 + 1 + 5 = 12 -> 13 fresh student
            self.assertEqual(m_routed["dataset_stats"]["student_examples"], 13)

            m_fixed = build_round2_student_dataset(
                rollout_questions=qs,
                replay_questions=replay,
                r0_student_rollouts=r0_roll,
                r1_student_rollouts=r1_roll,
                output_jsonl=root / "r2_fixed.jsonl",
                manifest_json=root / "r2_fixed.manifest.json",
                mode="baseline_fixed",
                token_counter=tok_resp,
                replay_fraction=0.4,
                routing_seed=42,
            )
            self.assertEqual(m_fixed["dataset_stats"]["student_examples"], 23)
            self.assertEqual(m_fixed["dataset_stats"]["teacher_examples"], 0)

        # Verify dynamic Round-2 equal-GPU-time budget catches faster Arm 1 reroll.
        bp_nom = compute_v2b_equal_time_budget(
            n_r1_v2b=100, n_r2_v2b=100, teacher_probe_seconds=165.038,
            marginal_seconds_per_step=0.778469, fixed_overhead_seconds=36.6065,
            safety_factor=1.05,
        )
        self.assertEqual(bp_nom["n_r1_arm1"], 212)
        self.assertEqual(bp_nom["n_r2_arm1"], 211)
        self.assertFalse(bp_nom["dynamic_reroll_adjustment_applied"])

        bp_dyn = compute_v2b_equal_time_budget(
            n_r1_v2b=100, n_r2_v2b=100, teacher_probe_seconds=165.038,
            marginal_seconds_per_step=0.778469, fixed_overhead_seconds=36.6065,
            safety_factor=1.05,
            v2b_max_total_seconds=910.0,
            arm1_elapsed_before_r2_seconds=690.0,
            r2_safety_buffer_seconds=20.0,
        )
        self.assertTrue(bp_dyn["dynamic_reroll_adjustment_applied"])
        self.assertGreater(bp_dyn["n_r2_arm1"], bp_nom["n_r2_arm1"])
        est_arm1_total = 690.0 + 36.6065 + bp_dyn["n_r2_arm1"] * 0.778469
        self.assertGreaterEqual(est_arm1_total, 910.0 + 20.0 - 1e-6)

    def test_in_memory_two_phase_curriculum_sft_dense_cpu(self):
        from src.models.dense_model import DenseGPT, DenseGPTConfig
        from src.experiment_data import VOCAB_SIZE

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = DenseGPTConfig(
                vocab_size=VOCAB_SIZE, max_seq_len=64, num_layers=1,
                hidden_size=32, intermediate_size=64, num_heads=2,
            )
            torch.manual_seed(7)
            model = DenseGPT(cfg)
            init_ckpt = root / "init.pt"
            torch.save({
                "arch": "dense",
                "stage": "sft",
                "step": 0,
                "model_config": {
                    "vocab_size": cfg.vocab_size, "max_seq_len": cfg.max_seq_len,
                    "num_layers": cfg.num_layers, "hidden_size": cfg.hidden_size,
                    "intermediate_size": cfg.intermediate_size, "num_heads": cfg.num_heads,
                },
                "model": model.state_dict(),
            }, init_ckpt)

            p1 = root / "p1.jsonl"
            p2 = root / "p2.jsonl"
            val = root / "val.jsonl"
            _write_jsonl(p1, [{"prompt": f"p1 q {i}", "response": f"ans {i}"} for i in range(8)])
            _write_jsonl(p2, [{"prompt": f"p2 q {i}", "response": f"short {i}"} for i in range(8)])
            _write_jsonl(val, [{"prompt": f"val q {i}", "response": f"v {i}"} for i in range(4)])

            s1 = train_in_memory_two_phase_sft(
                arch="dense",
                init_from=init_ckpt,
                phase1_data=p1,
                phase2_data=p2,
                valid_data=val,
                output_dir=root / "run1",
                phase1_steps=3,
                phase2_steps=2,
                seq_len=64,
                batch_size=2,
                grad_accum_steps=1,
                lr=1e-3,
                lr_schedule="cosine",
                warmup_steps=1,
                eval_batches=0,
                seed=42,
                device="cpu",
                amp="none",
            )
            self.assertEqual(s1["steps"], 5)
            self.assertEqual(s1["phase1_steps"], 3)
            self.assertEqual(s1["phase2_steps"], 2)
            self.assertGreater(s1["phase1_supervised_tokens"], 0)
            self.assertGreater(s1["phase2_supervised_tokens"], 0)
            self.assertEqual(
                s1["supervised_tokens"],
                s1["phase1_supervised_tokens"] + s1["phase2_supervised_tokens"],
            )
            self.assertIsNotNone(s1["phase1_end_valid_loss"])
            metrics_rows = [
                json.loads(line)
                for line in (root / "run1" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_phases = [r["phase"] for r in metrics_rows if r["split"] == "train"]
            self.assertEqual(train_phases, [1, 1, 1, 2, 2])
            valid_steps = [r["step"] for r in metrics_rows if r["split"] == "valid"]
            self.assertEqual(valid_steps, [0, 3, 5])

            # Deterministic reproducibility with identical seed.
            s2 = train_in_memory_two_phase_sft(
                arch="dense",
                init_from=init_ckpt,
                phase1_data=p1,
                phase2_data=p2,
                valid_data=val,
                output_dir=root / "run2",
                phase1_steps=3,
                phase2_steps=2,
                seq_len=64,
                batch_size=2,
                grad_accum_steps=1,
                lr=1e-3,
                lr_schedule="cosine",
                warmup_steps=1,
                eval_batches=0,
                seed=42,
                device="cpu",
                amp="none",
            )
            self.assertAlmostEqual(s1["valid_loss"], s2["valid_loss"], places=6)

    def test_in_memory_two_phase_curriculum_sft_tiny_hf(self):
        try:
            from tests.test_hf_qwen35 import _HAS_TRANSFORMERS, _create_tiny_qwen35_fixture
        except ImportError:
            from test_hf_qwen35 import _HAS_TRANSFORMERS, _create_tiny_qwen35_fixture
        if not _HAS_TRANSFORMERS:
            self.skipTest("Requires Transformers")
        from src.models.hf_model import is_hf_checkpoint_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = _create_tiny_qwen35_fixture(root / "tiny")
            p1 = root / "p1.jsonl"
            p2 = root / "p2.jsonl"
            val = root / "val.jsonl"
            _write_jsonl(p1, [{"prompt": f"Solve {i}+1", "response": f"{i}+1={i+1}\n#### {i+1}"} for i in range(6)])
            _write_jsonl(p2, [{"prompt": f"Solve {i}+2", "response": f"{i}+2={i+2}\n#### {i+2}"} for i in range(6)])
            _write_jsonl(val, [{"prompt": f"Val {i}+3", "response": f"{i}+3={i+3}\n#### {i+3}"} for i in range(4)])

            summary = train_in_memory_two_phase_sft(
                arch="hf",
                init_from=ckpt,
                phase1_data=p1,
                phase2_data=p2,
                valid_data=val,
                output_dir=root / "hf_run",
                phase1_steps=2,
                phase2_steps=2,
                seq_len=64,
                batch_size=2,
                grad_accum_steps=1,
                lr=1e-4,
                lr_schedule="cosine",
                warmup_steps=1,
                eval_batches=0,
                seed=42,
                device="cpu",
                amp="none",
            )
            self.assertEqual(summary["steps"], 4)
            self.assertEqual(summary["phase1_steps"], 2)
            self.assertEqual(summary["phase2_steps"], 2)
            self.assertTrue(is_hf_checkpoint_dir(Path(summary["checkpoint"])))
            self.assertIsNotNone(summary["phase1_end_valid_loss"])

    def test_e4_v2_analyze_win_win_gates_and_p2_2_confirm_lock_protocol(self):
        from src.contracts import file_sha256

        qs = [
            {
                "id": f"c-{i:02d}",
                "family": "confirm_v2_simple" if i < 10 else "confirm_v2_complex",
                "prompt": f"Confirm Q{i}?",
                "answer": str(i),
            }
            for i in range(20)
        ]

        def _write_eval(out_dir: Path, prefix: str, split_sha: str, ckpt_sha: str, hits: list[int]):
            samples, scores, g_scores = [], [], []
            for q, h in zip(qs, hits, strict=True):
                for s in range(6):
                    samples.append({
                        "id": q["id"], "family": q["family"], "sample": s,
                        "response": "ok" if s < h else "bad",
                        "generated_tokens": 60, "ended": True,
                        "result": "correct" if s < h else "wrong",
                    })
                scores.append({
                    "id": q["id"], "family": q["family"], "correct": h, "samples": 6,
                    "no_eos": 0, "unparseable": 0, "too_long": 0, "wrong": 6 - h,
                    "tokens": 360, "nll_sum": 40.0 - 0.5 * h, "gold_tokens": 50,
                })
                g_scores.append({
                    "id": q["id"], "family": q["family"], "correct": int(h >= 3), "samples": 1,
                })
            sp = out_dir / f"{prefix}.sampled.samples.jsonl"
            _write_jsonl(sp, samples)
            doc = {
                "checkpoint_sha256": ckpt_sha,
                "split_sha256": split_sha,
                "gold_nll": sum(s["nll_sum"] for s in scores) / sum(s["gold_tokens"] for s in scores),
                "sampled": {
                    "samples_file": str(sp.resolve()),
                    "metrics": {
                        "pass@1": sum(hits) / (6.0 * len(qs)),
                        "pass@6": sum(h > 0 for h in hits) / float(len(qs)),
                    },
                    "by_family": {
                        "confirm_v2_simple": {
                            "pass@1": sum(hits[:10]) / 60.0,
                            "pass@6": sum(h > 0 for h in hits[:10]) / 10.0,
                        },
                        "confirm_v2_complex": {
                            "pass@1": sum(hits[10:]) / 60.0,
                            "pass@6": sum(h > 0 for h in hits[10:]) / 10.0,
                        },
                    },
                    "counts": {"correct": sum(hits), "wrong": 6 * len(qs) - sum(hits)},
                    "mean_generated_tokens": 60.0,
                    "scores": scores,
                },
                "greedy": {
                    "metrics": {"pass@1": sum(g["correct"] for g in g_scores) / float(len(qs))},
                    "scores": g_scores,
                },
            }
            (out_dir / f"{prefix}.json").write_text(json.dumps(doc), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev_path = root / "dev_v2.jsonl"
            confirm_path = root / "confirm_v2.jsonl"
            _write_jsonl(dev_path, qs)
            _write_jsonl(confirm_path, qs)
            dev_sha = file_sha256(dev_path)
            confirm_sha = file_sha256(confirm_path)

            # Verify seal fails when writable (0644), succeeds when 0444.
            with self.assertRaises(PermissionError):
                verify_confirm_seal(confirm_path, confirm_sha)
            os.chmod(confirm_path, 0o444)
            try:
                seal = verify_confirm_seal(confirm_path, confirm_sha)
                self.assertTrue(seal["verified"])
                with self.assertRaises(ValueError):
                    verify_confirm_seal(confirm_path, "0" * 64)

                # Test E4-v2 dev_v2 analysis & Win-Win gates.
                v1_dir = root / "v1"
                v2_dir = root / "v2"
                v1_dir.mkdir()
                v2_dir.mkdir()
                s_meta = root / "s.meta.json"
                t3_meta = root / "t3.meta.json"
                t1_meta = root / "t1.meta.json"
                s_meta.write_text(json.dumps({"elapsed_seconds": 265.0}))
                t3_meta.write_text(json.dumps({"elapsed_seconds": 165.0}))
                t1_meta.write_text(json.dumps({"elapsed_seconds": 55.0}))

                _write_eval(v1_dir, "dev_v2_O", dev_sha, "sha_o", [1] * 10 + [0] * 10)
                v1_hits = {
                    "arm1_eqtime": [2] * 10 + [0] * 10,
                    "arm3_eqtime": [3] * 10 + [0] * 10,
                    "arm4":        [2] * 10 + [1] * 10,
                }
                v2_hits = {
                    "e4_v2a":          [4] * 10 + [2] * 10,
                    "e4_v2b":          [5] * 10 + [3] * 10,
                    "arm1_v2b_eqtime": [3] * 10 + [1] * 10,
                }
                for seed in (42, 43, 44):
                    for arm, h in v1_hits.items():
                        _write_eval(v1_dir, f"dev_v2_{arm}_seed{seed}", dev_sha, f"sha_{arm}_{seed}", h)
                        td = v1_dir / "train_logs" / f"{arm}_seed{seed}"
                        td.mkdir(parents=True)
                        el = 270.0 if arm != "arm4" else 69.0
                        st = 263 if arm != "arm4" else 40
                        (td / "summary.json").write_text(json.dumps({
                            "steps": st, "elapsed_seconds": el,
                            "supervised_tokens": st * 1000, "train_token_slots": st * 6144,
                        }))
                    for arm, h in v2_hits.items():
                        _write_eval(v2_dir, f"dev_v2_{arm}_seed{seed}", dev_sha, f"sha_{arm}_{seed}", h)
                    # E4-v2A train log: total = 265 + 55 + 190 = 510 <= 535 (Arm 3 eqtime)
                    td_a = v2_dir / "train_logs" / f"e4_v2a_seed{seed}"
                    td_a.mkdir(parents=True)
                    (td_a / "summary.json").write_text(json.dumps({
                        "steps": 200, "phase1_steps": 110, "phase2_steps": 90,
                        "elapsed_seconds": 190.0, "supervised_tokens": 200000,
                        "train_token_slots": 200 * 6144,
                    }))
                    # E4-v2B & Arm 1-v2B logs: v2B total = 265+165+115+240+115 = 900;
                    # Arm1-v2B total = 265+0+205+235+215 = 920 >= 900.
                    (v2_dir / "rerolls").mkdir(exist_ok=True)
                    for pref, r1_s, rr_s, r2_s, st1, st2 in (
                        ("e4_v2b", 115.0, 240.0, 115.0, 100, 100),
                        ("arm1_v2b", 205.0, 235.0, 215.0, 212, 225),
                    ):
                        for rn, el, st in (("r1", r1_s, st1), ("r2", r2_s, st2)):
                            td = v2_dir / "train_logs" / f"{pref}_{rn}_seed{seed}"
                            td.mkdir(parents=True)
                            (td / "summary.json").write_text(json.dumps({
                                "steps": st, "elapsed_seconds": el,
                                "supervised_tokens": st * 1000, "train_token_slots": st * 6144,
                            }))
                        (v2_dir / "rerolls" / f"{pref}_r1_seed{seed}.meta.json").write_text(
                            json.dumps({"elapsed_seconds": rr_s})
                        )

                v2_ana = analyze_e4_v2_experiment(
                    dev_v2_path=dev_path,
                    e4_v1_results_dir=v1_dir,
                    v2_results_dir=v2_dir,
                    student_probe_meta_path=s_meta,
                    teacher_k3_probe_meta_path=t3_meta,
                    teacher_k1_probe_meta_path=t1_meta,
                    seeds=(42, 43, 44),
                    draws=200,
                )
                self.assertEqual(v2_ana["win_win_gates"]["verdict"], "BOTH_V2A_AND_V2B_PASS_WIN_WIN")
                self.assertTrue(v2_ana["win_win_gates"]["e4_v2a_win_win_passed"])
                self.assertTrue(v2_ana["win_win_gates"]["e4_v2b_win_win_passed"])
                self.assertTrue(v2_ana["cost_ledger"]["equal_gpu_time_fairness_audit"]["v2a_le_arm3_eqtime_all_seeds"])
                self.assertTrue(v2_ana["cost_ledger"]["equal_gpu_time_fairness_audit"]["arm1_v2b_ge_v2b_all_seeds"])
                self.assertTrue(all(v["all_identities_verified"] for v in v2_ana["e1_decompositions_mean"].values()))

                # Test P2-2 final_lock.json creation, tamper detection, single-shot guard & confirm analysis.
                ckpt_dir = root / "ckpts"
                ckpt_dir.mkdir()
                entries = []
                ckpt_hashes = {}
                for arm, seed_list in (
                    ("S", [None]), ("O", [None]), ("teacher_4b", [None]),
                    ("arm1_eqtime", [42, 43, 44]), ("e4_v2a", [42, 43, 44]),
                    ("e4_v2b", [42, 43, 44]), ("arm1_v2b_eqtime", [42, 43, 44]),
                ):
                    for s in seed_list:
                        tag = f"{arm}_seed{s}" if s is not None else arm
                        p = ckpt_dir / f"{tag}.pt"
                        p.write_text(f"weights-{tag}", encoding="utf-8")
                        ckpt_hashes[tag] = file_sha256(p)
                        entries.append({"arm": arm, "seed": s, "role": "test", "checkpoint": str(p)})

                lock_dir = root / "p2_2"
                info = create_final_lock(
                    confirm_v2_path=confirm_path,
                    expected_confirm_sha256=confirm_sha,
                    entries=entries,
                    output_dir=lock_dir,
                    decode_protocol={"eval_samples": 6, "seed": 10042, "rollout_batch_size": 150},
                    primary_hypothesis={
                        "candidate_arm": "e4_v2b",
                        "baseline_arm": "arm1_v2b_eqtime",
                        "contrast_name": "e4_v2b_vs_arm1_v2b_eqtime",
                        "min_pass1_gain": 0.010,
                        "max_pass_k_regression": 0.010,
                    },
                    dev_v2_summary_path=v2_dir / "e4_v2_analysis_summary.json",
                    make_readonly=True,
                )
                lock_path = Path(info["lock_path"])
                self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o444)
                verified_lock = verify_final_lock(lock_path)
                self.assertEqual(verified_lock["num_locked_checkpoints"], len(entries))

                # Cannot overwrite an existing lock file.
                with self.assertRaises(FileExistsError):
                    create_final_lock(
                        confirm_v2_path=confirm_path,
                        expected_confirm_sha256=confirm_sha,
                        entries=entries,
                        output_dir=lock_dir,
                        decode_protocol={"eval_samples": 6},
                        primary_hypothesis={},
                    )

                # Write synthetic confirm_v2 eval files matching exact locked checkpoint SHA-256.
                hits_map = {
                    "S": [1] * 10 + [0] * 10,
                    "O": [2] * 10 + [0] * 10,
                    "teacher_4b": [6] * 10 + [5] * 10,
                    "arm1_eqtime": [3] * 10 + [0] * 10,
                    "arm1_v2b_eqtime": [3] * 10 + [1] * 10,
                    "e4_v2a": [4] * 10 + [2] * 10,
                    "e4_v2b": [5] * 10 + [3] * 10,
                }
                for e in verified_lock["entries"]:
                    _write_eval(
                        lock_dir,
                        f"confirm_v2_{e['tag']}",
                        confirm_sha,
                        e["checkpoint_sha256"],
                        hits_map[e["arm"]],
                    )

                conf_sum = analyze_confirm_results(lock_path=lock_path, results_dir=lock_dir, draws=200)
                self.assertTrue(conf_sum["primary_hypothesis_result"]["confirmed_strict_gate"])
                self.assertTrue(all(v["all_identities_verified"] for v in conf_sum["e1_decompositions_mean"].values()))
                self.assertAlmostEqual(conf_sum["leaderboard"]["teacher_4b"]["mean_pass1"], 110.0 / 120.0)

                # Single-shot guard refuses re-running after summary exists.
                with self.assertRaises(FileExistsError):
                    run_locked_confirm_eval(lock_path=lock_path, results_dir=lock_dir)

                # Tamper detection on final_lock.json.
                os.chmod(lock_path, 0o644)
                os.chmod(lock_dir / "final_lock.sha256", 0o644)
                lock_path.write_text(lock_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "tampered"):
                    verify_final_lock(lock_path)
            finally:
                os.chmod(confirm_path, 0o644)
                for p in (root / "p2_2" / "final_lock.json", root / "p2_2" / "final_lock.sha256"):
                    if p.exists():
                        os.chmod(p, 0o644)


if __name__ == "__main__":
    unittest.main()
