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
            "sys.modules['transformers'] = None\n"
            "sys.modules['safetensors'] = None\n"
            "import src.models.qwen35_ridge\n"
            "import scripts.exp_e.prepare\n"
            "import scripts.exp_e.eval_suite\n"
            "import scripts.exp_e.ridge_screen\n"
            "import scripts.exp_e.e2_crossover\n"
            "import scripts.exp_e.e3_prefix_probe\n"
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


if __name__ == "__main__":
    unittest.main()
