"""Deterministic offline tests for batch Cross-Engine Sim2Sim and benchmark reports."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from simdiff.batch import (
    AblationGroupEntry,
    CheckpointEvalEntry,
    EvalBenchmarkInput,
    build_eval_benchmark_report,
    compare_trace_batches,
    discover_trace_pairs,
    render_batch_comparison_html,
    render_eval_benchmark_html,
)
from simdiff.cli import _write_synthetic_demo_trace, main


def test_cross_engine_sim2sim_batch_directory_matching(tmp_path: Path) -> None:
    """Verify MuJoCo vs Isaac Lab batch pairing, Wilson CIs, confusion matrix, and worst-case triage."""
    mj_root = tmp_path / "mujoco_batch"
    il_root = tmp_path / "isaac_lab_batch"

    configs = [
        ("ep_000", 0, False),
        ("ep_001", 0, False),
        ("ep_002", 1, False),  # +33.3 ms lag, both succeed
        ("ep_003", 2, True),   # +66.7 ms lag + contact slip divergence
    ]
    for name, delay_steps, slip_drop in configs:
        _write_synthetic_demo_trace(
            mj_root / name,
            run_id=f"mj_{name}",
            source_type="sim",
            engine="mujoco",
            delay_steps=0,
            slip_drop=False,
        )
        _write_synthetic_demo_trace(
            il_root / name,
            run_id=f"il_{name}",
            source_type="sim",
            engine="isaac_lab",
            delay_steps=delay_steps,
            slip_drop=slip_drop,
        )

    # Extra unmatched trace in ref directory must be reported cleanly without crashing
    _write_synthetic_demo_trace(
        mj_root / "ep_extra_unmatched",
        run_id="mj_extra",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )

    rep = compare_trace_batches(mj_root, il_root, top_k_worst=2)
    assert rep.comparison_kind == "sim2sim"
    assert rep.pairing_mode == "name"
    assert rep.ref_engine == "mujoco"
    assert rep.cand_engine == "isaac_lab"
    assert rep.num_pairs == 4
    assert rep.unmatched_ref == ["ep_extra_unmatched"]
    assert rep.unmatched_cand == []
    assert rep.ref_successes == 4
    assert rep.cand_successes == 3
    assert rep.outcome_agreements == 3
    assert rep.outcome_agreement_rate == 0.75
    assert rep.confusion_matrix == {
        "both_success": 3,
        "ref_only_success": 1,
        "cand_only_success": 0,
        "both_fail": 0,
    }
    assert 0.0 < rep.cand_wilson_ci_95[0] < rep.cand_success_rate < rep.cand_wilson_ci_95[1] <= 1.0
    assert rep.contact_slip_mismatch_count == 1
    assert rep.ee_pos_rmse_mm.max >= rep.ee_pos_rmse_mm.p95 >= rep.ee_pos_rmse_mm.median
    assert len(rep.worst_cases) == 2
    assert rep.worst_cases[0].pair_id == "ep_003"
    assert rep.worst_cases[0].replay_cmd.startswith("simdiff replay ")

    html_doc = render_batch_comparison_html(rep)
    assert "<svg" in html_doc
    assert "SIM2SIM" in html_doc
    assert "mujoco" in html_doc and "isaac_lab" in html_doc
    assert "ep_003" in html_doc


def test_batch_sorted_order_pairing_and_mismatch_error(tmp_path: Path) -> None:
    """Verify auto fallback to sorted_order when counts match, and clear error on count mismatch."""
    ref_root = tmp_path / "ref_runs"
    cand_root = tmp_path / "cand_runs"
    for i in range(2):
        _write_synthetic_demo_trace(
            ref_root / f"mj_ep_{i}",
            run_id=f"mj_{i}",
            source_type="sim",
            engine="mujoco",
            delay_steps=0,
            slip_drop=False,
        )
        _write_synthetic_demo_trace(
            cand_root / f"il_ep_{i}",
            run_id=f"il_{i}",
            source_type="sim",
            engine="isaac_lab",
            delay_steps=i,
            slip_drop=False,
        )

    pairs, mode, un_r, un_c = discover_trace_pairs(ref_root, cand_root, match_by="auto")
    assert mode == "sorted_order"
    assert len(pairs) == 2 and not un_r and not un_c

    # Adding a third trace to cand without matching names must fail cleanly
    _write_synthetic_demo_trace(
        cand_root / "il_ep_2",
        run_id="il_2",
        source_type="sim",
        engine="isaac_lab",
        delay_steps=0,
        slip_drop=False,
    )
    with pytest.raises(ValueError, match="Cannot pair by sorted order"):
        discover_trace_pairs(ref_root, cand_root, match_by="auto")


def test_batch_manifest_with_splits_and_cli(tmp_path: Path) -> None:
    """Verify manifest pairing with In-Dist/OOD splits and compare-batch CLI end-to-end."""
    entries = []
    for idx, (split, delay, slip) in enumerate(
        [("in_dist", 0, False), ("in_dist", 1, False), ("ood", 2, True)]
    ):
        rdir = _write_synthetic_demo_trace(
            tmp_path / f"sim_{idx}",
            run_id=f"sim_{idx}",
            source_type="sim",
            engine="mujoco",
            delay_steps=0,
            slip_drop=False,
        )
        cdir = _write_synthetic_demo_trace(
            tmp_path / f"real_{idx}",
            run_id=f"real_{idx}",
            source_type="real",
            engine="b601_rs_hardware",
            delay_steps=delay,
            slip_drop=slip,
        )
        entries.append(
            {
                "pair_id": f"{split}_{idx}",
                "ref": str(rdir.relative_to(tmp_path)),
                "cand": str(cdir.relative_to(tmp_path)),
                "split": split,
            }
        )

    manifest_path = tmp_path / "pairs_manifest.json"
    manifest_path.write_text(json.dumps({"pairs": entries}, indent=2), encoding="utf-8")

    runner = CliRunner()
    out_json = tmp_path / "batch.json"
    out_html = tmp_path / "batch.html"
    res = runner.invoke(
        main,
        [
            "compare-batch",
            "--manifest",
            str(manifest_path),
            "--batch-name",
            "B601-RS Sim2Real Sweep",
            "--out-json",
            str(out_json),
            "--out-html",
            str(out_html),
        ],
    )
    assert res.exit_code == 0, res.output
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["comparison_kind"] == "sim2real"
    assert data["pairing_mode"] == "manifest"
    assert set(data["split_summaries"].keys()) == {"in_dist", "ood"}
    assert data["split_summaries"]["in_dist"]["outcome_agreement_rate"] == 1.0
    assert data["split_summaries"]["ood"]["outcome_agreement_rate"] == 0.0
    html_text = out_html.read_text(encoding="utf-8")
    assert "B601-RS Sim2Real Sweep" in html_text and "SIM2REAL" in html_text

    # Invalid argument combinations rejected cleanly
    res_bad = runner.invoke(main, ["compare-batch"])
    assert res_bad.exit_code != 0
    res_both = runner.invoke(
        main,
        ["compare-batch", str(tmp_path), str(tmp_path), "--manifest", str(manifest_path)],
    )
    assert res_both.exit_code != 0


def test_eval_benchmark_correlation_ablation_and_cli(tmp_path: Path) -> None:
    """Verify Wilson 95% CI ablation, Pearson r / Spearman rho correlation, and eval-report CLI."""
    spec = EvalBenchmarkInput(
        title="B601-RS 5-Checkpoint Correlation & 3x30 Ablation",
        task_id="tabletop_mug_pick_place",
        sim_engine="isaac_lab",
        real_engine="b601_rs_hardware",
        checkpoints=[
            CheckpointEvalEntry(
                checkpoint_id="ckpt_10k", sim_successes=10, sim_trials=50, real_successes=2, real_trials=15
            ),
            CheckpointEvalEntry(
                checkpoint_id="ckpt_20k", sim_successes=20, sim_trials=50, real_successes=5, real_trials=15
            ),
            CheckpointEvalEntry(
                checkpoint_id="ckpt_30k", sim_successes=30, sim_trials=50, real_successes=8, real_trials=15
            ),
            CheckpointEvalEntry(
                checkpoint_id="ckpt_40k", sim_successes=39, sim_trials=50, real_successes=11, real_trials=15
            ),
            CheckpointEvalEntry(
                checkpoint_id="ckpt_50k", sim_successes=45, sim_trials=50, real_successes=13, real_trials=15
            ),
        ],
        ablation_groups=[
            AblationGroupEntry(
                policy_name="Baseline A-10",
                training_source="10 real demos",
                in_dist_successes=8,
                in_dist_trials=15,
                ood_successes=2,
                ood_trials=15,
                shadow_block_count=4,
                dominant_failure_cause="ood_pose_miss",
            ),
            AblationGroupEntry(
                policy_name="Policy B",
                training_source="10 real + 1000 default sim",
                in_dist_successes=11,
                in_dist_trials=15,
                ood_successes=6,
                ood_trials=15,
                shadow_block_count=2,
                dominant_failure_cause="grasp_slip",
            ),
            AblationGroupEntry(
                policy_name="Policy D (SysID+SAEP)",
                training_source="10 real + 1000 SysID/SAEP+DR sim",
                in_dist_successes=14,
                in_dist_trials=15,
                ood_successes=12,
                ood_trials=15,
                shadow_block_count=0,
                dominant_failure_cause="none",
            ),
        ],
    )

    rep = build_eval_benchmark_report(spec)
    assert rep.num_checkpoints == 5
    assert rep.pearson_r is not None and rep.pearson_r > 0.99
    assert rep.spearman_rho == 1.0
    assert rep.fit_slope is not None and rep.fit_slope > 0.8
    assert rep.ablation_groups[0].delta_vs_baseline_pp == 0.0
    assert rep.ablation_groups[2].total_successes == 26
    assert rep.ablation_groups[2].delta_vs_baseline_pp > 50.0

    html_doc = render_eval_benchmark_html(rep)
    assert "<svg" in html_doc
    assert "ckpt_50k" in html_doc
    assert "Policy D (SysID+SAEP)" in html_doc

    # CLI end-to-end
    in_file = tmp_path / "eval_input.json"
    in_file.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    out_json = tmp_path / "eval_out.json"
    out_html = tmp_path / "eval_out.html"
    runner = CliRunner()
    res = runner.invoke(
        main,
        ["eval-report", str(in_file), "--out-json", str(out_json), "--out-html", str(out_html)],
    )
    assert res.exit_code == 0, res.output
    assert out_json.is_file() and out_html.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["spearman_rho"] == 1.0

    # Guard invalid successes > trials
    bad_file = tmp_path / "bad_eval.json"
    bad_file.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "checkpoint_id": "bad",
                        "sim_successes": 12,
                        "sim_trials": 10,
                        "real_successes": 1,
                        "real_trials": 5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_bad = runner.invoke(main, ["eval-report", str(bad_file)])
    assert res_bad.exit_code != 0
