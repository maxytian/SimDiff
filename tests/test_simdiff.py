"""Unit and CLI tests for SimDiff Trace v1 validation, 3-channel diagnostics, and stats."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from simdiff.cli import _write_synthetic_demo_trace, main
from simdiff.diagnostics import (
    MultiscalePatchExtractor,
    compare_traces,
    compute_sim_real_correlation,
    wilson_ci_95,
)
from simdiff.schema import SIMDIFF_TRACE_SCHEMA_V1, inspect_trace, load_and_validate_trace


def test_schema_validation_and_delay_slip_attribution(tmp_path: Path) -> None:
    """Verify SimDiff isolates +66.7ms lag (cand behind ref), positive patch sign, and slip."""
    ref_dir = _write_synthetic_demo_trace(
        tmp_path / "ref_sim",
        run_id="ref_sim",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    cand_dir = _write_synthetic_demo_trace(
        tmp_path / "cand_real",
        run_id="cand_real",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=2,  # 2 ticks @ 30 Hz = +66.67 ms (cand lags ref)
        slip_drop=True,
    )

    insp = inspect_trace(ref_dir)
    assert insp.valid is True
    assert insp.num_steps == 90
    assert insp.success is True

    rep = compare_traces(ref_dir, cand_dir)
    assert not rep.outcome_match
    # Strict sign & accuracy assertion: cand lags ref => positive relative_delay_ms near +66.67 ms
    assert abs(rep.temporal.relative_delay_ms - 66.67) < 2.0
    assert rep.dynamics.contact_slip_mismatch is True
    assert "control_latency_mismatch" in rep.attributed_causes
    assert "contact_friction_or_grasp_slip_mismatch" in rep.attributed_causes

    # Patch recommendation must tell simulator ('mujoco') to INCREASE delay (+...)
    delay_recs = [r for r in rep.recommended_patches if "control_delay_ms" in r]
    assert len(delay_recs) == 1
    assert "'mujoco' by +" in delay_recs[0]


def test_latency_sign_reversed_and_sim2sim(tmp_path: Path) -> None:
    """Verify patch direction stays physically consistent when ref=real/cand=sim or sim2sim."""
    real_ref = _write_synthetic_demo_trace(
        tmp_path / "real_ref",
        run_id="real_ref",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=2,
        slip_drop=False,
    )
    sim_cand = _write_synthetic_demo_trace(
        tmp_path / "sim_cand",
        run_id="sim_cand",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )

    # cand (sim) leads ref (real) => relative_delay_ms < 0, yet sim still needs +delay
    rep_rev = compare_traces(real_ref, sim_cand)
    assert abs(rep_rev.temporal.relative_delay_ms - (-66.67)) < 2.0
    delay_recs = [r for r in rep_rev.recommended_patches if "control_delay_ms" in r]
    assert len(delay_recs) == 1
    assert "'mujoco' by +" in delay_recs[0]

    # Sim2Sim: isaac_lab lags mujoco by +66.7 ms
    sim_isaac = _write_synthetic_demo_trace(
        tmp_path / "sim_isaac",
        run_id="sim_isaac",
        source_type="sim",
        engine="isaac_lab",
        delay_steps=2,
        slip_drop=False,
    )
    rep_s2s = compare_traces(sim_cand, sim_isaac)
    assert abs(rep_s2s.temporal.relative_delay_ms - 66.67) < 2.0
    s2s_recs = [r for r in rep_s2s.recommended_patches if "control_delay_ms" in r]
    assert len(s2s_recs) == 1
    assert "'mujoco' by +" in s2s_recs[0] and "'isaac_lab' by -" in s2s_recs[0]


def test_corrupt_meta_is_rejected(tmp_path: Path) -> None:
    trace_dir = _write_synthetic_demo_trace(
        tmp_path / "bad_meta",
        run_id="bad_meta",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    meta_file = trace_dir / "meta.json"
    bad = json.loads(meta_file.read_text(encoding="utf-8"))
    bad["schema_version"] = "wrong.version"
    meta_file.write_text(json.dumps(bad), encoding="utf-8")

    with pytest.raises((ValueError, KeyError)):
        load_and_validate_trace(trace_dir)


def test_wilson_ci_and_sim_real_correlation() -> None:
    lo, hi = wilson_ci_95(30, 30)
    assert 0.88 <= lo < 1.0
    assert hi == 1.0

    corr = compute_sim_real_correlation(
        [0.15, 0.35, 0.55, 0.75, 0.90],
        [0.10, 0.30, 0.50, 0.73, 0.87],
    )
    assert corr["pearson_r"] > 0.99
    assert corr["spearman_rho"] == 1.0


def test_spearman_tie_average_ranks() -> None:
    """Verify Spearman uses standard average ranks, is tie-permutation invariant, and handles constants."""
    # Exact ties in both arrays => perfect rank correlation
    corr_perfect = compute_sim_real_correlation(
        [0.2, 0.5, 0.5, 0.8],
        [0.1, 0.4, 0.4, 0.9],
    )
    assert corr_perfect["spearman_rho"] == 1.0

    # Ties in sim, distinct in real: ranks [1, 2.5, 2.5, 4] vs [1, 3, 2, 4] => rho = 4.5 / sqrt(22.5)
    expected_rho = round(4.5 / math.sqrt(22.5), 4)
    corr_a = compute_sim_real_correlation([0.2, 0.5, 0.5, 0.8], [0.1, 0.6, 0.3, 0.9])
    corr_b = compute_sim_real_correlation([0.2, 0.5, 0.5, 0.8], [0.1, 0.3, 0.6, 0.9])
    assert corr_a["spearman_rho"] == expected_rho
    assert corr_b["spearman_rho"] == expected_rho

    # Constant sequence has zero variance => 0.0 (not spurious tie-break rank correlation)
    corr_const = compute_sim_real_correlation([0.5, 0.5, 0.5, 0.5], [0.1, 0.2, 0.3, 0.4])
    assert corr_const["pearson_r"] == 0.0
    assert corr_const["spearman_rho"] == 0.0


def _write_trace_with_custom_frames(
    trace_dir: Path,
    run_id: str,
    n_steps: int,
    hz: float,
    frames_rgb: list[np.ndarray],
) -> Path:
    cv2 = pytest.importorskip("cv2")
    trace_dir.mkdir(parents=True, exist_ok=True)
    ts = np.arange(n_steps, dtype=np.float64) / hz
    zeros6 = np.zeros((n_steps, 6), dtype=np.float32)
    ee = np.zeros((n_steps, 7), dtype=np.float32)
    ee[:, 3] = 1.0

    schema = pa.schema(
        [
            pa.field("step_idx", pa.int32(), nullable=False),
            pa.field("timestamp_s", pa.float64(), nullable=False),
            pa.field("q_cmd", pa.list_(pa.float32(), 6), nullable=False),
            pa.field("q_obs", pa.list_(pa.float32(), 6), nullable=False),
            pa.field("qd_obs", pa.list_(pa.float32(), 6), nullable=False),
            pa.field("ee_pose", pa.list_(pa.float32(), 7), nullable=False),
            pa.field("gripper_cmd", pa.float32(), nullable=False),
            pa.field("gripper_obs", pa.float32(), nullable=False),
            pa.field("contact_force_n", pa.float32(), nullable=False),
            pa.field("shadow_blocked", pa.bool_(), nullable=False),
            pa.field("obj_pose_gt", pa.list_(pa.float32(), 7), nullable=True),
        ]
    )
    table = pa.Table.from_pydict(
        {
            "step_idx": list(range(n_steps)),
            "timestamp_s": ts.tolist(),
            "q_cmd": zeros6.tolist(),
            "q_obs": zeros6.tolist(),
            "qd_obs": zeros6.tolist(),
            "ee_pose": ee.tolist(),
            "gripper_cmd": [0.5] * n_steps,
            "gripper_obs": [0.5] * n_steps,
            "contact_force_n": [0.0] * n_steps,
            "shadow_blocked": [False] * n_steps,
            "obj_pose_gt": [None] * n_steps,
        },
        schema=schema,
    )
    pq.write_table(table, str(trace_dir / "telemetry.parquet"))

    h, w, _ = frames_rgb[0].shape
    writer = cv2.VideoWriter(str(trace_dir / "rgb.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), hz, (w, h))
    for rgb in frames_rgb:
        writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    writer.release()

    meta = {
        "schema_version": SIMDIFF_TRACE_SCHEMA_V1,
        "run_id": run_id,
        "source_type": "sim",
        "engine": "mujoco",
        "robot_id": "seeed_b601_rs",
        "task_id": "visual_alignment_test",
        "control_hz": hz,
        "policy_id": "test",
        "success": True,
        "failure_tag": None,
        "camera_extrinsics_4x4": np.eye(4).tolist(),
        "physics_params_hash": "sha256:visual_align_test",
    }
    (trace_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return trace_dir


def test_visual_frames_time_aligned_for_unequal_durations(tmp_path: Path) -> None:
    """Cand is 2x longer than ref with bright tail after t_end; overlap [0, 2s] must match."""
    hz = 10.0
    n_ref = 20  # [0.0, 1.9] s
    n_cand = 40  # [0.0, 3.9] s

    shared_frames: list[np.ndarray] = []
    for k in range(n_ref):
        frame = np.full((64, 64, 3), 20, dtype=np.uint8)
        frame[:, :32, 0] = 40 + k * 4
        frame[:, 32:, 2] = 180 - k * 3
        shared_frames.append(frame)

    # Second half of cand (beyond ref t_end) has a totally different inverted scene
    tail_frames = [np.full((64, 64, 3), 245, dtype=np.uint8) for _ in range(n_cand - n_ref)]
    for f in tail_frames:
        f[:32, :, 1] = 20

    ref_dir = _write_trace_with_custom_frames(tmp_path / "short_ref", "short_ref", n_ref, hz, shared_frames)
    cand_dir = _write_trace_with_custom_frames(
        tmp_path / "long_cand",
        "long_cand",
        n_cand,
        hz,
        shared_frames + tail_frames,
    )

    rep = compare_traces(ref_dir, cand_dir, feature_extractor=MultiscalePatchExtractor())
    assert rep.visual.evaluated_frames == 12
    assert rep.visual.mean_patch_cosine_dist < 0.01
    assert "visual_domain_shift" not in rep.attributed_causes


def test_cli_demo_inspect_and_compare(tmp_path: Path) -> None:
    runner = CliRunner()
    res_demo = runner.invoke(main, ["demo", "--work-dir", str(tmp_path / "demo_out")])
    assert res_demo.exit_code == 0, res_demo.output
    assert (tmp_path / "demo_out" / "simdiff_demo_report.html").is_file()

    res_insp = runner.invoke(main, ["inspect", str(tmp_path / "demo_out" / "sim_nominal")])
    assert res_insp.exit_code == 0, res_insp.output

    out_json = tmp_path / "cmp.json"
    out_html = tmp_path / "cmp.html"
    res_cmp = runner.invoke(
        main,
        [
            "compare",
            str(tmp_path / "demo_out" / "sim_nominal"),
            str(tmp_path / "demo_out" / "real_rollout_slip"),
            "--out-json",
            str(out_json),
            "--out-html",
            str(out_html),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert out_json.is_file() and out_html.is_file()
