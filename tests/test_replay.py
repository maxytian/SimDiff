"""Deterministic offline tests for pure-NumPy FK, Ghost-Arm replay scene, and Rerun CLI."""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from click.testing import CliRunner

from simdiff.cli import _write_synthetic_demo_trace, main
from simdiff.kinematics import (
    SEEED_B601_RS_CHAIN,
    get_kinematic_chain,
    gripper_jaw_polyline_from_ee_pose,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
)
from simdiff.replay import (
    _make_ghost_blend_frame,
    _render_heatmap_rgb,
    build_replay_scene,
    export_rerun_replay,
)
from simdiff.schema import SIMDIFF_TRACE_SCHEMA_V1


def test_b601_rs_fk_geometry_and_quaternion_roundtrip() -> None:
    """Verify pure-NumPy FK link geometry, rotation orthogonality, and registry fallback."""
    test_quats = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.70710678, -0.70710678, 0.0, 0.0]),
        np.array([0.5, 0.5, -0.5, 0.5]),
        np.array([0.36, -0.48, 0.64, 0.48]),
    ]
    for q in test_quats:
        q_norm = q / np.linalg.norm(q)
        rot = quat_wxyz_to_rotmat(q_norm)
        assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-10)
        assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-10)
        q_back = rotmat_to_quat_wxyz(rot)
        assert abs(float(np.dot(q_norm, q_back))) > 1.0 - 1e-10

    assert get_kinematic_chain("seeed_b601_rs") is SEEED_B601_RS_CHAIN
    assert get_kinematic_chain("B601-RS") is SEEED_B601_RS_CHAIN
    assert get_kinematic_chain("unknown_arm_v9") is None

    q_traj = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.12, 1.05, 1.15, -0.35, 0.10, -0.25],
            [-0.20, 1.45, 0.90, 0.40, -0.05, 0.50],
        ],
        dtype=np.float64,
    )
    pos, rots = SEEED_B601_RS_CHAIN.forward_kinematics_batch(q_traj)
    assert pos.shape == (3, 8, 3)
    assert rots.shape == (3, 8, 3, 3)
    assert np.allclose(pos[:, 0, :], 0.0)

    # Rigid link distances remain invariant under arbitrary joint motion
    d_link2_link3 = np.linalg.norm(pos[:, 3, :] - pos[:, 2, :], axis=1)
    d_link6_tcp = np.linalg.norm(pos[:, 7, :] - pos[:, 6, :], axis=1)
    assert np.allclose(d_link2_link3, 0.236, atol=1e-6)
    assert np.allclose(d_link6_tcp, 0.16621, atol=1e-6)

    # Parallel-jaw polyline opens monotonically with gripper_obs
    ee_pose = np.array([0.35, 0.0, 0.22, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    jaw_closed = gripper_jaw_polyline_from_ee_pose(ee_pose, 0.0)
    jaw_open = gripper_jaw_polyline_from_ee_pose(ee_pose, 1.0)
    assert jaw_closed.shape == (4, 3)
    width_closed = float(np.linalg.norm(jaw_closed[3] - jaw_closed[0]))
    width_open = float(np.linalg.norm(jaw_open[3] - jaw_open[0]))
    assert width_open > width_closed + 0.09


def test_replay_scene_alignment_delay_compensation_and_events(tmp_path: Path) -> None:
    """Verify scene alignment, divergence/slip events, and latency compensation residual."""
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
        delay_steps=2,  # +66.67 ms @ 30 Hz
        slip_drop=True,
    )

    scene_raw = build_replay_scene(ref_dir, cand_dir, divergence_thresh_mm=15.0)
    assert scene_raw.kinematic_chain is SEEED_B601_RS_CHAIN
    assert scene_raw.ref_link_positions is not None
    assert scene_raw.cand_link_positions is not None
    assert scene_raw.ref_link_positions.shape == (len(scene_raw.t_grid), 8, 3)
    assert scene_raw.ref_gripper_jaws.shape == (len(scene_raw.t_grid), 4, 3)
    assert scene_raw.cand_time_shift_s == 0.0
    assert scene_raw.slip_onset_time_s is not None
    assert any(ev.kind == "contact_slip" for ev in scene_raw.events)
    assert any(ev.kind == "outcome" for ev in scene_raw.events)

    raw_ee_rmse = float(np.sqrt(np.mean(scene_raw.ee_pos_err_mm**2)))
    raw_q_rmse = float(np.sqrt(np.mean(scene_raw.joint_err_rad**2)))
    assert raw_ee_rmse > 5.0
    assert raw_q_rmse > 0.01

    scene_aligned = build_replay_scene(
        ref_dir,
        cand_dir,
        divergence_thresh_mm=15.0,
        compensate_delay=True,
    )
    assert abs(scene_aligned.cand_time_shift_s * 1000.0 - 66.67) < 2.0
    aligned_ee_rmse = float(np.sqrt(np.mean(scene_aligned.ee_pos_err_mm**2)))
    aligned_q_rmse = float(np.sqrt(np.mean(scene_aligned.joint_err_rad**2)))
    # Compensating the +66.7ms lag collapses kinematic error while slip mismatch remains visible.
    assert aligned_ee_rmse < 0.25 * raw_ee_rmse
    assert aligned_q_rmse < 0.15 * raw_q_rmse
    assert scene_aligned.slip_onset_time_s is not None


def _write_sensorless_unknown_robot_trace(
    trace_dir: Path,
    *,
    run_id: str,
    shadow_blocked_from: int | None,
    ee_x_offset: float = 0.0,
) -> Path:
    trace_dir.mkdir(parents=True, exist_ok=True)
    n_steps = 30
    hz = 30.0
    ts = np.arange(n_steps, dtype=np.float64) / hz
    zeros6 = np.zeros((n_steps, 6), dtype=np.float32)
    ee = np.zeros((n_steps, 7), dtype=np.float32)
    ee[:, 0] = 0.30 + ee_x_offset
    ee[:, 2] = 0.20
    ee[:, 3] = 1.0
    sb = [shadow_blocked_from is not None and k >= shadow_blocked_from for k in range(n_steps)]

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
            "contact_force_n": [float("nan")] * n_steps,
            "shadow_blocked": sb,
            "obj_pose_gt": [None] * n_steps,
        },
        schema=schema,
    )
    pq.write_table(table, str(trace_dir / "telemetry.parquet"))
    # Minimal stub MP4 (undecodable) to verify graceful video-free handling
    (trace_dir / "rgb.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42")
    meta = {
        "schema_version": SIMDIFF_TRACE_SCHEMA_V1,
        "run_id": run_id,
        "source_type": "real",
        "engine": "custom_arm_hw",
        "robot_id": "custom_unknown_arm_v1",
        "task_id": "sensorless_fallback_test",
        "control_hz": hz,
        "policy_id": "test_policy",
        "success": True,
        "failure_tag": None,
        "camera_extrinsics_4x4": np.eye(4).tolist(),
        "physics_params_hash": "real_hardware",
    }
    (trace_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return trace_dir


def test_replay_scene_unknown_robot_sensorless_nan_and_shadow_block(tmp_path: Path) -> None:
    """Verify graceful TCP fallback, NaN contact forces, null obj_pose_gt, and shadow_blocked."""
    ref_dir = _write_sensorless_unknown_robot_trace(
        tmp_path / "ref_unknown",
        run_id="ref_unknown",
        shadow_blocked_from=None,
        ee_x_offset=0.0,
    )
    cand_dir = _write_sensorless_unknown_robot_trace(
        tmp_path / "cand_unknown",
        run_id="cand_unknown",
        shadow_blocked_from=12,
        ee_x_offset=0.025,  # 25 mm divergence
    )

    scene = build_replay_scene(ref_dir, cand_dir, divergence_thresh_mm=15.0)
    assert scene.kinematic_chain is None
    assert scene.ref_link_positions is None
    assert scene.cand_link_positions is None
    assert np.all(np.isfinite(scene.ref_gripper_jaws))
    assert np.all(np.isnan(scene.ref_contact_force_n))
    assert np.all(np.isnan(scene.cand_contact_force_n))
    assert scene.obj_pos_err_mm is None
    assert scene.first_divergence_time_s == 0.0
    sb_events = [ev for ev in scene.events if ev.kind == "shadow_blocked"]
    assert len(sb_events) == 1
    assert abs(sb_events[0].time_s - (12.0 / 30.0)) < 1e-3

    # Verify visual overlay & heatmap pure-NumPy helpers
    img_a = np.full((32, 48, 3), 60, dtype=np.uint8)
    img_b = np.full((64, 64, 3), 180, dtype=np.uint8)
    blended = _make_ghost_blend_frame(img_a, img_b)
    assert blended.shape == img_a.shape and blended.dtype == np.uint8
    hm_rgb = _render_heatmap_rgb([[0.05] * 8 for _ in range(8)], tile_px=8)
    assert hm_rgb.shape == (64, 64, 3) and hm_rgb.dtype == np.uint8


def test_missing_rerun_raises_clean_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify core scene building stays rerun-free and CLI emits actionable [viz] hint."""
    ref_dir = _write_synthetic_demo_trace(
        tmp_path / "ref",
        run_id="ref",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    cand_dir = _write_synthetic_demo_trace(
        tmp_path / "cand",
        run_id="cand",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=2,
        slip_drop=True,
    )

    real_import = builtins.__import__

    def _block_rerun(name: str, *args: object, **kwargs: object) -> object:
        if name == "rerun" or name.startswith("rerun."):
            raise ImportError("Simulated missing rerun-sdk")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_rerun)
    monkeypatch.delitem(sys.modules, "rerun", raising=False)
    monkeypatch.delitem(sys.modules, "rerun.blueprint", raising=False)

    # Pure-NumPy scene construction MUST succeed without rerun installed
    scene = build_replay_scene(ref_dir, cand_dir)
    assert len(scene.t_grid) == 90

    with pytest.raises(RuntimeError, match=r'pip install -e "\.\[viz\]"'):
        export_rerun_replay(ref_dir, cand_dir, tmp_path / "blocked.rrd")

    runner = CliRunner()
    res = runner.invoke(
        main,
        ["replay", str(ref_dir), str(cand_dir), "--out", str(tmp_path / "blocked.rrd")],
    )
    assert res.exit_code != 0
    assert 'pip install -e ".[viz]"' in res.output


def test_rerun_offline_rrd_export_and_cli(tmp_path: Path) -> None:
    """End-to-end headless .rrd export, --compensate-delay, --no-video, and CLI validation."""
    pytest.importorskip("rerun")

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
        delay_steps=2,
        slip_drop=True,
    )

    runner = CliRunner()
    out_raw = tmp_path / "ghost_raw.rrd"
    res_raw = runner.invoke(main, ["replay", str(ref_dir), str(cand_dir), "--out", str(out_raw)])
    assert res_raw.exit_code == 0, res_raw.output
    assert out_raw.is_file() and out_raw.stat().st_size > 4096
    # Rerun .rrd container magic header starts with b"RRF"
    assert out_raw.read_bytes()[:3] == b"RRF"
    payload_raw = json.loads(res_raw.output.split("\n\n[SimDiff]")[0])
    assert payload_raw["mode"] == "rrd"
    assert payload_raw["has_articulated_fk"] is True
    assert payload_raw["compensated_delay_ms"] == 0.0

    out_novid = tmp_path / "ghost_aligned_novid.rrd"
    res_aligned = runner.invoke(
        main,
        [
            "replay",
            str(ref_dir),
            str(cand_dir),
            "--compensate-delay",
            "--no-video",
            "--out",
            str(out_novid),
        ],
    )
    assert res_aligned.exit_code == 0, res_aligned.output
    assert out_novid.is_file() and out_novid.stat().st_size > 2048
    payload_aligned = json.loads(res_aligned.output.split("\n\n[SimDiff]")[0])
    assert payload_aligned["has_video"] is False
    assert payload_aligned["video_frames_logged"] == 0
    assert abs(payload_aligned["compensated_delay_ms"] - 66.67) < 2.0
    assert payload_aligned["ee_pos_rmse_mm"] < payload_raw["ee_pos_rmse_mm"] * 0.25

    # Unknown robot + undecodable mp4 stub still produces a valid .rrd cleanly
    unk_ref = _write_sensorless_unknown_robot_trace(
        tmp_path / "unk_ref", run_id="unk_ref", shadow_blocked_from=None
    )
    unk_cand = _write_sensorless_unknown_robot_trace(
        tmp_path / "unk_cand", run_id="unk_cand", shadow_blocked_from=10, ee_x_offset=0.02
    )
    out_unk = tmp_path / "unk_fallback.rrd"
    res_unk = export_rerun_replay(unk_ref, unk_cand, out_unk)
    assert out_unk.is_file() and res_unk.output_bytes and res_unk.output_bytes > 1024
    assert res_unk.has_articulated_fk is False
    assert res_unk.has_video is False

    # Mutually exclusive output flags rejected cleanly
    res_bad = runner.invoke(
        main,
        ["replay", str(ref_dir), str(cand_dir), "--out", str(out_raw), "--spawn"],
    )
    assert res_bad.exit_code != 0
