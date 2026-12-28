"""Command-line interface for SimDiff (inspect / compare / demo)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import click
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from simdiff.diagnostics import compare_traces, render_comparison_html
from simdiff.schema import SIMDIFF_TRACE_SCHEMA_V1, inspect_trace


@click.group()
def main() -> None:
    """SimDiff: Sim2Real & Sim2Sim three-channel gap verifier."""


@main.command("inspect")
@click.argument("trace_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
def cmd_inspect(trace_dir: Path) -> None:
    """Validate a SimDiff Trace v1 directory and print summary telemetry."""
    report = inspect_trace(trace_dir)
    click.echo(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))


@main.command("compare")
@click.argument("ref_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("cand_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option("--out-json", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--out-html", type=click.Path(dir_okay=False, path_type=Path), default=None)
def cmd_compare(
    ref_dir: Path,
    cand_dir: Path,
    out_json: Path | None,
    out_html: Path | None,
) -> None:
    """Compare Reference vs Candidate traces across latency, dynamics/contact, and vision."""
    report = compare_traces(ref_dir, cand_dir)
    payload = json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(payload, encoding="utf-8")
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_comparison_html(report), encoding="utf-8")
    click.echo(payload)


def _write_synthetic_demo_trace(
    trace_dir: Path,
    *,
    run_id: str,
    source_type: str,
    engine: str,
    delay_steps: int,
    slip_drop: bool,
) -> Path:
    """Generate a zero-hardware synthetic SimDiff Trace v1 bundle for instant CLI demo."""
    trace_dir.mkdir(parents=True, exist_ok=True)
    hz = 30.0
    n_steps = 90
    ts = np.arange(n_steps, dtype=np.float64) / hz

    q_cmd = np.zeros((n_steps, 6), dtype=np.float32)
    # Smooth-from-rest joint commands (zero initial velocity to avoid unphysical startup impulse)
    q_cmd[:, 1] = 1.05 + 0.35 * 0.5 * (1.0 - np.cos(2.0 * math.pi * 0.45 * ts))
    q_cmd[:, 2] = 1.25 - 0.25 * 0.5 * (1.0 - np.cos(2.0 * math.pi * 0.45 * ts))

    q_obs = np.zeros_like(q_cmd)
    for k in range(n_steps):
        src_k = max(0, k - delay_steps)
        q_obs[k] = q_cmd[src_k]
    qd_obs = np.gradient(q_obs, 1.0 / hz, axis=0).astype(np.float32)

    ee_pose = np.zeros((n_steps, 7), dtype=np.float32)
    ee_pose[:, 0] = 0.31 + 0.04 * np.sin(2.0 * math.pi * 0.45 * (ts - delay_steps / hz))
    ee_pose[:, 1] = -0.12 + 0.26 * (ts / ts[-1])
    ee_pose[:, 2] = 0.05 + 0.11 * np.sin(math.pi * (ts / ts[-1]))
    ee_pose[:, 3] = 1.0

    obj_pose = ee_pose.copy()
    if slip_drop:
        # Simulate mid-flight grasp slip at step 45!
        obj_pose[45:, 2] = 0.014
        cf = np.where(np.arange(n_steps) < 45, 3.2, 0.0).astype(np.float32)
    else:
        cf = np.where((np.arange(n_steps) > 15) & (np.arange(n_steps) < 80), 9.5, 0.0).astype(
            np.float32
        )

    f32_l6 = pa.list_(pa.float32(), 6)
    f32_l7 = pa.list_(pa.float32(), 7)
    schema = pa.schema(
        [
            pa.field("step_idx", pa.int32(), nullable=False),
            pa.field("timestamp_s", pa.float64(), nullable=False),
            pa.field("q_cmd", f32_l6, nullable=False),
            pa.field("q_obs", f32_l6, nullable=False),
            pa.field("qd_obs", f32_l6, nullable=False),
            pa.field("ee_pose", f32_l7, nullable=False),
            pa.field("gripper_cmd", pa.float32(), nullable=False),
            pa.field("gripper_obs", pa.float32(), nullable=False),
            pa.field("contact_force_n", pa.float32(), nullable=False),
            pa.field("shadow_blocked", pa.bool_(), nullable=False),
            pa.field("obj_pose_gt", f32_l7, nullable=True),
        ]
    )
    table = pa.Table.from_pydict(
        {
            "step_idx": list(range(n_steps)),
            "timestamp_s": ts.tolist(),
            "q_cmd": q_cmd.tolist(),
            "q_obs": q_obs.tolist(),
            "qd_obs": qd_obs.tolist(),
            "ee_pose": ee_pose.tolist(),
            "gripper_cmd": [0.05] * n_steps,
            "gripper_obs": [0.08] * n_steps,
            "contact_force_n": cf.tolist(),
            "shadow_blocked": [False] * n_steps,
            "obj_pose_gt": obj_pose.tolist(),
        },
        schema=schema,
    )
    pq.write_table(table, str(trace_dir / "telemetry.parquet"))

    # Minimal valid MP4 or fallback binary header if OpenCV is absent
    rgb_path = trace_dir / "rgb.mp4"
    try:
        import cv2

        n_video_frames = 12
        video_fps = max(1.0, n_video_frames / max(float(ts[-1] - ts[0]), 1e-3))
        writer = cv2.VideoWriter(
            str(rgb_path), cv2.VideoWriter_fourcc(*"mp4v"), video_fps, (128, 96)
        )
        for k in range(n_video_frames):
            frame = np.full((96, 128, 3), 40 if not slip_drop else 55, dtype=np.uint8)
            cx = int(25 + k * 6)
            cy = 50 if not (slip_drop and k > 6) else 80
            cv2.circle(frame, (cx, cy), 10, (40, 140, 240), -1)
            writer.write(frame)
        writer.release()
    except ImportError:
        rgb_path.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    meta = {
        "schema_version": SIMDIFF_TRACE_SCHEMA_V1,
        "run_id": run_id,
        "source_type": source_type,
        "engine": engine,
        "robot_id": "seeed_b601_rs",
        "task_id": "tabletop_mug_pick_place",
        "control_hz": hz,
        "policy_id": "act_demo_ckpt",
        "success": not slip_drop,
        "failure_tag": "grasp_slip" if slip_drop else None,
        "camera_extrinsics_4x4": [
            [1.0, 0.0, 0.0, 0.62],
            [0.0, 1.0, 0.0, -0.28],
            [0.0, 0.0, 1.0, 0.45],
            [0.0, 0.0, 0.0, 1.0],
        ],
        "physics_params_hash": f"sha256:demo_{engine}",
        "notes": "Zero-hardware built-in SimDiff demo trace",
    }
    (trace_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return trace_dir


@main.command("demo")
@click.option(
    "--work-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("outputs/demo_run"),
)
def cmd_demo(work_dir: Path) -> None:
    """Run an instant zero-hardware Sim2Real gap attribution demo and emit HTML report."""
    sim_ref = _write_synthetic_demo_trace(
        work_dir / "sim_nominal",
        run_id="sim_nominal",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    real_cand = _write_synthetic_demo_trace(
        work_dir / "real_rollout_slip",
        run_id="real_rollout_slip",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=2,  # +66.7 ms latency @ 30 Hz
        slip_drop=True,
    )
    report = compare_traces(sim_ref, real_cand)
    html_path = work_dir / "simdiff_demo_report.html"
    html_path.write_text(render_comparison_html(report), encoding="utf-8")
    click.echo(json.dumps(report.model_dump(), indent=2, ensure_ascii=False))
    click.echo(f"\n[SimDiff] HTML CI report written to: {html_path.resolve()}")


if __name__ == "__main__":
    main()
