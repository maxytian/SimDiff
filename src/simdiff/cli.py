"""Command-line interface for SimDiff (inspect / compare / demo)."""

from __future__ import annotations

import dataclasses
import json
import math
import time
from pathlib import Path

import click
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from simdiff.batch import (
    EvalBenchmarkInput,
    build_eval_benchmark_report,
    compare_trace_batches,
    compare_trace_pairs,
    load_trace_pair_manifest,
    render_batch_comparison_html,
    render_eval_benchmark_html,
)
from simdiff.diagnostics import compare_traces, render_comparison_html
from simdiff.replay import export_rerun_replay, serve_rerun_replay, spawn_rerun_replay
from simdiff.schema import SIMDIFF_TRACE_SCHEMA_V1, inspect_trace
from simdiff.vision import create_vision_extractor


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
@click.option(
    "--vision-encoder",
    type=click.Choice(["multiscale", "dinov2"], case_sensitive=False),
    default="multiscale",
    show_default=True,
    help="Channel 3 visual patch encoder ('dinov2' requires optional [dinov2] extra).",
)
@click.option(
    "--dinov2-model",
    default="dinov2_vits14",
    show_default=True,
    help="DINOv2 backbone preset or timm model name (used when --vision-encoder=dinov2).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "mps", "cpu"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Compute device for DINOv2 inference.",
)
@click.option(
    "--dinov2-backend",
    type=click.Choice(["auto", "timm", "torchhub"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Model loader backend for DINOv2 weights.",
)
def cmd_compare(
    ref_dir: Path,
    cand_dir: Path,
    out_json: Path | None,
    out_html: Path | None,
    vision_encoder: str,
    dinov2_model: str,
    device: str,
    dinov2_backend: str,
) -> None:
    """Compare Reference vs Candidate traces across latency, dynamics/contact, and vision."""
    try:
        extractor = create_vision_extractor(
            vision_encoder.lower(),  # type: ignore[arg-type]
            dinov2_model=dinov2_model,
            device=device.lower(),
            backend=dinov2_backend.lower(),  # type: ignore[arg-type]
        )
        report = compare_traces(ref_dir, cand_dir, feature_extractor=extractor)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc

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

    ts_eff = np.maximum(0.0, ts - delay_steps / hz)
    ee_pose = np.zeros((n_steps, 7), dtype=np.float32)
    ee_pose[:, 0] = 0.31 + 0.04 * np.sin(2.0 * math.pi * 0.45 * ts_eff)
    ee_pose[:, 1] = -0.12 + 0.26 * (ts_eff / ts[-1])
    ee_pose[:, 2] = 0.05 + 0.11 * np.sin(math.pi * (ts_eff / ts[-1]))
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


@main.command("replay")
@click.argument("ref_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("cand_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.option(
    "--out",
    "-o",
    "out_rrd",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Export portable headless Rerun .rrd file (default mode if --spawn/--serve unset).",
)
@click.option(
    "--spawn",
    is_flag=True,
    default=False,
    help="Launch local Rerun desktop viewer directly.",
)
@click.option(
    "--serve",
    is_flag=True,
    default=False,
    help="Host headless Rerun gRPC + Web Viewer for remote browser inspection.",
)
@click.option("--bind-ip", default="127.0.0.1", show_default=True, help="Bind IP for --serve.")
@click.option("--web-port", type=int, default=9090, show_default=True, help="Web UI port (--serve).")
@click.option(
    "--grpc-port", type=int, default=9876, show_default=True, help="gRPC data port (--serve)."
)
@click.option(
    "--compensate-delay",
    is_flag=True,
    default=False,
    help="Shift candidate timeline by -relative_delay_ms to isolate residual dynamics/contact gaps.",
)
@click.option(
    "--divergence-thresh-mm",
    type=float,
    default=15.0,
    show_default=True,
    help="Cartesian TCP divergence threshold in mm.",
)
@click.option(
    "--camera-fovy",
    type=float,
    default=45.0,
    show_default=True,
    help="Vertical camera FOV [deg] for 3D Pinhole frustum visualization.",
)
@click.option(
    "--no-video",
    is_flag=True,
    default=False,
    help="Skip RGB video frame encoding for an ultra-lightweight .rrd.",
)
@click.option(
    "--jpeg-quality",
    type=click.IntRange(10, 100),
    default=85,
    show_default=True,
    help="JPEG quality for compressed video frames in Rerun.",
)
@click.option(
    "--vision-encoder",
    type=click.Choice(["multiscale", "dinov2"], case_sensitive=False),
    default="multiscale",
    show_default=True,
    help="Channel 3 visual patch encoder for 8x8 heatmap & attribution.",
)
@click.option(
    "--dinov2-model",
    default="dinov2_vits14",
    show_default=True,
    help="DINOv2 backbone preset or timm model name (used when --vision-encoder=dinov2).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "mps", "cpu"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Compute device for DINOv2 inference.",
)
@click.option(
    "--dinov2-backend",
    type=click.Choice(["auto", "timm", "torchhub"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Model loader backend for DINOv2 weights.",
)
def cmd_replay(
    ref_dir: Path,
    cand_dir: Path,
    out_rrd: Path | None,
    spawn: bool,
    serve: bool,
    bind_ip: str,
    web_port: int,
    grpc_port: int,
    compensate_delay: bool,
    divergence_thresh_mm: float,
    camera_fovy: float,
    no_video: bool,
    jpeg_quality: int,
    vision_encoder: str,
    dinov2_model: str,
    device: str,
    dinov2_backend: str,
) -> None:
    """3D Ghost-Arm overlay replay comparing Reference vs Candidate traces via Rerun [viz]."""
    active_modes = sum([out_rrd is not None, spawn, serve])
    if active_modes > 1:
        raise click.UsageError("Choose at most one output mode among --out, --spawn, and --serve.")

    try:
        extractor = create_vision_extractor(
            vision_encoder.lower(),  # type: ignore[arg-type]
            dinov2_model=dinov2_model,
            device=device.lower(),
            backend=dinov2_backend.lower(),  # type: ignore[arg-type]
        )
        common_kwargs = {
            "divergence_thresh_mm": divergence_thresh_mm,
            "compensate_delay": compensate_delay,
            "camera_fovy_deg": camera_fovy,
            "include_video": not no_video,
            "jpeg_quality": jpeg_quality,
            "feature_extractor": extractor,
        }

        if spawn:
            result = spawn_rerun_replay(ref_dir, cand_dir, **common_kwargs)
            click.echo(json.dumps(dataclasses.asdict(result), indent=2, ensure_ascii=False))
            return

        if serve:
            result, viewer_url, rec = serve_rerun_replay(
                ref_dir,
                cand_dir,
                bind_ip=bind_ip,
                web_port=web_port,
                grpc_port=grpc_port,
                open_browser=False,
                **common_kwargs,
            )
            click.echo(json.dumps(dataclasses.asdict(result), indent=2, ensure_ascii=False))
            click.echo(f"\n[SimDiff] Rerun Web Viewer listening at: {viewer_url}")
            click.echo(
                f"[SimDiff] Remote SSH tunnel hint: "
                f"ssh -L {web_port}:127.0.0.1:{web_port} -L {grpc_port}:127.0.0.1:{grpc_port} <host>"
            )
            click.echo("[SimDiff] Press Ctrl+C to stop serving.")
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                click.echo("\n[SimDiff] Stopping Rerun server.")
            finally:
                rec.disconnect()
            return

        target_rrd = (
            out_rrd
            if out_rrd is not None
            else cand_dir.resolve().parent / f"{ref_dir.resolve().name}_vs_{cand_dir.resolve().name}_ghost.rrd"
        )
        result = export_rerun_replay(ref_dir, cand_dir, target_rrd, **common_kwargs)
        click.echo(json.dumps(dataclasses.asdict(result), indent=2, ensure_ascii=False))
        click.echo(
            f"\n[SimDiff] Ghost-Arm .rrd written to: {result.output_path} "
            f"({result.output_bytes} bytes). Open locally with: rerun {result.output_path}"
        )
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


@main.command("compare-batch")
@click.argument(
    "ref_root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=False,
    default=None,
)
@click.argument(
    "cand_root",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    required=False,
    default=None,
)
@click.option(
    "--manifest",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
    help="JSON manifest listing explicit ref/cand trace pairs (alternative to REF_ROOT CAND_ROOT).",
)
@click.option(
    "--match-by",
    type=click.Choice(["auto", "name", "order"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Pairing strategy when comparing two batch directories.",
)
@click.option("--batch-name", type=str, default=None, help="Report title / batch identifier.")
@click.option(
    "--top-k",
    type=int,
    default=5,
    show_default=True,
    help="Number of worst-case episodes highlighted in triage table.",
)
@click.option(
    "--divergence-thresh-mm",
    type=float,
    default=15.0,
    show_default=True,
    help="Cartesian TCP divergence threshold in mm.",
)
@click.option(
    "--vision-encoder",
    type=click.Choice(["multiscale", "dinov2"], case_sensitive=False),
    default="multiscale",
    show_default=True,
    help="Channel 3 visual patch encoder ('dinov2' requires optional [dinov2] extra).",
)
@click.option(
    "--dinov2-model",
    default="dinov2_vits14",
    show_default=True,
    help="DINOv2 backbone preset or timm model name (used when --vision-encoder=dinov2).",
)
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "mps", "cpu"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Compute device for DINOv2 inference.",
)
@click.option(
    "--dinov2-backend",
    type=click.Choice(["auto", "timm", "torchhub"], case_sensitive=False),
    default="auto",
    show_default=True,
    help="Model loader backend for DINOv2 weights.",
)
@click.option("--out-json", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--out-html", type=click.Path(dir_okay=False, path_type=Path), default=None)
def cmd_compare_batch(
    ref_root: Path | None,
    cand_root: Path | None,
    manifest: Path | None,
    match_by: str,
    batch_name: str | None,
    top_k: int,
    divergence_thresh_mm: float,
    vision_encoder: str,
    dinov2_model: str,
    device: str,
    dinov2_backend: str,
    out_json: Path | None,
    out_html: Path | None,
) -> None:
    """Aggregate multi-episode Cross-Engine Sim2Sim or Sim2Real gap diagnostics."""
    using_dirs = ref_root is not None or cand_root is not None
    if manifest is not None and using_dirs:
        raise click.UsageError("Provide either REF_ROOT CAND_ROOT or --manifest, not both.")
    if manifest is None and (ref_root is None or cand_root is None):
        raise click.UsageError("Provide both REF_ROOT and CAND_ROOT, or pass --manifest FILE.")

    try:
        extractor = create_vision_extractor(
            vision_encoder.lower(),  # type: ignore[arg-type]
            dinov2_model=dinov2_model,
            device=device.lower(),
            backend=dinov2_backend.lower(),  # type: ignore[arg-type]
        )
        if manifest is not None:
            pairs = load_trace_pair_manifest(manifest)
            report = compare_trace_pairs(
                pairs,
                batch_name=batch_name or manifest.stem,
                pairing_mode="manifest",
                divergence_thresh_mm=divergence_thresh_mm,
                feature_extractor=extractor,
                top_k_worst=top_k,
            )
        else:
            assert ref_root is not None and cand_root is not None
            report = compare_trace_batches(
                ref_root,
                cand_root,
                match_by=match_by.lower(),  # type: ignore[arg-type]
                batch_name=batch_name,
                divergence_thresh_mm=divergence_thresh_mm,
                feature_extractor=extractor,
                top_k_worst=top_k,
            )
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc

    payload = json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(payload, encoding="utf-8")
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_batch_comparison_html(report), encoding="utf-8")
    click.echo(payload)


@main.command("eval-report")
@click.argument("input_json", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--out-json", type=click.Path(dir_okay=False, path_type=Path), default=None)
@click.option("--out-html", type=click.Path(dir_okay=False, path_type=Path), default=None)
def cmd_eval_report(
    input_json: Path,
    out_json: Path | None,
    out_html: Path | None,
) -> None:
    """Compute Wilson 95% CI ablation & Sim-Real correlation (Pearson r / Spearman rho) report."""
    try:
        spec = EvalBenchmarkInput.model_validate_json(input_json.read_text(encoding="utf-8"))
        report = build_eval_benchmark_report(spec)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    payload = json.dumps(report.model_dump(), indent=2, ensure_ascii=False)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(payload, encoding="utf-8")
    if out_html is not None:
        out_html.parent.mkdir(parents=True, exist_ok=True)
        out_html.write_text(render_eval_benchmark_html(report), encoding="utf-8")
    click.echo(payload)


if __name__ == "__main__":
    main()
