"""3D Ghost-Arm replay scene builder and optional Rerun SDK visualization backend.

Design separation:
- ``build_replay_scene(...)`` is 100% pure NumPy + Pydantic (zero ``rerun`` / MuJoCo /
  Isaac / ROS dependency), enabling deterministic offline testing even without ``[viz]``.
- ``export_rerun_replay(...)`` and ``run_rerun_replay(...)`` lazily import ``rerun``
  from the optional ``[viz]`` extra and support headless ``.rrd`` export, local desktop
  spawn, and remote headless Web Viewer serving.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from simdiff.diagnostics import GapComparisonReport, PatchFeatureExtractor, compare_traces
from simdiff.kinematics import (
    KinematicChain,
    get_kinematic_chain,
    gripper_jaw_polyline_from_ee_pose,
    quat_wxyz_to_rotmat,
)
from simdiff.schema import LoadedTrace, load_and_validate_trace

# Consistent high-contrast palette (RGBA 0..255): Ref = cyan/teal, Cand Ghost = amber/orange.
REF_COLOR_RGBA = (34, 211, 238, 255)
REF_TRAIL_RGBA = (34, 211, 238, 170)
CAND_COLOR_RGBA = (251, 146, 60, 175)
CAND_TRAIL_RGBA = (251, 146, 60, 140)
DIFF_OK_RGBA = (250, 204, 21, 220)
DIFF_ALERT_RGBA = (239, 68, 68, 255)
JOINT_SERIES_COLORS: tuple[tuple[int, int, int], ...] = (
    (56, 189, 248),
    (52, 211, 153),
    (251, 191, 36),
    (248, 113, 113),
    (192, 132, 252),
    (244, 114, 182),
)


@dataclass(frozen=True)
class ReplayEvent:
    """Annotated anomaly or milestone event on the replay timeline."""

    time_s: float
    step_idx: int
    kind: str  # "divergence" | "contact_slip" | "shadow_blocked" | "outcome"
    severity: str  # "INFO" | "WARN" | "ERROR"
    message: str


@dataclass
class ReplaySceneData:
    """Engine-agnostic aligned telemetry & 3D geometry ready for any visualization backend."""

    ref: LoadedTrace
    cand: LoadedTrace
    report: GapComparisonReport
    t_grid: np.ndarray  # (T,) float64 timeline seconds
    cand_time_shift_s: float  # applied latency compensation shift (0.0 if raw)
    divergence_thresh_mm: float
    # Joint kinematics & per-joint errors
    ref_q: np.ndarray  # (T, 6)
    cand_q: np.ndarray  # (T, 6)
    joint_err_rad: np.ndarray  # (T, 6) signed (cand - ref)
    joint_abs_err_rad: np.ndarray  # (T, 6) |cand - ref|
    mean_joint_abs_err_rad: np.ndarray  # (T,)
    # Cartesian TCP & gripper
    ref_ee_pose: np.ndarray  # (T, 7) [x, y, z, qw, qx, qy, qz]
    cand_ee_pose: np.ndarray  # (T, 7)
    ee_pos_err_mm: np.ndarray  # (T,)
    ee_rot_err_deg: np.ndarray  # (T,)
    ref_gripper_obs: np.ndarray  # (T,)
    cand_gripper_obs: np.ndarray  # (T,)
    # Optional articulated FK skeleton frames (T, N_frames, 3) when robot_id is registered
    kinematic_chain: KinematicChain | None
    ref_link_positions: np.ndarray | None  # (T, N, 3)
    cand_link_positions: np.ndarray | None  # (T, N, 3)
    ref_gripper_jaws: np.ndarray  # (T, 4, 3)
    cand_gripper_jaws: np.ndarray  # (T, 4, 3)
    # Contact force & safety events
    ref_contact_force_n: np.ndarray  # (T,) may contain NaN
    cand_contact_force_n: np.ndarray  # (T,) may contain NaN
    ref_shadow_blocked: np.ndarray  # (T,) bool
    cand_shadow_blocked: np.ndarray  # (T,) bool
    # Optional object ground-truth poses
    ref_obj_pose: np.ndarray | None  # (T, 7) or None
    cand_obj_pose: np.ndarray | None  # (T, 7) or None
    obj_pos_err_mm: np.ndarray | None  # (T,) or None
    # Key timeline markers & annotated events
    first_divergence_step: int | None
    first_divergence_time_s: float | None
    slip_onset_time_s: float | None
    events: list[ReplayEvent]


@dataclass(frozen=True)
class ReplayExportResult:
    """Summary emitted by ``export_rerun_replay`` / ``simdiff replay``."""

    mode: str  # "rrd" | "spawn" | "serve"
    output_path: str | None
    output_bytes: int | None
    num_steps: int
    duration_s: float
    robot_id: str
    has_articulated_fk: bool
    has_video: bool
    video_frames_logged: int
    visual_encoder: str
    compensated_delay_ms: float
    mean_joint_rmse_rad: float
    ee_pos_rmse_mm: float
    first_divergence_time_s: float | None
    slip_onset_time_s: float | None
    num_events: int
    attributed_causes: list[str]


def _resample_1d_nan_safe(ts_src: np.ndarray, vals_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    """Interpolate a 1D signal while preserving NaN semantics on sensorless traces."""
    finite = np.isfinite(vals_src)
    if not np.any(finite):
        return np.full(len(ts_grid), np.nan, dtype=np.float64)
    if np.all(finite):
        return np.interp(ts_grid, ts_src, vals_src).astype(np.float64)
    return np.interp(ts_grid, ts_src[finite], vals_src[finite]).astype(np.float64)


def _resample_2d(ts_src: np.ndarray, vals_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    out = np.zeros((len(ts_grid), vals_src.shape[1]), dtype=np.float64)
    for col in range(vals_src.shape[1]):
        out[:, col] = np.interp(ts_grid, ts_src, vals_src[:, col])
    return out


def _resample_quats_wxyz(ts_src: np.ndarray, quats_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    """Hemisphere-aligned NLERP resampling for unit ``[qw, qx, qy, qz]`` quaternions."""
    aligned = np.asarray(quats_src, dtype=np.float64).copy()
    norms = np.linalg.norm(aligned, axis=1, keepdims=True)
    aligned /= np.maximum(norms, 1e-12)
    for k in range(1, len(aligned)):
        if float(np.dot(aligned[k - 1], aligned[k])) < 0.0:
            aligned[k] = -aligned[k]
    interp = _resample_2d(ts_src, aligned, ts_grid)
    out_norms = np.linalg.norm(interp, axis=1, keepdims=True)
    return interp / np.maximum(out_norms, 1e-12)


def _resample_pose7(ts_src: np.ndarray, poses_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    pos = _resample_2d(ts_src, poses_src[:, :3], ts_grid)
    quat = _resample_quats_wxyz(ts_src, poses_src[:, 3:7], ts_grid)
    return np.concatenate([pos, quat], axis=1)


def _resample_bool_nearest(ts_src: np.ndarray, flags_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    idxs = np.searchsorted(ts_src, ts_grid, side="left")
    idxs = np.clip(idxs, 0, len(ts_src) - 1)
    prev_idxs = np.clip(idxs - 1, 0, len(ts_src) - 1)
    choose_prev = np.abs(ts_grid - ts_src[prev_idxs]) <= np.abs(ts_src[idxs] - ts_grid)
    nearest = np.where(choose_prev, prev_idxs, idxs)
    return np.asarray(flags_src[nearest], dtype=bool)


def _quat_geodesic_deg(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    dots = np.clip(np.abs(np.sum(q_a * q_b, axis=1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _detect_slip_onset_step(
    ref_contact_force_n: np.ndarray,
    cand_contact_force_n: np.ndarray,
    obj_pos_err_mm: np.ndarray | None,
    obj_err_thresh_mm: float = 20.0,
) -> int | None:
    """Locate the earliest step where object slip or clamping-force collapse begins."""
    candidates: list[int] = []
    if obj_pos_err_mm is not None:
        obj_hits = np.where(obj_pos_err_mm > obj_err_thresh_mm)[0]
        if len(obj_hits) > 0:
            candidates.append(int(obj_hits[0]))

    both_finite = np.isfinite(ref_contact_force_n) & np.isfinite(cand_contact_force_n)
    if np.any(both_finite):
        force_drop = (
            both_finite
            & (ref_contact_force_n > 2.0)
            & (cand_contact_force_n < 0.45 * ref_contact_force_n)
        )
        force_hits = np.where(force_drop)[0]
        if len(force_hits) > 0:
            candidates.append(int(force_hits[0]))

    return min(candidates) if candidates else None


def build_replay_scene(
    ref_trace: str | Path | LoadedTrace,
    cand_trace: str | Path | LoadedTrace,
    *,
    divergence_thresh_mm: float = 15.0,
    compensate_delay: bool = False,
    feature_extractor: PatchFeatureExtractor | None = None,
    report: GapComparisonReport | None = None,
) -> ReplaySceneData:
    """Build a unified-timeline, engine-agnostic 3D Ghost-Arm scene dataset."""
    ref = ref_trace if isinstance(ref_trace, LoadedTrace) else load_and_validate_trace(ref_trace)
    cand = (
        cand_trace if isinstance(cand_trace, LoadedTrace) else load_and_validate_trace(cand_trace)
    )
    cmp_report = (
        report
        if report is not None
        else compare_traces(
            ref,
            cand,
            divergence_thresh_mm=divergence_thresh_mm,
            feature_extractor=feature_extractor,
        )
    )

    cand_shift_s = (
        float(cmp_report.temporal.relative_delay_ms) * 1e-3 if compensate_delay else 0.0
    )
    cand_ts_eff = cand.timestamp_s - cand_shift_s

    t_start = max(float(ref.timestamp_s[0]), float(cand_ts_eff[0]))
    t_end = min(float(ref.timestamp_s[-1]), float(cand_ts_eff[-1]))
    if t_end <= t_start:
        raise ValueError(
            "Reference and candidate traces have no overlapping timestamp window"
            + (
                f" after applying {cmp_report.temporal.relative_delay_ms:+.2f} ms delay compensation."
                if compensate_delay
                else "."
            )
        )

    hz = max(ref.meta.control_hz, cand.meta.control_hz)
    n_grid = max(4, round((t_end - t_start) * hz) + 1)
    t_grid = np.linspace(t_start, t_end, n_grid, dtype=np.float64)

    ref_q = _resample_2d(ref.timestamp_s, ref.q_obs, t_grid)
    cand_q = _resample_2d(cand_ts_eff, cand.q_obs, t_grid)
    joint_err = cand_q - ref_q
    joint_abs_err = np.abs(joint_err)
    mean_joint_abs_err = np.mean(joint_abs_err, axis=1)

    ref_ee = _resample_pose7(ref.timestamp_s, ref.ee_pose, t_grid)
    cand_ee = _resample_pose7(cand_ts_eff, cand.ee_pose, t_grid)
    ee_pos_err_mm = np.linalg.norm(cand_ee[:, :3] - ref_ee[:, :3], axis=1) * 1000.0
    ee_rot_err_deg = _quat_geodesic_deg(ref_ee[:, 3:7], cand_ee[:, 3:7])

    ref_grip = _resample_1d_nan_safe(ref.timestamp_s, ref.gripper_obs, t_grid)
    cand_grip = _resample_1d_nan_safe(cand_ts_eff, cand.gripper_obs, t_grid)

    ref_cf = _resample_1d_nan_safe(ref.timestamp_s, ref.contact_force_n, t_grid)
    cand_cf = _resample_1d_nan_safe(cand_ts_eff, cand.contact_force_n, t_grid)

    ref_sb = _resample_bool_nearest(ref.timestamp_s, ref.shadow_blocked, t_grid)
    cand_sb = _resample_bool_nearest(cand_ts_eff, cand.shadow_blocked, t_grid)

    ref_obj = (
        _resample_pose7(ref.timestamp_s, ref.obj_pose_gt, t_grid)
        if ref.obj_pose_gt is not None
        else None
    )
    cand_obj = (
        _resample_pose7(cand_ts_eff, cand.obj_pose_gt, t_grid)
        if cand.obj_pose_gt is not None
        else None
    )
    obj_pos_err_mm: np.ndarray | None = None
    if ref_obj is not None and cand_obj is not None:
        obj_pos_err_mm = np.linalg.norm(cand_obj[:, :3] - ref_obj[:, :3], axis=1) * 1000.0

    # Pure-NumPy articulated FK if robot_id is registered (graceful TCP fallback otherwise).
    chain = get_kinematic_chain(ref.meta.robot_id)
    if chain is None and cand.meta.robot_id != ref.meta.robot_id:
        chain = get_kinematic_chain(cand.meta.robot_id)

    ref_links: np.ndarray | None = None
    cand_links: np.ndarray | None = None
    if chain is not None:
        ref_links, _ = chain.forward_kinematics_batch(ref_q)
        cand_links, _ = chain.forward_kinematics_batch(cand_q)

    # Always draw parallel-jaw gripper overlays anchored to ee_pose for exact TCP consistency.
    ref_jaws = np.zeros((n_grid, 4, 3), dtype=np.float64)
    cand_jaws = np.zeros((n_grid, 4, 3), dtype=np.float64)
    for k in range(n_grid):
        ref_jaws[k] = gripper_jaw_polyline_from_ee_pose(ref_ee[k], float(ref_grip[k]))
        cand_jaws[k] = gripper_jaw_polyline_from_ee_pose(cand_ee[k], float(cand_grip[k]))

    # Timeline anomaly & milestone events
    events: list[ReplayEvent] = []
    div_hits = np.where(ee_pos_err_mm > divergence_thresh_mm)[0]
    first_div_step = int(div_hits[0]) if len(div_hits) > 0 else None
    first_div_time = round(float(t_grid[first_div_step]), 4) if first_div_step is not None else None
    if first_div_step is not None and first_div_time is not None:
        events.append(
            ReplayEvent(
                time_s=first_div_time,
                step_idx=first_div_step,
                kind="divergence",
                severity="WARN",
                message=(
                    f"First TCP divergence > {divergence_thresh_mm:.1f} mm at t={first_div_time:.3f}s "
                    f"(err={ee_pos_err_mm[first_div_step]:.1f} mm, rot={ee_rot_err_deg[first_div_step]:.2f} deg)"
                ),
            )
        )

    slip_step = _detect_slip_onset_step(ref_cf, cand_cf, obj_pos_err_mm)
    slip_time = round(float(t_grid[slip_step]), 4) if slip_step is not None else None
    if slip_step is not None and slip_time is not None:
        details: list[str] = []
        if obj_pos_err_mm is not None:
            details.append(f"obj_err={obj_pos_err_mm[slip_step]:.1f} mm")
        if np.isfinite(ref_cf[slip_step]) and np.isfinite(cand_cf[slip_step]):
            details.append(f"F_ref={ref_cf[slip_step]:.1f}N vs F_cand={cand_cf[slip_step]:.1f}N")
        events.append(
            ReplayEvent(
                time_s=slip_time,
                step_idx=slip_step,
                kind="contact_slip",
                severity="ERROR",
                message=f"Contact/slip mismatch onset at t={slip_time:.3f}s ({', '.join(details)})",
            )
        )

    for label, sb_arr in (("ref", ref_sb), ("cand", cand_sb)):
        sb_steps = np.where(sb_arr)[0]
        if len(sb_steps) > 0:
            first_sb = int(sb_steps[0])
            events.append(
                ReplayEvent(
                    time_s=round(float(t_grid[first_sb]), 4),
                    step_idx=first_sb,
                    kind="shadow_blocked",
                    severity="WARN",
                    message=(
                        f"Shadow-Sim safety block on '{label}' starting at "
                        f"t={t_grid[first_sb]:.3f}s ({len(sb_steps)} blocked steps)"
                    ),
                )
            )

    events.append(
        ReplayEvent(
            time_s=round(float(t_grid[-1]), 4),
            step_idx=n_grid - 1,
            kind="outcome",
            severity="INFO" if cmp_report.outcome_match else "ERROR",
            message=(
                f"Episode end: ref={ref.meta.success} ({ref.meta.failure_tag or 'ok'}), "
                f"cand={cand.meta.success} ({cand.meta.failure_tag or 'ok'}) | "
                f"causes={', '.join(cmp_report.attributed_causes)}"
            ),
        )
    )
    events.sort(key=lambda ev: (ev.time_s, ev.step_idx))

    return ReplaySceneData(
        ref=ref,
        cand=cand,
        report=cmp_report,
        t_grid=t_grid,
        cand_time_shift_s=cand_shift_s,
        divergence_thresh_mm=divergence_thresh_mm,
        ref_q=ref_q,
        cand_q=cand_q,
        joint_err_rad=joint_err,
        joint_abs_err_rad=joint_abs_err,
        mean_joint_abs_err_rad=mean_joint_abs_err,
        ref_ee_pose=ref_ee,
        cand_ee_pose=cand_ee,
        ee_pos_err_mm=ee_pos_err_mm,
        ee_rot_err_deg=ee_rot_err_deg,
        ref_gripper_obs=ref_grip,
        cand_gripper_obs=cand_grip,
        kinematic_chain=chain,
        ref_link_positions=ref_links,
        cand_link_positions=cand_links,
        ref_gripper_jaws=ref_jaws,
        cand_gripper_jaws=cand_jaws,
        ref_contact_force_n=ref_cf,
        cand_contact_force_n=cand_cf,
        ref_shadow_blocked=ref_sb,
        cand_shadow_blocked=cand_sb,
        ref_obj_pose=ref_obj,
        cand_obj_pose=cand_obj,
        obj_pos_err_mm=obj_pos_err_mm,
        first_divergence_step=first_div_step,
        first_divergence_time_s=first_div_time,
        slip_onset_time_s=slip_time,
        events=events,
    )


def _frame_timestamps(n_frames: int, trace_ts: np.ndarray) -> np.ndarray:
    if n_frames <= 0:
        return np.empty((0,), dtype=np.float64)
    if n_frames == len(trace_ts):
        return trace_ts.astype(np.float64, copy=False)
    if n_frames == 1:
        return np.array([float(trace_ts[0])], dtype=np.float64)
    return np.linspace(float(trace_ts[0]), float(trace_ts[-1]), n_frames, dtype=np.float64)


def _decode_video_frames_single_pass(
    video_path: Path,
    trace_ts: np.ndarray,
    query_times: np.ndarray,
) -> tuple[dict[int, np.ndarray], list[int], tuple[int, int] | None]:
    """Decode only the needed RGB frames in one pass, returning (cache, frame_indices, (W, H))."""
    try:
        import cv2
    except ImportError:
        return {}, [], None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}, [], None

    # Count frames reliably by grabbing (CAP_PROP_FRAME_COUNT can be inaccurate for mp4v).
    n_frames = 0
    try:
        while cap.grab():
            n_frames += 1
    finally:
        cap.release()

    if n_frames <= 0:
        return {}, [], None

    ts_frames = _frame_timestamps(n_frames, trace_ts)
    step_to_frame = [int(np.argmin(np.abs(ts_frames - t))) for t in query_times]
    needed = set(step_to_frame)
    max_needed = max(needed)

    frames: dict[int, np.ndarray] = {}
    resolution: tuple[int, int] | None = None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {}, [], None
    try:
        idx = 0
        while idx <= max_needed and cap.grab():
            if idx in needed:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames[idx] = rgb
                    if resolution is None:
                        h, w = rgb.shape[:2]
                        resolution = (w, h)
            idx += 1
    finally:
        cap.release()

    return frames, step_to_frame, resolution


def _make_ghost_blend_frame(ref_rgb: np.ndarray, cand_rgb: np.ndarray) -> np.ndarray:
    """Create a 50/50 RGB ghost overlay highlighting motion/appearance differences in warm tint."""
    if ref_rgb.shape != cand_rgb.shape:
        # Nearest resize without requiring cv2 so function stays pure NumPy.
        h, w = ref_rgb.shape[:2]
        ys = np.linspace(0, cand_rgb.shape[0] - 1, h).astype(np.int32)
        xs = np.linspace(0, cand_rgb.shape[1] - 1, w).astype(np.int32)
        cand_resized = cand_rgb[np.ix_(ys, xs)]
    else:
        cand_resized = cand_rgb

    ref_f = ref_rgb.astype(np.float32)
    cand_f = cand_resized.astype(np.float32)
    blend = 0.5 * ref_f + 0.5 * cand_f
    diff = np.mean(np.abs(cand_f - ref_f), axis=-1, keepdims=True)
    # Emphasize pixel differences with subtle amber/red highlight for rapid visual inspection.
    boost = np.clip((diff - 12.0) / 80.0, 0.0, 1.0)
    highlight = np.array([255.0, 96.0, 48.0], dtype=np.float32)
    out = blend * (1.0 - 0.55 * boost) + highlight * (0.55 * boost)
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _render_heatmap_rgb(heatmap_8x8: list[list[float]], tile_px: int = 24) -> np.ndarray:
    """Render Channel 3 8x8 cosine-distance heatmap into a crisp RGB image."""
    mat = np.asarray(heatmap_8x8, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0:
        return np.zeros((8 * tile_px, 8 * tile_px, 3), dtype=np.uint8)
    norm = np.clip(mat / max(0.25, float(np.max(mat))), 0.0, 1.0)
    # Dark slate -> amber -> crimson ramp
    r = (30.0 + 225.0 * np.sqrt(norm)).astype(np.uint8)
    g = (35.0 + 170.0 * norm * (1.0 - 0.75 * norm)).astype(np.uint8)
    b = (55.0 * (1.0 - norm)).astype(np.uint8)
    small = np.stack([r, g, b], axis=-1)
    return np.repeat(np.repeat(small, tile_px, axis=0), tile_px, axis=1)


def _build_summary_markdown(scene: ReplaySceneData) -> str:
    rep = scene.report
    ee_rmse_live = float(np.sqrt(np.mean(scene.ee_pos_err_mm**2)))
    joint_rmse_live = float(np.sqrt(np.mean(scene.joint_err_rad**2)))
    causes_md = "\n".join(f"- `{c}`" for c in rep.attributed_causes)
    patches_md = "\n".join(f"- {p}" for p in rep.recommended_patches)
    delay_note = (
        f"**Active** (`cand` shifted by `{-scene.cand_time_shift_s * 1000.0:+.2f} ms`)"
        if abs(scene.cand_time_shift_s) > 1e-9
        else "Off (raw wall-clock sync)"
    )
    div_str = (
        f"`{scene.first_divergence_time_s:.3f} s`"
        if scene.first_divergence_time_s is not None
        else "None"
    )
    slip_str = f"`{scene.slip_onset_time_s:.3f} s`" if scene.slip_onset_time_s is not None else "None"
    fk_str = (
        f"Articulated 6-DOF FK (`{scene.kinematic_chain.robot_id}`)"
        if scene.kinematic_chain is not None
        else f"TCP + Gripper fallback (`{scene.ref.meta.robot_id}`)"
    )
    return (
        f"# SimDiff 3D Ghost-Arm Replay\n\n"
        f"**Reference (Cyan)**: `{rep.ref_run_id}` (`{rep.ref_engine}`, success=`{rep.ref_success}`)  \n"
        f"**Candidate Ghost (Orange)**: `{rep.cand_run_id}` (`{rep.cand_engine}`, success=`{rep.cand_success}`)  \n"
        f"**Task**: `{rep.task_id}` · **Kinematics**: {fk_str}  \n"
        f"**Delay Compensation**: {delay_note}\n\n"
        f"| Metric | Reported (Raw) | Replay Window |\n"
        f"| :--- | :---: | :---: |\n"
        f"| Ch1 Relative Delay | `{rep.temporal.relative_delay_ms:+.2f} ms` (xcorr `{rep.temporal.xcorr_peak_score:.3f}`) | `shift={scene.cand_time_shift_s * 1000.0:+.2f} ms` |\n"
        f"| Ch2 Mean Joint RMSE | `{rep.dynamics.mean_joint_rmse_rad:.5f} rad` | `{joint_rmse_live:.5f} rad` |\n"
        f"| Ch2 TCP Pos RMSE | `{rep.dynamics.ee_pos_rmse_mm:.2f} mm` | `{ee_rmse_live:.2f} mm` |\n"
        f"| Ch2 TCP Rot RMSE | `{rep.dynamics.ee_rot_rmse_deg:.2f} deg` | `{float(np.sqrt(np.mean(scene.ee_rot_err_deg**2))):.2f} deg` |\n"
        f"| First Divergence (> {scene.divergence_thresh_mm:.0f} mm) | `{rep.dynamics.first_divergence_time_s}` | {div_str} |\n"
        f"| Contact / Slip Mismatch | `{rep.dynamics.contact_slip_mismatch}` | onset {slip_str} |\n"
        f"| Ch3 Visual Cosine Dist (`{rep.visual.encoder_name}`) | `{rep.visual.mean_patch_cosine_dist:.4f}` (max `{rep.visual.max_patch_cosine_dist:.4f}`) | `{rep.visual.evaluated_frames} frames` |\n\n"
        f"## Attributed Root Causes\n{causes_md}\n\n"
        f"## Recommended Auto-SysID & DR Patches\n{patches_md}\n"
    )


def _import_rerun() -> tuple[Any, Any]:
    """Lazily import ``rerun`` and ``rerun.blueprint`` with actionable install guidance."""
    try:
        import rerun as rr
        import rerun.blueprint as rrb
    except ImportError as exc:
        raise RuntimeError(
            "Rerun SDK is not installed. Install optional visualization dependencies with:\n"
            '  pip install -e ".[viz]"   # or: pip install rerun-sdk'
        ) from exc
    return rr, rrb


def _build_rerun_blueprint(rrb: Any, *, has_video: bool) -> Any:
    """Build a synchronized multi-pane Blueprint for Ghost-Arm inspection."""
    cam_tabs: list[Any] = [
        rrb.Spatial2DView(
            origin="world/camera",
            name="3D->2D Camera Projection",
        ),
    ]
    if has_video:
        cam_tabs.extend(
            [
                rrb.Spatial2DView(
                    origin="camera/ghost_overlay",
                    name="Ghost RGB Overlay",
                ),
                rrb.Horizontal(
                    rrb.Spatial2DView(origin="camera/ref_rgb", name="Ref RGB"),
                    rrb.Spatial2DView(origin="world/camera/rgb", name="Cand RGB"),
                    name="Side-by-Side RGB",
                ),
            ]
        )
    cam_tabs.append(
        rrb.Spatial2DView(
            origin="camera/visual_gap_heatmap",
            name="Visual Gap 8x8",
        )
    )

    left_col = rrb.Vertical(
        rrb.Spatial3DView(
            origin="world",
            name="3D Ghost-Arm Overlay (Cyan=Ref, Orange=Cand)",
        ),
        rrb.Tabs(*cam_tabs, name="Camera & Visual Gap"),
        row_shares=[0.62, 0.38],
    )

    right_col = rrb.Vertical(
        rrb.TimeSeriesView(
            origin="metrics/joint_abs_err_rad",
            name="Per-Joint Error |q_cand - q_ref| (rad)",
        ),
        rrb.TimeSeriesView(
            origin="metrics/tcp_error_mm",
            name="TCP Position Error & Divergence Threshold (mm)",
        ),
        rrb.TimeSeriesView(
            origin="metrics/contact_force_n",
            name="Normal Contact Force (N)",
        ),
        rrb.Tabs(
            rrb.TextDocumentView(
                origin="diagnostics/summary",
                name="Gap Attribution Summary",
            ),
            rrb.TextLogView(
                origin="diagnostics/events",
                name="Divergence & Slip Events",
            ),
            name="Diagnostics",
        ),
        row_shares=[0.28, 0.24, 0.22, 0.26],
    )

    return rrb.Blueprint(
        rrb.Horizontal(left_col, right_col, column_shares=[0.56, 0.44]),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(timeline="sim_time", state="expanded"),
    )


def _axes_triad_vectors(rotmat: np.ndarray, scale: float = 0.045) -> np.ndarray:
    """Return 3 column vectors [X, Y, Z] * scale for TCP frame visualization."""
    return (rotmat * scale).T


def _log_scene_to_stream(
    rec: Any,
    rr: Any,
    scene: ReplaySceneData,
    *,
    camera_fovy_deg: float = 45.0,
    include_video: bool = True,
    jpeg_quality: int = 85,
) -> tuple[bool, int]:
    """Log static geometry, camera extrinsics, synchronized frames, and curves to Rerun."""
    # 1. Static world coordinates, full trajectories, camera pose, and summary document.
    rec.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rec.log(
        "world/base_axes",
        rr.Arrows3D(
            origins=np.zeros((3, 3), dtype=np.float32),
            vectors=np.eye(3, dtype=np.float32) * 0.12,
            colors=[(239, 68, 68), (34, 197, 94), (59, 130, 246)],
            radii=0.003,
        ),
        static=True,
    )
    rec.log(
        "world/ref/tcp_trail",
        rr.LineStrips3D(
            [scene.ref_ee_pose[:, :3].astype(np.float32)],
            colors=[REF_TRAIL_RGBA],
            radii=0.0022,
        ),
        static=True,
    )
    rec.log(
        "world/cand/tcp_trail",
        rr.LineStrips3D(
            [scene.cand_ee_pose[:, :3].astype(np.float32)],
            colors=[CAND_TRAIL_RGBA],
            radii=0.0022,
        ),
        static=True,
    )
    if scene.ref_obj_pose is not None:
        rec.log(
            "world/ref/object_trail",
            rr.LineStrips3D(
                [scene.ref_obj_pose[:, :3].astype(np.float32)],
                colors=[(20, 184, 166, 150)],
                radii=0.0018,
            ),
            static=True,
        )
    if scene.cand_obj_pose is not None:
        rec.log(
            "world/cand/object_trail",
            rr.LineStrips3D(
                [scene.cand_obj_pose[:, :3].astype(np.float32)],
                colors=[(239, 68, 68, 150)],
                radii=0.0018,
            ),
            static=True,
        )

    # Decode video streams in single pass if requested and available.
    ref_frames: dict[int, np.ndarray] = {}
    cand_frames: dict[int, np.ndarray] = {}
    ref_fidxs: list[int] = []
    cand_fidxs: list[int] = []
    resolution: tuple[int, int] | None = None
    if include_video:
        ref_frames, ref_fidxs, res_ref = _decode_video_frames_single_pass(
            scene.ref.rgb_video_path,
            scene.ref.timestamp_s,
            scene.t_grid,
        )
        cand_frames, cand_fidxs, res_cand = _decode_video_frames_single_pass(
            scene.cand.rgb_video_path,
            scene.cand.timestamp_s - scene.cand_time_shift_s,
            scene.t_grid,
        )
        resolution = res_cand or res_ref

    has_video = bool(ref_frames or cand_frames)
    cam_w, cam_h = resolution if resolution is not None else (320, 240)

    # Calibrated camera extrinsics T_B_C (OpenCV RDF camera frame in Base world frame).
    t_b_c = np.asarray(scene.cand.meta.camera_extrinsics_4x4, dtype=np.float64)
    focal_px = float(cam_h) / (2.0 * math.tan(0.5 * math.radians(camera_fovy_deg)))
    rec.log(
        "world/camera",
        rr.Transform3D(
            translation=t_b_c[:3, 3].astype(np.float32),
            mat3x3=t_b_c[:3, :3].astype(np.float32),
        ),
        static=True,
    )
    rec.log(
        "world/camera",
        rr.Pinhole(
            resolution=[cam_w, cam_h],
            focal_length=[focal_px, focal_px],
            principal_point=[cam_w * 0.5, cam_h * 0.5],
            camera_xyz=rr.ViewCoordinates.RDF,
            image_plane_distance=0.14,
            color=(148, 163, 184, 200),
            line_width=0.0015,
        ),
        static=True,
    )

    # Static visual heatmap & diagnostic summary.
    rec.log(
        "camera/visual_gap_heatmap",
        rr.Image(_render_heatmap_rgb(scene.report.visual.spatial_heatmap_8x8)),
        static=True,
    )
    rec.log(
        "diagnostics/summary",
        rr.TextDocument(
            _build_summary_markdown(scene),
            media_type=rr.MediaType.MARKDOWN,
        ),
        static=True,
    )

    # Static time-series styling metadata.
    for j in range(6):
        rec.log(
            f"metrics/joint_abs_err_rad/J{j + 1}",
            rr.SeriesLines(colors=JOINT_SERIES_COLORS[j], names=f"J{j + 1}", widths=1.6),
            static=True,
        )
    rec.log(
        "metrics/joint_abs_err_rad/mean",
        rr.SeriesLines(colors=(255, 255, 255), names="mean", widths=2.4),
        static=True,
    )
    rec.log(
        "metrics/tcp_error_mm/ee_pos_err",
        rr.SeriesLines(colors=(251, 146, 60), names="TCP pos err (mm)", widths=2.2),
        static=True,
    )
    rec.log(
        "metrics/tcp_error_mm/divergence_threshold",
        rr.SeriesLines(
            colors=(239, 68, 68),
            names=f"Divergence thresh ({scene.divergence_thresh_mm:.0f} mm)",
            widths=1.2,
        ),
        static=True,
    )
    rec.log(
        "metrics/tcp_error_mm/first_divergence",
        rr.SeriesPoints(
            colors=(239, 68, 68),
            names="First divergence",
            marker_sizes=6.0,
        ),
        static=True,
    )
    rec.log(
        "metrics/contact_force_n/ref",
        rr.SeriesLines(colors=(34, 211, 238), names=f"Ref ({scene.ref.meta.engine})", widths=2.0),
        static=True,
    )
    rec.log(
        "metrics/contact_force_n/cand",
        rr.SeriesLines(
            colors=(251, 146, 60), names=f"Cand ({scene.cand.meta.engine})", widths=2.0
        ),
        static=True,
    )

    # 2. Per-step synchronized logging across 3D, 2D camera, and time-series plots.
    n_steps = len(scene.t_grid)
    video_logged = 0
    prev_ref_fidx = -1
    prev_cand_fidx = -1

    for k in range(n_steps):
        t_s = float(scene.t_grid[k])
        rec.set_time("sim_time", duration=t_s)
        rec.set_time("step_idx", sequence=k)

        # Articulated Ghost-Arm skeletons (if FK chain available)
        if scene.ref_link_positions is not None and scene.cand_link_positions is not None:
            ref_pts = scene.ref_link_positions[k].astype(np.float32)
            cand_pts = scene.cand_link_positions[k].astype(np.float32)
            rec.log(
                "world/ref/arm_links",
                rr.LineStrips3D([ref_pts], colors=[REF_COLOR_RGBA], radii=0.009),
            )
            rec.log(
                "world/ref/arm_joints",
                rr.Points3D(ref_pts, colors=[REF_COLOR_RGBA], radii=0.013),
            )
            rec.log(
                "world/cand/arm_links",
                rr.LineStrips3D([cand_pts], colors=[CAND_COLOR_RGBA], radii=0.0085),
            )
            rec.log(
                "world/cand/arm_joints",
                rr.Points3D(cand_pts, colors=[CAND_COLOR_RGBA], radii=0.012),
            )

        # Parallel-jaw gripper & TCP pose markers (always logged, even without FK)
        rec.log(
            "world/ref/gripper",
            rr.LineStrips3D(
                [scene.ref_gripper_jaws[k].astype(np.float32)],
                colors=[REF_COLOR_RGBA],
                radii=0.0055,
            ),
        )
        rec.log(
            "world/cand/gripper",
            rr.LineStrips3D(
                [scene.cand_gripper_jaws[k].astype(np.float32)],
                colors=[CAND_COLOR_RGBA],
                radii=0.0055,
            ),
        )

        ref_tcp_pos = scene.ref_ee_pose[k, :3]
        cand_tcp_pos = scene.cand_ee_pose[k, :3]
        ref_tcp_rot = quat_wxyz_to_rotmat(scene.ref_ee_pose[k, 3:7])
        cand_tcp_rot = quat_wxyz_to_rotmat(scene.cand_ee_pose[k, 3:7])
        rec.log(
            "world/ref/tcp_axes",
            rr.Arrows3D(
                origins=np.repeat(ref_tcp_pos[None, :], 3, axis=0).astype(np.float32),
                vectors=_axes_triad_vectors(ref_tcp_rot, 0.04).astype(np.float32),
                colors=[(239, 68, 68, 220), (34, 197, 94, 220), (59, 130, 246, 220)],
                radii=0.002,
            ),
        )
        rec.log(
            "world/cand/tcp_axes",
            rr.Arrows3D(
                origins=np.repeat(cand_tcp_pos[None, :], 3, axis=0).astype(np.float32),
                vectors=_axes_triad_vectors(cand_tcp_rot, 0.036).astype(np.float32),
                colors=[(251, 146, 60, 190)] * 3,
                radii=0.0018,
            ),
        )

        # Instantaneous TCP divergence vector
        tcp_err = float(scene.ee_pos_err_mm[k])
        diff_vec = (cand_tcp_pos - ref_tcp_pos).astype(np.float32)
        diverged = tcp_err > scene.divergence_thresh_mm
        rec.log(
            "world/diff/tcp_error_vector",
            rr.Arrows3D(
                origins=[ref_tcp_pos.astype(np.float32)],
                vectors=[diff_vec],
                colors=[DIFF_ALERT_RGBA if diverged else DIFF_OK_RGBA],
                radii=0.0035 if diverged else 0.002,
                labels=[f"dTCP {tcp_err:.1f} mm"] if diverged else None,
                show_labels=diverged,
            ),
        )

        # Object 6D Ghost overlay
        if scene.ref_obj_pose is not None:
            rec.log(
                "world/ref/object",
                rr.Boxes3D(
                    centers=[scene.ref_obj_pose[k, :3].astype(np.float32)],
                    half_sizes=[[0.022, 0.022, 0.022]],
                    quaternions=[rr.Quaternion(xyzw=_wxyz_to_xyzw(scene.ref_obj_pose[k, 3:7]))],
                    colors=[(20, 184, 166, 220)],
                    fill_mode=rr.components.FillMode.Solid,
                    labels=["Ref Obj"],
                    show_labels=False,
                ),
            )
        if scene.cand_obj_pose is not None:
            obj_slip = scene.obj_pos_err_mm is not None and float(scene.obj_pos_err_mm[k]) > 20.0
            rec.log(
                "world/cand/object",
                rr.Boxes3D(
                    centers=[scene.cand_obj_pose[k, :3].astype(np.float32)],
                    half_sizes=[[0.024, 0.024, 0.024]],
                    quaternions=[rr.Quaternion(xyzw=_wxyz_to_xyzw(scene.cand_obj_pose[k, 3:7]))],
                    colors=[(239, 68, 68, 190) if obj_slip else (251, 146, 60, 175)],
                    fill_mode=rr.components.FillMode.TransparentFillMajorWireframe,
                    labels=(
                        [f"SLIP {scene.obj_pos_err_mm[k]:.0f} mm"]
                        if obj_slip and scene.obj_pos_err_mm is not None
                        else ["Cand Obj"]
                    ),
                    show_labels=obj_slip,
                ),
            )

        # Video frames (deduplicated when telemetry Hz > video FPS)
        if has_video:
            r_idx = ref_fidxs[k] if k < len(ref_fidxs) else -1
            c_idx = cand_fidxs[k] if k < len(cand_fidxs) else -1
            ref_img = ref_frames.get(r_idx)
            cand_img = cand_frames.get(c_idx)
            changed = (r_idx != prev_ref_fidx) or (c_idx != prev_cand_fidx)
            if changed:
                if ref_img is not None:
                    rec.log(
                        "camera/ref_rgb",
                        rr.Image(ref_img).compress(jpeg_quality=jpeg_quality),
                    )
                if cand_img is not None:
                    rec.log(
                        "world/camera/rgb",
                        rr.Image(cand_img).compress(jpeg_quality=jpeg_quality),
                    )
                elif ref_img is not None:
                    rec.log(
                        "world/camera/rgb",
                        rr.Image(ref_img).compress(jpeg_quality=jpeg_quality),
                    )
                if ref_img is not None and cand_img is not None:
                    blend = _make_ghost_blend_frame(ref_img, cand_img)
                    rec.log(
                        "camera/ghost_overlay",
                        rr.Image(blend).compress(jpeg_quality=jpeg_quality),
                    )
                video_logged += 1
                prev_ref_fidx = r_idx
                prev_cand_fidx = c_idx

        # Per-joint error & TCP / contact time-series scalars
        for j in range(6):
            rec.log(f"metrics/joint_abs_err_rad/J{j + 1}", rr.Scalars(float(scene.joint_abs_err_rad[k, j])))
        rec.log("metrics/joint_abs_err_rad/mean", rr.Scalars(float(scene.mean_joint_abs_err_rad[k])))
        rec.log("metrics/tcp_error_mm/ee_pos_err", rr.Scalars(tcp_err))
        rec.log("metrics/tcp_error_mm/divergence_threshold", rr.Scalars(scene.divergence_thresh_mm))
        if scene.first_divergence_step == k:
            rec.log("metrics/tcp_error_mm/first_divergence", rr.Scalars(tcp_err))

        if np.isfinite(scene.ref_contact_force_n[k]):
            rec.log("metrics/contact_force_n/ref", rr.Scalars(float(scene.ref_contact_force_n[k])))
        if np.isfinite(scene.cand_contact_force_n[k]):
            rec.log("metrics/contact_force_n/cand", rr.Scalars(float(scene.cand_contact_force_n[k])))

    # 3. Log discrete annotated diagnostic events on the timeline.
    level_map = {
        "INFO": rr.TextLogLevel.INFO,
        "WARN": rr.TextLogLevel.WARN,
        "ERROR": rr.TextLogLevel.ERROR,
    }
    for ev in scene.events:
        rec.set_time("sim_time", duration=ev.time_s)
        rec.set_time("step_idx", sequence=ev.step_idx)
        rec.log(
            "diagnostics/events",
            rr.TextLog(ev.message, level=level_map.get(ev.severity, rr.TextLogLevel.INFO)),
        )

    return has_video, video_logged


def export_rerun_replay(
    ref_trace: str | Path | LoadedTrace,
    cand_trace: str | Path | LoadedTrace,
    out_rrd: str | Path,
    *,
    divergence_thresh_mm: float = 15.0,
    compensate_delay: bool = False,
    camera_fovy_deg: float = 45.0,
    include_video: bool = True,
    jpeg_quality: int = 85,
    feature_extractor: PatchFeatureExtractor | None = None,
) -> ReplayExportResult:
    """Headless offline export of a 3D Ghost-Arm comparison into a portable ``.rrd`` file."""
    rr, rrb = _import_rerun()
    scene = build_replay_scene(
        ref_trace,
        cand_trace,
        divergence_thresh_mm=divergence_thresh_mm,
        compensate_delay=compensate_delay,
        feature_extractor=feature_extractor,
    )
    out_path = Path(out_rrd).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    app_id = f"simdiff_replay_{scene.ref.meta.run_id}_vs_{scene.cand.meta.run_id}"
    rec = rr.RecordingStream(app_id)
    rec.save(out_path)
    try:
        has_video, video_logged = _log_scene_to_stream(
            rec,
            rr,
            scene,
            camera_fovy_deg=camera_fovy_deg,
            include_video=include_video,
            jpeg_quality=jpeg_quality,
        )
        blueprint = _build_rerun_blueprint(rrb, has_video=has_video)
        rec.send_blueprint(blueprint, make_active=True, make_default=True)
        rec.flush()
    finally:
        rec.disconnect()

    out_bytes = int(out_path.stat().st_size) if out_path.is_file() else 0
    return ReplayExportResult(
        mode="rrd",
        output_path=str(out_path),
        output_bytes=out_bytes,
        num_steps=len(scene.t_grid),
        duration_s=round(float(scene.t_grid[-1] - scene.t_grid[0]), 4),
        robot_id=scene.ref.meta.robot_id,
        has_articulated_fk=scene.kinematic_chain is not None,
        has_video=has_video,
        video_frames_logged=video_logged,
        visual_encoder=scene.report.visual.encoder_name,
        compensated_delay_ms=round(scene.cand_time_shift_s * 1000.0, 2),
        mean_joint_rmse_rad=round(float(np.mean(np.sqrt(np.mean(scene.joint_err_rad**2, axis=0)))), 5),
        ee_pos_rmse_mm=round(float(np.sqrt(np.mean(scene.ee_pos_err_mm**2))), 3),
        first_divergence_time_s=scene.first_divergence_time_s,
        slip_onset_time_s=scene.slip_onset_time_s,
        num_events=len(scene.events),
        attributed_causes=list(scene.report.attributed_causes),
    )


def spawn_rerun_replay(
    ref_trace: str | Path | LoadedTrace,
    cand_trace: str | Path | LoadedTrace,
    *,
    divergence_thresh_mm: float = 15.0,
    compensate_delay: bool = False,
    camera_fovy_deg: float = 45.0,
    include_video: bool = True,
    jpeg_quality: int = 85,
    feature_extractor: PatchFeatureExtractor | None = None,
) -> ReplayExportResult:
    """Stream Ghost-Arm replay directly into a local Rerun desktop viewer."""
    rr, rrb = _import_rerun()
    scene = build_replay_scene(
        ref_trace,
        cand_trace,
        divergence_thresh_mm=divergence_thresh_mm,
        compensate_delay=compensate_delay,
        feature_extractor=feature_extractor,
    )
    app_id = f"simdiff_replay_{scene.ref.meta.run_id}_vs_{scene.cand.meta.run_id}"
    rec = rr.RecordingStream(app_id)
    rec.spawn()
    has_video, video_logged = _log_scene_to_stream(
        rec,
        rr,
        scene,
        camera_fovy_deg=camera_fovy_deg,
        include_video=include_video,
        jpeg_quality=jpeg_quality,
    )
    rec.send_blueprint(_build_rerun_blueprint(rrb, has_video=has_video))
    rec.flush()

    return ReplayExportResult(
        mode="spawn",
        output_path=None,
        output_bytes=None,
        num_steps=len(scene.t_grid),
        duration_s=round(float(scene.t_grid[-1] - scene.t_grid[0]), 4),
        robot_id=scene.ref.meta.robot_id,
        has_articulated_fk=scene.kinematic_chain is not None,
        has_video=has_video,
        video_frames_logged=video_logged,
        visual_encoder=scene.report.visual.encoder_name,
        compensated_delay_ms=round(scene.cand_time_shift_s * 1000.0, 2),
        mean_joint_rmse_rad=round(float(np.mean(np.sqrt(np.mean(scene.joint_err_rad**2, axis=0)))), 5),
        ee_pos_rmse_mm=round(float(np.sqrt(np.mean(scene.ee_pos_err_mm**2))), 3),
        first_divergence_time_s=scene.first_divergence_time_s,
        slip_onset_time_s=scene.slip_onset_time_s,
        num_events=len(scene.events),
        attributed_causes=list(scene.report.attributed_causes),
    )


def serve_rerun_replay(
    ref_trace: str | Path | LoadedTrace,
    cand_trace: str | Path | LoadedTrace,
    *,
    bind_ip: str = "127.0.0.1",
    web_port: int = 9090,
    grpc_port: int = 9876,
    open_browser: bool = False,
    divergence_thresh_mm: float = 15.0,
    compensate_delay: bool = False,
    camera_fovy_deg: float = 45.0,
    include_video: bool = True,
    jpeg_quality: int = 85,
    feature_extractor: PatchFeatureExtractor | None = None,
) -> tuple[ReplayExportResult, str, Any]:
    """Host headless Rerun gRPC + Web Viewer for remote inspection (e.g. MacBook Air -> 5090).

    Returns ``(result, viewer_url, recording_stream)``; caller keeps process alive until interrupt.
    """
    rr, rrb = _import_rerun()
    scene = build_replay_scene(
        ref_trace,
        cand_trace,
        divergence_thresh_mm=divergence_thresh_mm,
        compensate_delay=compensate_delay,
        feature_extractor=feature_extractor,
    )
    app_id = f"simdiff_replay_{scene.ref.meta.run_id}_vs_{scene.cand.meta.run_id}"
    rec = rr.RecordingStream(app_id)
    server_uri = rec.serve_grpc(bind_ip=bind_ip, grpc_port=grpc_port)
    rr.serve_web_viewer(
        bind_ip=bind_ip,
        web_port=web_port,
        open_browser=open_browser,
        connect_to=server_uri,
    )
    has_video, video_logged = _log_scene_to_stream(
        rec,
        rr,
        scene,
        camera_fovy_deg=camera_fovy_deg,
        include_video=include_video,
        jpeg_quality=jpeg_quality,
    )
    rec.send_blueprint(_build_rerun_blueprint(rrb, has_video=has_video))
    rec.flush()

    display_host = "127.0.0.1" if bind_ip in {"0.0.0.0", "127.0.0.1"} else bind_ip
    viewer_url = f"http://{display_host}:{web_port}/?url={server_uri}"
    result = ReplayExportResult(
        mode="serve",
        output_path=viewer_url,
        output_bytes=None,
        num_steps=len(scene.t_grid),
        duration_s=round(float(scene.t_grid[-1] - scene.t_grid[0]), 4),
        robot_id=scene.ref.meta.robot_id,
        has_articulated_fk=scene.kinematic_chain is not None,
        has_video=has_video,
        video_frames_logged=video_logged,
        visual_encoder=scene.report.visual.encoder_name,
        compensated_delay_ms=round(scene.cand_time_shift_s * 1000.0, 2),
        mean_joint_rmse_rad=round(float(np.mean(np.sqrt(np.mean(scene.joint_err_rad**2, axis=0)))), 5),
        ee_pos_rmse_mm=round(float(np.sqrt(np.mean(scene.ee_pos_err_mm**2))), 3),
        first_divergence_time_s=scene.first_divergence_time_s,
        slip_onset_time_s=scene.slip_onset_time_s,
        num_events=len(scene.events),
        attributed_causes=list(scene.report.attributed_causes),
    )
    return result, viewer_url, rec
