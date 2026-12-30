"""Three-channel Sim2Real / Sim2Sim gap diagnostics, statistical metrics, and HTML report."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Protocol

import numpy as np
from pydantic import BaseModel

from simdiff.schema import LoadedTrace, load_and_validate_trace


class PatchFeatureExtractor(Protocol):
    """Pluggable visual encoder protocol (default multiscale normalized patch; DINOv2 drop-in)."""

    def extract_grid(self, rgb_uint8: np.ndarray, grid_size: int = 8) -> np.ndarray:
        """Return L2-normalized patch embeddings of shape ``(grid_size, grid_size, D)``."""


class MultiscalePatchExtractor:
    """Zero-weight CPU-instant visual patch descriptor (color + Sobel gradient histogram)."""

    name: str = "multiscale"
    default_shift_threshold: float = 0.08

    def extract_grid(self, rgb_uint8: np.ndarray, grid_size: int = 8) -> np.ndarray:
        img = rgb_uint8.astype(np.float32) / 255.0
        h, w, _ = img.shape
        # Pad or crop cleanly to multiple of grid_size
        gh = max(1, h // grid_size)
        gw = max(1, w // grid_size)
        cropped = img[: gh * grid_size, : gw * grid_size]

        gx = np.zeros_like(cropped[..., 0])
        gy = np.zeros_like(cropped[..., 0])
        lum = 0.299 * cropped[..., 0] + 0.587 * cropped[..., 1] + 0.114 * cropped[..., 2]
        gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
        gy[1:-1, :] = lum[2:, :] - lum[:-2, :]

        feats = np.zeros((grid_size, grid_size, 8), dtype=np.float32)
        for r in range(grid_size):
            for c in range(grid_size):
                patch_rgb = cropped[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                patch_gx = gx[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                patch_gy = gy[r * gh : (r + 1) * gh, c * gw : (c + 1) * gw]
                vec = np.array(
                    [
                        float(np.mean(patch_rgb[..., 0])),
                        float(np.mean(patch_rgb[..., 1])),
                        float(np.mean(patch_rgb[..., 2])),
                        float(np.std(patch_rgb[..., 0])),
                        float(np.std(patch_rgb[..., 1])),
                        float(np.std(patch_rgb[..., 2])),
                        float(np.mean(np.abs(patch_gx))),
                        float(np.mean(np.abs(patch_gy))),
                    ],
                    dtype=np.float32,
                ) + 1e-4
                feats[r, c] = vec / np.linalg.norm(vec)
        return feats


class TemporalGapMetrics(BaseModel):
    """Channel 1: Control-loop latency & stiction deadzone diagnostics.

    Sign convention:
        ``relative_delay_ms > 0`` means ``cand`` lags behind ``ref`` by that many ms;
        ``relative_delay_ms < 0`` means ``cand`` leads ``ref``.
    """

    relative_delay_ms: float
    ref_cmd_to_obs_lag_ms: float
    cand_cmd_to_obs_lag_ms: float
    stiction_deadzone_diff_rad: float
    xcorr_peak_score: float


class DynamicsContactGapMetrics(BaseModel):
    """Channel 2: Joint tracking, Cartesian SE(3) divergence & contact/slip attribution."""

    joint_rmse_rad: list[float]
    mean_joint_rmse_rad: float
    max_joint_err_rad: float
    ee_pos_rmse_mm: float
    ee_rot_rmse_deg: float
    first_divergence_time_s: float | None
    obj_pos_rmse_mm: float | None
    ref_peak_contact_n: float | None
    cand_peak_contact_n: float | None
    contact_slip_mismatch: bool


class VisualGapMetrics(BaseModel):
    """Channel 3: Frame-aligned visual feature cosine distance & spatial 8x8 heatmap."""

    encoder_name: str = "multiscale"
    evaluated_frames: int
    mean_patch_cosine_dist: float
    max_patch_cosine_dist: float
    spatial_heatmap_8x8: list[list[float]]


class GapComparisonReport(BaseModel):
    """Complete SimDiff diagnostic output comparing Reference vs Candidate traces."""

    ref_run_id: str
    cand_run_id: str
    ref_engine: str
    cand_engine: str
    task_id: str
    ref_success: bool
    cand_success: bool
    outcome_match: bool
    temporal: TemporalGapMetrics
    dynamics: DynamicsContactGapMetrics
    visual: VisualGapMetrics
    attributed_causes: list[str]
    recommended_patches: list[str]


def _estimate_signal_lag_ms(
    sig_lead: np.ndarray,
    sig_follow: np.ndarray,
    dt_s: float,
    max_lag_ms: float = 160.0,
) -> tuple[float, float]:
    """Sub-sample parabolic cross-correlation lag estimator (returns lag_ms, peak_corr).

    Positive ``lag_ms`` means ``sig_follow`` lags behind ``sig_lead``.
    """
    max_k = min(len(sig_lead) // 3, max(1, round((max_lag_ms * 1e-3) / max(1e-6, dt_s))))

    lags = list(range(-max_k, max_k + 1))
    scores = np.zeros(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        if lag >= 0:
            s_a = sig_lead[: len(sig_lead) - lag] if lag > 0 else sig_lead
            s_b = sig_follow[lag:]
        else:
            k = -lag
            s_a = sig_lead[k:]
            s_b = sig_follow[: len(sig_follow) - k]
        s_a = s_a - np.mean(s_a, axis=0, keepdims=True)
        s_b = s_b - np.mean(s_b, axis=0, keepdims=True)
        denom = np.linalg.norm(s_a) * np.linalg.norm(s_b) + 1e-12
        scores[idx] = float(np.sum(s_a * s_b) / denom)

    best_i = int(np.argmax(scores))
    sub = 0.0
    if 0 < best_i < len(lags) - 1:
        y0, y1, y2 = scores[best_i - 1], scores[best_i], scores[best_i + 1]
        d = y0 - 2.0 * y1 + y2
        if d < -1e-12:
            sub = float(np.clip(0.5 * (y0 - y2) / d, -0.5, 0.5))

    lag_steps = lags[best_i] + sub
    lag_ms = round(float(lag_steps * dt_s * 1000.0), 2)
    return (0.0 if lag_ms == 0.0 else lag_ms), round(float(scores[best_i]), 4)


def _quat_geodesic_deg(q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    """Geodesic SO(3) angle [deg] for batches of wxyz unit quaternions (handles q vs -q)."""
    dots = np.abs(np.sum(q_a * q_b, axis=1))
    dots = np.clip(dots, 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def _resample_2d(ts_src: np.ndarray, vals_src: np.ndarray, ts_grid: np.ndarray) -> np.ndarray:
    out = np.zeros((len(ts_grid), vals_src.shape[1]), dtype=np.float64)
    for col in range(vals_src.shape[1]):
        out[:, col] = np.interp(ts_grid, ts_src, vals_src[:, col])
    return out


def _frame_timestamps(n_frames: int, trace_ts: np.ndarray) -> np.ndarray:
    """Map video frame indices ``[0, n_frames)`` onto the trace's telemetry timeline."""
    if n_frames <= 0:
        return np.empty((0,), dtype=np.float64)
    if n_frames == len(trace_ts):
        return trace_ts.astype(np.float64, copy=False)
    if n_frames == 1:
        return np.array([float(trace_ts[0])], dtype=np.float64)
    return np.linspace(float(trace_ts[0]), float(trace_ts[-1]), n_frames, dtype=np.float64)


def _count_video_frames(video_path: Path) -> int:
    try:
        import cv2
    except ImportError:
        return 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    count = 0
    try:
        while cap.grab():
            count += 1
    finally:
        cap.release()
    return count


def _read_video_frames_at_indices(video_path: Path, target_indices: list[int]) -> list[np.ndarray]:
    if not target_indices:
        return []
    try:
        import cv2
    except ImportError:
        return []
    needed = set(target_indices)
    max_idx = max(needed)
    decoded: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        idx = 0
        while idx <= max_idx and cap.grab():
            if idx in needed:
                ok, bgr = cap.retrieve()
                if ok and bgr is not None:
                    decoded[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()
    return [decoded[i] for i in target_indices if i in decoded]


def _read_aligned_video_frames(
    ref: LoadedTrace,
    cand: LoadedTrace,
    t_start: float,
    t_end: float,
    max_samples: int = 12,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Sample RGB frames from ``ref`` and ``cand`` aligned by telemetry timestamps in ``[t_start, t_end]``."""
    n_ref = _count_video_frames(ref.rgb_video_path)
    n_cand = _count_video_frames(cand.rgb_video_path)
    if n_ref == 0 or n_cand == 0:
        return [], []

    ts_ref = _frame_timestamps(n_ref, ref.timestamp_s)
    ts_cand = _frame_timestamps(n_cand, cand.timestamp_s)

    in_ref = int(np.sum((ts_ref >= t_start - 1e-9) & (ts_ref <= t_end + 1e-9)))
    in_cand = int(np.sum((ts_cand >= t_start - 1e-9) & (ts_cand <= t_end + 1e-9)))
    n_samples = min(max_samples, max(1, min(in_ref, in_cand)))
    sample_times = (
        np.array([t_start], dtype=np.float64)
        if n_samples == 1 or t_end <= t_start
        else np.linspace(t_start, t_end, n_samples, dtype=np.float64)
    )

    ref_idxs = [int(np.argmin(np.abs(ts_ref - t))) for t in sample_times]
    cand_idxs = [int(np.argmin(np.abs(ts_cand - t))) for t in sample_times]
    return (
        _read_video_frames_at_indices(ref.rgb_video_path, ref_idxs),
        _read_video_frames_at_indices(cand.rgb_video_path, cand_idxs),
    )


def _format_latency_patch(ref: LoadedTrace, cand: LoadedTrace, relative_delay_ms: float) -> str:
    """Build sign-consistent delay patch advice.

    Recall: ``relative_delay_ms > 0`` means ``cand`` lags behind ``ref``.
    """
    if ref.meta.source_type == "sim" and cand.meta.source_type == "real":
        return (
            f"Adjust PhysicsConfig.control_delay_ms on '{ref.meta.engine}' by "
            f"{relative_delay_ms:+.1f} ms to match real trace "
            f"(cand lags ref by {relative_delay_ms:+.1f} ms)."
        )
    if ref.meta.source_type == "real" and cand.meta.source_type == "sim":
        return (
            f"Adjust PhysicsConfig.control_delay_ms on '{cand.meta.engine}' by "
            f"{-relative_delay_ms:+.1f} ms to match real trace "
            f"(cand lags ref by {relative_delay_ms:+.1f} ms)."
        )
    if ref.meta.source_type == "sim" and cand.meta.source_type == "sim":
        return (
            f"Align PhysicsConfig.control_delay_ms between '{ref.meta.engine}' and "
            f"'{cand.meta.engine}': adjust '{ref.meta.engine}' by {relative_delay_ms:+.1f} ms "
            f"or '{cand.meta.engine}' by {-relative_delay_ms:+.1f} ms "
            f"(cand lags ref by {relative_delay_ms:+.1f} ms)."
        )
    return (
        f"Measured {relative_delay_ms:+.1f} ms inter-trace lag between real runs "
        "(cand relative to ref); verify control-loop timing and timestamp sync."
    )


def compare_traces(
    ref_trace: str | Path | LoadedTrace,
    cand_trace: str | Path | LoadedTrace,
    *,
    divergence_thresh_mm: float = 15.0,
    feature_extractor: PatchFeatureExtractor | None = None,
    visual_shift_thresh: float | None = None,
) -> GapComparisonReport:
    """Run three-channel SimDiff diagnostics comparing Reference vs Candidate traces."""
    ref = ref_trace if isinstance(ref_trace, LoadedTrace) else load_and_validate_trace(ref_trace)
    cand = (
        cand_trace if isinstance(cand_trace, LoadedTrace) else load_and_validate_trace(cand_trace)
    )

    t_start = max(float(ref.timestamp_s[0]), float(cand.timestamp_s[0]))
    t_end = min(float(ref.timestamp_s[-1]), float(cand.timestamp_s[-1]))
    if t_end <= t_start:
        raise ValueError(
            f"Reference [{ref.timestamp_s[0]:.4f}, {ref.timestamp_s[-1]:.4f}] and candidate "
            f"[{cand.timestamp_s[0]:.4f}, {cand.timestamp_s[-1]:.4f}] have no overlapping "
            "timestamp window."
        )
    hz = max(ref.meta.control_hz, cand.meta.control_hz)
    n_grid = max(4, round((t_end - t_start) * hz) + 1)
    t_grid = np.linspace(t_start, t_end, n_grid)
    dt_grid = float(t_grid[1] - t_grid[0])

    ref_q = _resample_2d(ref.timestamp_s, ref.q_obs, t_grid)
    cand_q = _resample_2d(cand.timestamp_s, cand.q_obs, t_grid)
    ref_qd = _resample_2d(ref.timestamp_s, ref.qd_obs, t_grid)
    cand_qd = _resample_2d(cand.timestamp_s, cand.qd_obs, t_grid)
    ref_qcmd = _resample_2d(ref.timestamp_s, ref.q_cmd, t_grid)
    cand_qcmd = _resample_2d(cand.timestamp_s, cand.q_cmd, t_grid)

    # Channel 1: Temporal & Deadzone
    rel_delay_ms, peak_corr = _estimate_signal_lag_ms(ref_qd, cand_qd, dt_grid)
    ref_lag_ms, _ = _estimate_signal_lag_ms(
        np.gradient(ref_qcmd, dt_grid, axis=0), ref_qd, dt_grid
    )
    cand_lag_ms, _ = _estimate_signal_lag_ms(
        np.gradient(cand_qcmd, dt_grid, axis=0), cand_qd, dt_grid
    )

    ref_still = np.abs(ref_qd) < 0.015
    cand_still = np.abs(cand_qd) < 0.015
    ref_dz = float(np.median(np.abs(ref_qcmd - ref_q)[ref_still])) if np.any(ref_still) else 0.0
    cand_dz = (
        float(np.median(np.abs(cand_qcmd - cand_q)[cand_still])) if np.any(cand_still) else 0.0
    )

    temporal = TemporalGapMetrics(
        relative_delay_ms=rel_delay_ms,
        ref_cmd_to_obs_lag_ms=ref_lag_ms,
        cand_cmd_to_obs_lag_ms=cand_lag_ms,
        stiction_deadzone_diff_rad=round(cand_dz - ref_dz, 5),
        xcorr_peak_score=peak_corr,
    )

    # Channel 2: Kinematics, Dynamics & Contact
    q_diff = cand_q - ref_q
    joint_rmse = np.sqrt(np.mean(q_diff**2, axis=0))

    ref_ee = _resample_2d(ref.timestamp_s, ref.ee_pose, t_grid)
    cand_ee = _resample_2d(cand.timestamp_s, cand.ee_pose, t_grid)
    ee_dist_mm = np.linalg.norm(cand_ee[:, :3] - ref_ee[:, :3], axis=1) * 1000.0
    ee_pos_rmse_mm = float(np.sqrt(np.mean(ee_dist_mm**2)))

    ref_quat = ref_ee[:, 3:7] / np.linalg.norm(ref_ee[:, 3:7], axis=1, keepdims=True)
    cand_quat = cand_ee[:, 3:7] / np.linalg.norm(cand_ee[:, 3:7], axis=1, keepdims=True)
    ee_rot_deg = _quat_geodesic_deg(ref_quat, cand_quat)
    ee_rot_rmse_deg = float(np.sqrt(np.mean(ee_rot_deg**2)))

    div_idxs = np.where(ee_dist_mm > divergence_thresh_mm)[0]
    first_div_s = round(float(t_grid[int(div_idxs[0])]), 4) if len(div_idxs) > 0 else None

    obj_rmse_mm: float | None = None
    obj_z_drop_mismatch = False
    if ref.obj_pose_gt is not None and cand.obj_pose_gt is not None:
        ref_obj = _resample_2d(ref.timestamp_s, ref.obj_pose_gt, t_grid)
        cand_obj = _resample_2d(cand.timestamp_s, cand.obj_pose_gt, t_grid)
        obj_dist_mm = np.linalg.norm(cand_obj[:, :3] - ref_obj[:, :3], axis=1) * 1000.0
        obj_rmse_mm = round(float(np.sqrt(np.mean(obj_dist_mm**2))), 3)
        if float(np.max(ref_obj[:, 2]) - np.max(cand_obj[:, 2])) > 0.035:
            obj_z_drop_mismatch = True

    ref_cf = ref.contact_force_n[np.isfinite(ref.contact_force_n)]
    cand_cf = cand.contact_force_n[np.isfinite(cand.contact_force_n)]
    ref_peak_cf = round(float(np.max(ref_cf)), 3) if len(ref_cf) > 0 else None
    cand_peak_cf = round(float(np.max(cand_cf)), 3) if len(cand_cf) > 0 else None

    force_mismatch = False
    if ref_peak_cf is not None and cand_peak_cf is not None:
        hi = max(ref_peak_cf, cand_peak_cf)
        lo = min(ref_peak_cf, cand_peak_cf)
        if hi > 2.0 and lo < 0.45 * hi:
            force_mismatch = True

    slip_mismatch = bool(
        obj_z_drop_mismatch or force_mismatch or (ref.meta.success != cand.meta.success)
    )

    dynamics = DynamicsContactGapMetrics(
        joint_rmse_rad=[round(float(x), 5) for x in joint_rmse],
        mean_joint_rmse_rad=round(float(np.mean(joint_rmse)), 5),
        max_joint_err_rad=round(float(np.max(np.abs(q_diff))), 5),
        ee_pos_rmse_mm=round(ee_pos_rmse_mm, 3),
        ee_rot_rmse_deg=round(ee_rot_rmse_deg, 3),
        first_divergence_time_s=first_div_s,
        obj_pos_rmse_mm=obj_rmse_mm,
        ref_peak_contact_n=ref_peak_cf,
        cand_peak_contact_n=cand_peak_cf,
        contact_slip_mismatch=slip_mismatch,
    )

    # Channel 3: Timestamp-Aligned Visual Feature Cosine Distance
    extractor = feature_extractor or MultiscalePatchExtractor()
    encoder_name = str(getattr(extractor, "name", type(extractor).__name__))
    eff_visual_thresh = (
        float(visual_shift_thresh)
        if visual_shift_thresh is not None
        else float(getattr(extractor, "default_shift_threshold", 0.08))
    )
    f_ref, f_cand = _read_aligned_video_frames(ref, cand, t_start, t_end)
    n_vis = min(len(f_ref), len(f_cand))

    heatmap = np.zeros((8, 8), dtype=np.float64)
    if n_vis > 0:
        batch_fn = getattr(extractor, "extract_grid_batch", None)
        if callable(batch_fn):
            e_ref = np.asarray(batch_fn(f_ref[:n_vis], grid_size=8), dtype=np.float64)
            e_cand = np.asarray(batch_fn(f_cand[:n_vis], grid_size=8), dtype=np.float64)
            cos_sim = np.sum(e_ref * e_cand, axis=-1)
            heatmap = np.mean(np.clip(1.0 - cos_sim, 0.0, 2.0), axis=0)
        else:
            for k in range(n_vis):
                e1 = extractor.extract_grid(f_ref[k], grid_size=8)
                e2 = extractor.extract_grid(f_cand[k], grid_size=8)
                cos_sim = np.sum(e1 * e2, axis=-1)
                heatmap += np.clip(1.0 - cos_sim, 0.0, 2.0)
            heatmap /= n_vis

    visual = VisualGapMetrics(
        encoder_name=encoder_name,
        evaluated_frames=n_vis,
        mean_patch_cosine_dist=round(float(np.mean(heatmap)), 5),
        max_patch_cosine_dist=round(float(np.max(heatmap)), 5),
        spatial_heatmap_8x8=[[round(float(v), 4) for v in row] for row in heatmap],
    )

    # Root-cause attribution & actionable Auto-SysID recommendations
    causes: list[str] = []
    recs: list[str] = []
    if abs(temporal.relative_delay_ms) >= 18.0:
        causes.append("control_latency_mismatch")
        recs.append(_format_latency_patch(ref, cand, temporal.relative_delay_ms))
    if dynamics.ee_pos_rmse_mm >= 10.0 or abs(temporal.stiction_deadzone_diff_rad) >= 0.008:
        causes.append("joint_pd_or_stiction_mismatch")
        recs.append(
            "Run Auto-SysID on joint_kp/joint_kd, joint_armature, and joint_frictionloss."
        )
    if dynamics.contact_slip_mismatch:
        causes.append("contact_friction_or_grasp_slip_mismatch")
        recs.append(
            "Calibrate object_friction / torsional_friction (condim=6) and gripper_kp clamping force."
        )
    eff_max_patch_thresh = getattr(extractor, "default_max_patch_threshold", None)
    visual_shifted = visual.mean_patch_cosine_dist >= eff_visual_thresh or (
        visual_shift_thresh is None
        and eff_max_patch_thresh is not None
        and visual.max_patch_cosine_dist >= float(eff_max_patch_thresh)
    )
    if visual_shifted:
        causes.append("visual_domain_shift")
        recs.append(
            "Verify camera_extrinsics_4x4 alignment and expand lighting/color Domain Randomization."
        )
    if not causes:
        causes.append("aligned_within_tolerance")
        recs.append("Traces match closely across latency, kinematics, contact, and visual channels.")

    return GapComparisonReport(
        ref_run_id=ref.meta.run_id,
        cand_run_id=cand.meta.run_id,
        ref_engine=ref.meta.engine,
        cand_engine=cand.meta.engine,
        task_id=ref.meta.task_id,
        ref_success=ref.meta.success,
        cand_success=cand.meta.success,
        outcome_match=(ref.meta.success == cand.meta.success),
        temporal=temporal,
        dynamics=dynamics,
        visual=visual,
        attributed_causes=causes,
        recommended_patches=recs,
    )


def wilson_ci_95(successes: int, trials: int) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for binomial evaluation trials."""
    if trials <= 0:
        return (0.0, 0.0)
    z = 1.959964
    p = successes / trials
    z2_n = (z * z) / trials
    denom = 1.0 + z2_n
    center = (p + 0.5 * z2_n) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / trials + (z2_n / (4.0 * trials)))) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling (matches scipy.stats.rankdata)."""
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    n = len(arr)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return ranks


def compute_sim_real_correlation(
    sim_rates: list[float],
    real_rates: list[float],
) -> dict[str, float]:
    """Compute Pearson linear r and Spearman rank rho (with tie average ranks) across checkpoints."""
    s = np.asarray(sim_rates, dtype=np.float64)
    r = np.asarray(real_rates, dtype=np.float64)
    if len(s) != len(r) or len(s) < 2:
        raise ValueError("Need at least 2 paired checkpoint rates.")

    s_c = s - np.mean(s)
    r_c = r - np.mean(r)
    denom = float(np.linalg.norm(s_c) * np.linalg.norm(r_c))
    pearson = float(np.sum(s_c * r_c) / denom) if denom > 1e-12 else 0.0

    s_rank = _average_ranks(s)
    r_rank = _average_ranks(r)
    sr_c = s_rank - np.mean(s_rank)
    rr_c = r_rank - np.mean(r_rank)
    r_denom = float(np.linalg.norm(sr_c) * np.linalg.norm(rr_c))
    spearman = float(np.sum(sr_c * rr_c) / r_denom) if r_denom > 1e-12 else 0.0

    return {"pearson_r": round(pearson, 4), "spearman_rho": round(spearman, 4)}


def render_comparison_html(report: GapComparisonReport) -> str:
    """Render a zero-dependency standalone CI HTML diagnostic dashboard."""
    badges = "".join(
        f'<span style="background:#1e293b;border:1px solid #3b82f6;padding:3px 9px;'
        f'border-radius:999px;font-size:12px;margin-right:6px;">{c}</span>'
        for c in report.attributed_causes
    )
    recs_html = "".join(f"<li>{r}</li>" for r in report.recommended_patches)
    cells = ""
    for row in report.visual.spatial_heatmap_8x8:
        for val in row:
            alpha = min(0.92, max(0.08, val * 4.5))
            cells += (
                f'<div style="background:rgba(239,68,68,{alpha:.2f});height:24px;'
                f'border-radius:3px;display:flex;align-items:center;justify-content:center;'
                f'font-size:10px;font-family:monospace;">{val:.2f}</div>'
            )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>SimDiff Report: {report.ref_run_id} vs {report.cand_run_id}</title>
<style>
  body {{ margin:0; padding:24px; background:#0f1117; color:#e6e9f0; font-family:system-ui,sans-serif; }}
  .wrap {{ max-width:960px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
  .card {{ background:#171a23; border:1px solid #2a3040; border-radius:10px; padding:16px; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
  .kpi {{ font-size:22px; font-weight:700; font-family:monospace; color:#3b82f6; }}
  .lbl {{ font-size:12px; color:#9aa3b2; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="lbl">SimDiff CI Verification Report · Task: {report.task_id}</div>
      <h2 style="margin:6px 0;">{report.ref_run_id} ({report.ref_engine}) vs {report.cand_run_id} ({report.cand_engine})</h2>
      <div style="margin-top:8px;">{badges}</div>
    </div>
    <div class="grid3">
      <div class="card">
        <div class="lbl">1. Temporal Latency Gap</div>
        <div class="kpi">{report.temporal.relative_delay_ms:+.1f} ms</div>
        <div class="lbl">Deadzone Δ: {report.temporal.stiction_deadzone_diff_rad:+.4f} rad | XCorr: {report.temporal.xcorr_peak_score:.3f}</div>
      </div>
      <div class="card">
        <div class="lbl">2. Cartesian TCP &amp; Contact Gap</div>
        <div class="kpi">{report.dynamics.ee_pos_rmse_mm:.2f} mm</div>
        <div class="lbl">Rot RMSE: {report.dynamics.ee_rot_rmse_deg:.2f}° | Slip Mismatch: {report.dynamics.contact_slip_mismatch}</div>
      </div>
      <div class="card">
        <div class="lbl">3. Visual Patch Cosine Gap ({report.visual.encoder_name})</div>
        <div class="kpi">{report.visual.mean_patch_cosine_dist:.4f}</div>
        <div class="lbl">Max Patch Dist: {report.visual.max_patch_cosine_dist:.4f} ({report.visual.evaluated_frames} frames)</div>
      </div>
    </div>
    <div class="card">
      <div class="lbl" style="margin-bottom:8px;">Visual Domain Shift 8x8 Spatial Heatmap ({report.visual.encoder_name})</div>
      <div style="display:grid;grid-template-columns:repeat(8,1fr);gap:4px;">{cells}</div>
    </div>
    <div class="card">
      <div class="lbl">Recommended Auto-SysID &amp; DR Patches</div>
      <ul style="margin:8px 0 0 18px;font-size:13.5px;line-height:1.6;">{recs_html}</ul>
    </div>
  </div>
</body>
</html>"""
