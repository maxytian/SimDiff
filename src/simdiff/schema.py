"""SimDiff Trace v1 schema validation and Parquet + MP4 loader."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel, Field, field_validator

SIMDIFF_TRACE_SCHEMA_V1 = "simdiff.trace.v1"

TELEMETRY_REQUIRED_COLUMNS: tuple[str, ...] = (
    "step_idx",
    "timestamp_s",
    "q_cmd",
    "q_obs",
    "qd_obs",
    "ee_pose",
    "gripper_cmd",
    "gripper_obs",
    "contact_force_n",
    "shadow_blocked",
    "obj_pose_gt",
)


class TraceMetaV1(BaseModel):
    """Pydantic contract for ``traces/<run_id>/meta.json``."""

    schema_version: Literal["simdiff.trace.v1"] = SIMDIFF_TRACE_SCHEMA_V1
    run_id: str = Field(min_length=1)
    source_type: Literal["real", "sim"]
    engine: str = Field(min_length=1)
    robot_id: str = Field(min_length=1)
    task_id: str = Field(min_length=1)
    control_hz: float = Field(gt=0.0)
    policy_id: str = Field(min_length=1)
    success: bool
    failure_tag: str | None = None
    camera_extrinsics_4x4: list[list[float]]
    physics_params_hash: str = Field(min_length=7)
    notes: str = ""
    num_steps: int | None = None

    @field_validator("camera_extrinsics_4x4")
    @classmethod
    def _check_4x4(cls, mat: list[list[float]]) -> list[list[float]]:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
            raise ValueError("camera_extrinsics_4x4 must be a finite 4x4 matrix.")
        if not np.allclose(arr[3], [0.0, 0.0, 0.0, 1.0], atol=1e-4):
            raise ValueError("camera_extrinsics_4x4 bottom row must be [0, 0, 0, 1].")
        return mat


@dataclass
class LoadedTrace:
    """Validated in-memory representation of a SimDiff Trace v1 directory."""

    trace_dir: Path
    meta: TraceMetaV1
    step_idx: np.ndarray         # (T,) int32
    timestamp_s: np.ndarray      # (T,) float64
    q_cmd: np.ndarray            # (T, 6) float64
    q_obs: np.ndarray            # (T, 6) float64
    qd_obs: np.ndarray           # (T, 6) float64
    ee_pose: np.ndarray          # (T, 7) float64 [x, y, z, qw, qx, qy, qz]
    gripper_cmd: np.ndarray      # (T,) float64
    gripper_obs: np.ndarray      # (T,) float64
    contact_force_n: np.ndarray  # (T,) float64 (may contain NaN on sensorless hardware)
    shadow_blocked: np.ndarray   # (T,) bool
    obj_pose_gt: np.ndarray | None  # (T, 7) float64 or None
    tau_obs: np.ndarray | None      # (T, 6) float64 or None
    rgb_video_path: Path


class TraceInspectionReport(BaseModel):
    """Structured summary emitted by ``simdiff inspect``."""

    valid: bool
    trace_dir: str
    run_id: str
    source_type: str
    engine: str
    robot_id: str
    task_id: str
    num_steps: int
    duration_s: float
    measured_hz: float
    success: bool
    failure_tag: str | None
    peak_contact_force_n: float | None
    shadow_block_count: int
    has_obj_pose_gt: bool
    has_rgb_video: bool
    rgb_video_bytes: int


def _col_to_2d(col_pylist: list[Any], width: int, name: str) -> np.ndarray:
    arr = np.asarray(col_pylist, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != width:
        raise ValueError(f"Column '{name}' expected shape (T, {width}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Column '{name}' contains non-finite values.")
    return arr


def load_and_validate_trace(trace_dir: str | Path) -> LoadedTrace:
    """Strictly validate ``meta.json``, ``telemetry.parquet``, and ``rgb.mp4``."""
    tdir = Path(trace_dir).resolve()
    meta_path = tdir / "meta.json"
    pq_path = tdir / "telemetry.parquet"
    rgb_path = tdir / "rgb.mp4"

    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json in {tdir}")
    if not pq_path.is_file():
        raise FileNotFoundError(f"Missing telemetry.parquet in {tdir}")
    if not rgb_path.is_file():
        raise FileNotFoundError(f"Missing rgb.mp4 in {tdir}")

    meta = TraceMetaV1.model_validate_json(meta_path.read_text(encoding="utf-8"))
    table = pq.read_table(pq_path)
    missing = set(TELEMETRY_REQUIRED_COLUMNS) - set(table.column_names)
    if missing:
        raise ValueError(f"telemetry.parquet missing required columns: {sorted(missing)}")
    if table.num_rows < 2:
        raise ValueError(f"Trace must contain at least 2 steps, got {table.num_rows}.")

    data = table.to_pydict()
    step_idx = np.asarray(data["step_idx"], dtype=np.int32)
    ts = np.asarray(data["timestamp_s"], dtype=np.float64)
    if not np.all(np.diff(step_idx) > 0):
        raise ValueError("step_idx must be strictly monotonically increasing.")
    if not np.all(np.isfinite(ts)) or not np.all(np.diff(ts) >= 0.0):
        raise ValueError("timestamp_s must be finite and monotonically non-decreasing.")

    q_cmd = _col_to_2d(data["q_cmd"], 6, "q_cmd")
    q_obs = _col_to_2d(data["q_obs"], 6, "q_obs")
    qd_obs = _col_to_2d(data["qd_obs"], 6, "qd_obs")
    ee_pose = _col_to_2d(data["ee_pose"], 7, "ee_pose")

    q_norms = np.linalg.norm(ee_pose[:, 3:7], axis=1)
    if not np.allclose(q_norms, 1.0, atol=1e-2):
        raise ValueError("ee_pose[:, 3:7] must be unit quaternions [qw, qx, qy, qz].")

    g_cmd = np.asarray(data["gripper_cmd"], dtype=np.float64)
    g_obs = np.asarray(data["gripper_obs"], dtype=np.float64)
    c_force = np.asarray(data["contact_force_n"], dtype=np.float64)
    s_block = np.asarray(data["shadow_blocked"], dtype=bool)

    raw_obj = data["obj_pose_gt"]
    obj_gt: np.ndarray | None = None
    if any(v is not None for v in raw_obj) and all(v is not None for v in raw_obj):
        obj_gt = _col_to_2d(raw_obj, 7, "obj_pose_gt")

    tau_obs: np.ndarray | None = None
    if (
        "tau_obs" in data
        and any(v is not None for v in data["tau_obs"])
        and all(v is not None for v in data["tau_obs"])
    ):
        tau_obs = _col_to_2d(data["tau_obs"], 6, "tau_obs")

    return LoadedTrace(
        trace_dir=tdir,
        meta=meta,
        step_idx=step_idx,
        timestamp_s=ts,
        q_cmd=q_cmd,
        q_obs=q_obs,
        qd_obs=qd_obs,
        ee_pose=ee_pose,
        gripper_cmd=g_cmd,
        gripper_obs=g_obs,
        contact_force_n=c_force,
        shadow_blocked=s_block,
        obj_pose_gt=obj_gt,
        tau_obs=tau_obs,
        rgb_video_path=rgb_path,
    )


def inspect_trace(trace_dir: str | Path) -> TraceInspectionReport:
    """Validate a trace bundle and return a concise inspection report."""
    tr = load_and_validate_trace(trace_dir)
    dur = float(tr.timestamp_s[-1] - tr.timestamp_s[0])
    hz = (len(tr.timestamp_s) - 1) / dur if dur > 1e-9 else tr.meta.control_hz
    finite_cf = tr.contact_force_n[np.isfinite(tr.contact_force_n)]
    peak_cf = round(float(np.max(finite_cf)), 3) if len(finite_cf) > 0 else None

    return TraceInspectionReport(
        valid=True,
        trace_dir=str(tr.trace_dir),
        run_id=tr.meta.run_id,
        source_type=tr.meta.source_type,
        engine=tr.meta.engine,
        robot_id=tr.meta.robot_id,
        task_id=tr.meta.task_id,
        num_steps=len(tr.step_idx),
        duration_s=round(dur, 4),
        measured_hz=round(hz, 2),
        success=tr.meta.success,
        failure_tag=tr.meta.failure_tag,
        peak_contact_force_n=peak_cf,
        shadow_block_count=int(np.sum(tr.shadow_blocked)),
        has_obj_pose_gt=tr.obj_pose_gt is not None,
        has_rgb_video=tr.rgb_video_path.is_file(),
        rgb_video_bytes=int(tr.rgb_video_path.stat().st_size),
    )
