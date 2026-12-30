# SimDiff

**SimDiff** is an engine-agnostic **Sim2Real & Sim2Sim Interactive Verifier, 3-Channel Gap Attribution, and Auto-SysID Toolkit** built around the standardized `SimDiff Trace v1` contract (`meta.json` + `telemetry.parquet` + `rgb.mp4`).

> **Positioning**: Inspired by Google's `mjlab` philosophy—zero bespoke C++ simulator lock-in, single-file reproducible telemetry bundles, and instant zero-hardware CLI diagnostics (`simdiff demo`).

## Core Capabilities (v0.1.0 — Week 1 Foundation)

1. **`SimDiff Trace v1` Contract & Strict Schema Validator (`simdiff.schema`)**
   - Engine-agnostic telemetry verification across MuJoCo, Isaac Lab, and physical hardware (e.g., Seeed B601-RS + Orbbec Gemini 2).
   - Enforces required PyArrow/Parquet columns (`step_idx`, `timestamp_s`, `q_cmd`, `q_obs`, `qd_obs`, `ee_pose`, `gripper_cmd`, `gripper_obs`, `contact_force_n`, `shadow_blocked`, optional `obj_pose_gt`), `4x4` OpenCV camera extrinsics (`T_B_C`), and video stream presence.
2. **Three-Channel Sim2Real / Sim2Sim Gap Attribution (`simdiff.diagnostics`)**
   - **Channel 1 — Temporal & Action Latency**: Sub-sample parabolic cross-correlation between `qd_obs` trajectories to estimate relative lag in milliseconds (`relative_delay_ms`, positive when `cand` lags `ref`) plus stiction deadzone drift.
   - **Channel 2 — Kinematics, Dynamics & Contact Mechanics**: Per-joint RMSE, joint peak overshoot ratio, Cartesian TCP `ee_pose` 3D RMSE (`mm`), normal contact force shortfall, and grasp-slip divergence timestamp detection.
   - **Channel 3 — Visual Sim2Real Gap**: Pluggable `PatchFeatureExtractor` protocol (`simdiff.vision`) supporting both the zero-weight CPU `MultiscalePatchExtractor` and optional pretrained **`DINOv2PatchExtractor`** (`[dinov2]` extra, `timm` / `torch.hub` backends, batched CUDA/MPS/CPU inference) producing spatial 8×8 cosine distance heatmaps.
3. **3D Ghost-Arm Overlay Replay (`simdiff.kinematics`, `simdiff.replay`, optional `[viz]`)**
   - Pure-NumPy analytic forward kinematics (`seeed_b601_rs` built-in preset, `<0.001 mm` vs MuJoCo TCP; automatic TCP + parallel-jaw fallback for arbitrary `robot_id`).
   - Synchronized Rerun multi-panel Blueprint overlaying Reference (cyan) vs Candidate Ghost (orange) 3D arms, TCP/object trails, calibrated camera frustum (`camera_extrinsics_4x4` OpenCV $T_{B,C}$), RGB overlay + 8×8 visual heatmap, per-joint error curves, first divergence marker, normal contact force, and slip/safety events.
   - Supports headless `.rrd` export (`--out`), local desktop viewer (`--spawn`), remote headless Web Viewer (`--serve`), and `--compensate-delay` to visually isolate residual dynamics/contact gaps.
4. **Cross-Engine Sim2Sim Batch Aggregation & Statistical Benchmark Reports (`simdiff.batch`)**
   - **`simdiff compare-batch`**: Pairs multi-episode trace folders or manifests (e.g. MuJoCo vs Isaac Lab, or Sim vs Real across `in_dist` / `ood` splits), computes Wilson 95% CIs, outcome agreement & confusion matrix, mean/median/P95 error distributions, root-cause frequency ranking, aggregated 8×8 visual heatmap, and Top-K worst cases with ready-to-run `simdiff replay` commands in a zero-CDN standalone HTML report.
   - **`simdiff eval-report`**: Computes exact **Wilson Score 95% Confidence Intervals** (`wilson_ci_95`) for controlled real-robot ablations and **Sim-vs-Real Correlation** (`compute_sim_real_correlation`: Pearson $r$ & Spearman $\rho$) with inline SVG 2D-CI scatter plots and ablation bar charts.

## Quickstart (Zero Hardware Required)

```bash
# Install in editable mode (add `viz` for Rerun 3D Ghost-Arm replay, `dinov2` for semantic visual channel)
pip install -e ".[vision,viz,dinov2,dev]"

# 1. Run instant zero-hardware Sim2Real gap attribution demo (+66.7ms lag + mid-flight grasp slip)
simdiff demo --work-dir outputs/demo_run

# 2. Validate any SimDiff Trace v1 bundle
simdiff inspect outputs/demo_run/sim_nominal

# 3. Compare two traces (Sim vs Real, or MuJoCo vs Isaac Lab) and export HTML CI report
simdiff compare outputs/demo_run/sim_nominal outputs/demo_run/real_rollout_slip \
  --out-json outputs/demo_run/gap_report.json \
  --out-html outputs/demo_run/gap_report.html

# 3b. Compare with pretrained DINOv2 semantic visual channel (CUDA / MPS / CPU auto-detected)
simdiff compare outputs/demo_run/sim_nominal outputs/demo_run/real_rollout_slip \
  --vision-encoder dinov2 --dinov2-model dinov2_vits14 \
  --out-html outputs/demo_run/gap_report_dinov2.html

# 4. Export headless 3D Ghost-Arm Rerun recording (.rrd) for local or remote MacBook inspection
simdiff replay outputs/demo_run/sim_nominal outputs/demo_run/real_rollout_slip \
  --out outputs/demo_run/ghost_replay.rrd

# 5. Shift candidate by estimated Ch1 delay to verify residual contact/dynamics gap
simdiff replay outputs/demo_run/sim_nominal outputs/demo_run/real_rollout_slip \
  --compensate-delay --out outputs/demo_run/ghost_delay_aligned.rrd

# 6. Cross-Engine Sim2Sim batch comparison (e.g. MuJoCo vs Isaac Lab directories or --manifest)
simdiff compare-batch traces/mujoco_batch traces/isaac_lab_batch \
  --vision-encoder dinov2 \
  --out-json traces/s2s_batch_report.json \
  --out-html traces/s2s_batch_report.html

# 7. Multi-checkpoint Sim-Real correlation scatter & Wilson 95% CI ablation HTML report
simdiff eval-report eval_summary.json \
  --out-json outputs/eval_report.json \
  --out-html outputs/eval_report.html
```

## `SimDiff Trace v1` Bundle Layout

```text
trace_run_001/
├── meta.json           # schema_version="simdiff.trace.v1", engine, task_id, T_B_C, physics_params_hash
├── telemetry.parquet   # Fixed-rate 30 Hz joint/TCP/contact/safety time-series
├── rgb.mp4             # Third-person calibrated RGB stream
└── wrist.mp4           # Optional eye-in-hand RGB stream
```

## Documentation

See [`docs/ARCHITECTURE_AND_DEV_GUIDE.md`](docs/ARCHITECTURE_AND_DEV_GUIDE.md) for the mathematical formulations and pipeline architecture, [`docs/DEVLOG_W2_GHOST_ARM_REPLAY.md`](docs/DEVLOG_W2_GHOST_ARM_REPLAY.md) for Week 2 3D Ghost-Arm replay, [`docs/ISSUE_W3_DINOV2_VISUAL_CHANNEL.md`](docs/ISSUE_W3_DINOV2_VISUAL_CHANNEL.md) for Week 3 DINOv2 benchmarking, and [`docs/ISSUE_W3_BATCH_SIM2SIM_BENCHMARK_REPORT.md`](docs/ISSUE_W3_BATCH_SIM2SIM_BENCHMARK_REPORT.md) for Week 3 Cross-Engine batch & Sim-Real benchmark reporting.
