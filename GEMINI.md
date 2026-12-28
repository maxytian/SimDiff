# SimDiff Repository Rules

- Keep core `simdiff` engine-agnostic with ZERO hard runtime dependencies on MuJoCo, Isaac Sim/Lab, ROS, or hardware SDKs. Put Rerun/Viser/PyTorch/DINOv2 under optional extras.
- Preserve strict `SimDiff Trace v1` schema validation (`wxyz` unit quaternions, 4x4 OpenCV `T_B_C`, monotonic `step_idx` and `timestamp_s`).
- Ensure `simdiff demo` remains zero-hardware, zero-GPU runnable in seconds.
- Verify `pytest` and `ruff check src tests` before finishing any change.
