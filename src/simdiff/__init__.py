"""SimDiff — Sim2Real & Sim2Sim Verifier and Three-Channel Gap Attribution Engine."""

from simdiff.diagnostics import (
    DynamicsContactGapMetrics,
    GapComparisonReport,
    MultiscalePatchExtractor,
    PatchFeatureExtractor,
    TemporalGapMetrics,
    VisualGapMetrics,
    compare_traces,
    compute_sim_real_correlation,
    render_comparison_html,
    wilson_ci_95,
)
from simdiff.kinematics import (
    SEEED_B601_RS_CHAIN,
    KinematicChain,
    KinematicLinkSpec,
    get_kinematic_chain,
)
from simdiff.replay import (
    ReplayEvent,
    ReplayExportResult,
    ReplaySceneData,
    build_replay_scene,
    export_rerun_replay,
    serve_rerun_replay,
    spawn_rerun_replay,
)
from simdiff.schema import (
    SIMDIFF_TRACE_SCHEMA_V1,
    LoadedTrace,
    TraceInspectionReport,
    TraceMetaV1,
    inspect_trace,
    load_and_validate_trace,
)
from simdiff.vision import (
    DINOV2_TIMM_MODEL_MAP,
    DINOv2PatchExtractor,
    create_vision_extractor,
)

__all__ = [
    "DINOV2_TIMM_MODEL_MAP",
    "SEEED_B601_RS_CHAIN",
    "SIMDIFF_TRACE_SCHEMA_V1",
    "DINOv2PatchExtractor",
    "DynamicsContactGapMetrics",
    "GapComparisonReport",
    "KinematicChain",
    "KinematicLinkSpec",
    "LoadedTrace",
    "MultiscalePatchExtractor",
    "PatchFeatureExtractor",
    "ReplayEvent",
    "ReplayExportResult",
    "ReplaySceneData",
    "TemporalGapMetrics",
    "TraceInspectionReport",
    "TraceMetaV1",
    "VisualGapMetrics",
    "build_replay_scene",
    "compare_traces",
    "compute_sim_real_correlation",
    "create_vision_extractor",
    "export_rerun_replay",
    "get_kinematic_chain",
    "inspect_trace",
    "load_and_validate_trace",
    "render_comparison_html",
    "serve_rerun_replay",
    "spawn_rerun_replay",
    "wilson_ci_95",
]
