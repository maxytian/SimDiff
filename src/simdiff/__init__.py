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
from simdiff.schema import (
    SIMDIFF_TRACE_SCHEMA_V1,
    LoadedTrace,
    TraceInspectionReport,
    TraceMetaV1,
    inspect_trace,
    load_and_validate_trace,
)

__all__ = [
    "SIMDIFF_TRACE_SCHEMA_V1",
    "DynamicsContactGapMetrics",
    "GapComparisonReport",
    "LoadedTrace",
    "MultiscalePatchExtractor",
    "PatchFeatureExtractor",
    "TemporalGapMetrics",
    "TraceInspectionReport",
    "TraceMetaV1",
    "VisualGapMetrics",
    "compare_traces",
    "compute_sim_real_correlation",
    "inspect_trace",
    "load_and_validate_trace",
    "render_comparison_html",
    "wilson_ci_95",
]
