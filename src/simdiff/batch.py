"""Batch cross-engine Sim2Sim / Sim2Real comparison and checkpoint benchmark reporting.

Zero external UI/plotting dependencies: aggregates multi-episode ``SimDiff Trace v1``
pairs (e.g. MuJoCo vs Isaac Lab, or Sim vs Real) and multi-checkpoint ablation sweeps
into structured Pydantic JSON reports and standalone dark-mode HTML reports with inline
SVG charts (Wilson 95% CI error bars, per-episode divergence distributions, and
Sim-vs-Real Pearson r / Spearman rho correlation scatter plots).
"""

from __future__ import annotations

import html
import json
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from simdiff.diagnostics import (
    GapComparisonReport,
    PatchFeatureExtractor,
    compare_traces,
    compute_sim_real_correlation,
    wilson_ci_95,
)
from simdiff.schema import load_and_validate_trace

MatchStrategy = Literal["auto", "name", "order"]


@dataclass(frozen=True)
class TracePairSpec:
    """Single paired Reference vs Candidate trace entry for batch evaluation."""

    pair_id: str
    ref_dir: Path
    cand_dir: Path
    split: str = "all"


class MetricDistribution(BaseModel):
    """Summary distribution statistics across paired episodes."""

    count: int
    mean: float
    median: float
    p95: float
    min: float
    max: float


class BatchPairItem(BaseModel):
    """Per-pair comparison output inside a batch report."""

    pair_id: str
    split: str
    ref_dir: str
    cand_dir: str
    replay_cmd: str
    report: GapComparisonReport


class SplitSummary(BaseModel):
    """Aggregated metrics for one evaluation split (e.g. ``in_dist`` vs ``ood``)."""

    num_pairs: int
    ref_successes: int
    ref_success_rate: float
    ref_wilson_ci_95: tuple[float, float]
    cand_successes: int
    cand_success_rate: float
    cand_wilson_ci_95: tuple[float, float]
    outcome_agreements: int
    outcome_agreement_rate: float
    mean_ee_pos_rmse_mm: float
    mean_abs_delay_ms: float


class BatchComparisonReport(BaseModel):
    """Aggregated Cross-Engine Sim2Sim or Sim2Real batch diagnostic report."""

    batch_name: str
    pairing_mode: str
    comparison_kind: Literal["sim2sim", "sim2real", "real2real", "mixed"]
    ref_engine: str
    cand_engine: str
    ref_source_type: str
    cand_source_type: str
    task_ids: list[str]
    vision_encoder: str
    num_pairs: int
    unmatched_ref: list[str] = Field(default_factory=list)
    unmatched_cand: list[str] = Field(default_factory=list)
    # Outcome agreement & Wilson 95% CIs
    ref_successes: int
    ref_success_rate: float
    ref_wilson_ci_95: tuple[float, float]
    cand_successes: int
    cand_success_rate: float
    cand_wilson_ci_95: tuple[float, float]
    success_rate_gap: float
    outcome_agreements: int
    outcome_agreement_rate: float
    agreement_wilson_ci_95: tuple[float, float]
    confusion_matrix: dict[str, int]
    # Error distributions across episodes
    relative_delay_ms: MetricDistribution
    abs_relative_delay_ms: MetricDistribution
    mean_joint_rmse_rad: MetricDistribution
    ee_pos_rmse_mm: MetricDistribution
    ee_rot_rmse_deg: MetricDistribution
    obj_pos_rmse_mm: MetricDistribution | None
    visual_mean_cosine_dist: MetricDistribution
    visual_max_cosine_dist: MetricDistribution
    # Root causes, spatial heatmap & triage
    contact_slip_mismatch_count: int
    cause_counts: dict[str, int]
    mean_spatial_heatmap_8x8: list[list[float]]
    split_summaries: dict[str, SplitSummary]
    worst_cases: list[BatchPairItem]
    pairs: list[BatchPairItem]


class CheckpointEvalEntry(BaseModel):
    """Single checkpoint evaluation record pairing Sim Benchmark vs Real Robot trials."""

    checkpoint_id: str = Field(min_length=1)
    sim_successes: int = Field(ge=0)
    sim_trials: int = Field(gt=0)
    real_successes: int = Field(ge=0)
    real_trials: int = Field(gt=0)
    notes: str = ""


class AblationGroupEntry(BaseModel):
    """Controlled ablation strategy record (e.g. Baseline A-10 / Policy B / Policy D)."""

    policy_name: str = Field(min_length=1)
    training_source: str = ""
    in_dist_successes: int = Field(ge=0)
    in_dist_trials: int = Field(ge=0)
    ood_successes: int = Field(ge=0)
    ood_trials: int = Field(ge=0)
    shadow_block_count: int = Field(ge=0, default=0)
    dominant_failure_cause: str = ""


class EvalBenchmarkInput(BaseModel):
    """Input JSON schema for ``simdiff eval-report``."""

    title: str = "SimDiff Multi-Checkpoint & Ablation Benchmark"
    task_id: str = "tabletop_manipulation"
    sim_engine: str = "mujoco"
    real_engine: str = "b601_rs_hardware"
    checkpoints: list[CheckpointEvalEntry] = Field(default_factory=list)
    ablation_groups: list[AblationGroupEntry] = Field(default_factory=list)


class CheckpointEvalSummary(BaseModel):
    """Computed rates and Wilson 95% CIs for one checkpoint."""

    checkpoint_id: str
    sim_successes: int
    sim_trials: int
    sim_rate: float
    sim_wilson_ci_95: tuple[float, float]
    real_successes: int
    real_trials: int
    real_rate: float
    real_wilson_ci_95: tuple[float, float]
    abs_rate_gap: float
    notes: str = ""


class AblationGroupSummary(BaseModel):
    """Computed In-Dist / OOD / Total success rates, Wilson CIs, and delta vs baseline."""

    policy_name: str
    training_source: str
    in_dist_successes: int
    in_dist_trials: int
    in_dist_rate: float
    in_dist_wilson_ci_95: tuple[float, float]
    ood_successes: int
    ood_trials: int
    ood_rate: float
    ood_wilson_ci_95: tuple[float, float]
    total_successes: int
    total_trials: int
    total_rate: float
    total_wilson_ci_95: tuple[float, float]
    delta_vs_baseline_pp: float
    shadow_block_count: int
    dominant_failure_cause: str


class EvalBenchmarkReport(BaseModel):
    """Structured correlation + ablation benchmark summary emitted by ``simdiff eval-report``."""

    title: str
    task_id: str
    sim_engine: str
    real_engine: str
    num_checkpoints: int
    pearson_r: float | None
    spearman_rho: float | None
    mean_abs_sim_real_gap: float | None
    max_abs_sim_real_gap: float | None
    fit_slope: float | None
    fit_intercept: float | None
    checkpoints: list[CheckpointEvalSummary]
    ablation_groups: list[AblationGroupSummary]


def _is_trace_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "meta.json").is_file()
        and (path / "telemetry.parquet").is_file()
    )


def _discover_trace_dirs(root: Path) -> list[Path]:
    root = root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Batch directory not found: {root}")
    if _is_trace_dir(root):
        return [root]
    found = [p for p in sorted(root.iterdir()) if _is_trace_dir(p)]
    if not found:
        raise ValueError(f"No valid SimDiff Trace v1 directories found under {root}.")
    return found


def load_trace_pair_manifest(manifest_path: str | Path) -> list[TracePairSpec]:
    """Load paired Reference vs Candidate trace specs from a JSON manifest file."""
    mpath = Path(manifest_path).resolve()
    raw = json.loads(mpath.read_text(encoding="utf-8"))
    items = raw["pairs"] if isinstance(raw, dict) and "pairs" in raw else raw
    if not isinstance(items, list) or not items:
        raise ValueError(f"Manifest {mpath} must contain a non-empty list of pair objects.")

    pairs: list[TracePairSpec] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or "ref" not in item or "cand" not in item:
            raise ValueError(f"Manifest entry #{idx} must be an object with 'ref' and 'cand' keys.")
        ref_p = Path(item["ref"])
        cand_p = Path(item["cand"])
        if not ref_p.is_absolute():
            ref_p = (mpath.parent / ref_p).resolve()
        if not cand_p.is_absolute():
            cand_p = (mpath.parent / cand_p).resolve()
        pair_id = str(item.get("pair_id") or f"pair_{idx:03d}_{ref_p.name}")
        split = str(item.get("split") or "all")
        pairs.append(TracePairSpec(pair_id=pair_id, ref_dir=ref_p, cand_dir=cand_p, split=split))
    return pairs


def discover_trace_pairs(
    ref_root: str | Path,
    cand_root: str | Path,
    *,
    match_by: MatchStrategy = "auto",
) -> tuple[list[TracePairSpec], str, list[str], list[str]]:
    """Discover and pair traces between ``ref_root`` and ``cand_root``."""
    ref_dirs = _discover_trace_dirs(Path(ref_root))
    cand_dirs = _discover_trace_dirs(Path(cand_root))

    ref_map = {p.name: p for p in ref_dirs}
    cand_map = {p.name: p for p in cand_dirs}
    shared_names = sorted(set(ref_map) & set(cand_map))

    if match_by == "name" or (match_by == "auto" and shared_names):
        if not shared_names:
            raise ValueError(
                f"No matching trace directory names between {ref_root} ({sorted(ref_map)}) "
                f"and {cand_root} ({sorted(cand_map)}). Use --match-by order or --manifest."
            )
        pairs = [
            TracePairSpec(pair_id=name, ref_dir=ref_map[name], cand_dir=cand_map[name])
            for name in shared_names
        ]
        unmatched_ref = sorted(set(ref_map) - set(shared_names))
        unmatched_cand = sorted(set(cand_map) - set(shared_names))
        return pairs, "name", unmatched_ref, unmatched_cand

    if len(ref_dirs) != len(cand_dirs):
        raise ValueError(
            f"Cannot pair by sorted order: ref has {len(ref_dirs)} traces ({sorted(ref_map)}) "
            f"but cand has {len(cand_dirs)} traces ({sorted(cand_map)}). "
            "Use matching folder names or provide --manifest."
        )

    pairs = [
        TracePairSpec(
            pair_id=f"pair_{idx:03d}_{r.name}_vs_{c.name}" if r.name != c.name else r.name,
            ref_dir=r,
            cand_dir=c,
        )
        for idx, (r, c) in enumerate(zip(ref_dirs, cand_dirs, strict=True))
    ]
    return pairs, "sorted_order", [], []


def _summarize_distribution(values: list[float], digits: int = 4) -> MetricDistribution:
    arr = np.asarray(values, dtype=np.float64)
    return MetricDistribution(
        count=len(arr),
        mean=round(float(np.mean(arr)), digits),
        median=round(float(np.median(arr)), digits),
        p95=round(float(np.percentile(arr, 95)), digits),
        min=round(float(np.min(arr)), digits),
        max=round(float(np.max(arr)), digits),
    )


def _infer_comparison_kind(
    ref_sources: set[str], cand_sources: set[str]
) -> Literal["sim2sim", "sim2real", "real2real", "mixed"]:
    if ref_sources == {"sim"} and cand_sources == {"sim"}:
        return "sim2sim"
    if ref_sources == {"real"} and cand_sources == {"real"}:
        return "real2real"
    if (ref_sources == {"sim"} and cand_sources == {"real"}) or (
        ref_sources == {"real"} and cand_sources == {"sim"}
    ):
        return "sim2real"
    return "mixed"


def _build_replay_cmd(ref_dir: Path, cand_dir: Path, vision_encoder: str) -> str:
    parts = ["simdiff", "replay", str(ref_dir), str(cand_dir)]
    if vision_encoder.startswith("dinov2:"):
        model_name = vision_encoder.split(":", 1)[1]
        parts.extend(["--vision-encoder", "dinov2", "--dinov2-model", model_name])
    return shlex.join(parts)


def compare_trace_pairs(
    pairs: list[TracePairSpec],
    *,
    batch_name: str = "simdiff_batch",
    pairing_mode: str = "manifest",
    unmatched_ref: list[str] | None = None,
    unmatched_cand: list[str] | None = None,
    divergence_thresh_mm: float = 15.0,
    feature_extractor: PatchFeatureExtractor | None = None,
    visual_shift_thresh: float | None = None,
    top_k_worst: int = 5,
) -> BatchComparisonReport:
    """Run three-channel diagnostics over paired traces and aggregate cross-engine statistics."""
    if not pairs:
        raise ValueError("Need at least 1 trace pair for batch comparison.")

    items: list[BatchPairItem] = []
    ref_engines: set[str] = set()
    cand_engines: set[str] = set()
    ref_sources: set[str] = set()
    cand_sources: set[str] = set()
    task_ids: set[str] = set()

    for spec in pairs:
        ref_tr = load_and_validate_trace(spec.ref_dir)
        cand_tr = load_and_validate_trace(spec.cand_dir)
        rep = compare_traces(
            ref_tr,
            cand_tr,
            divergence_thresh_mm=divergence_thresh_mm,
            feature_extractor=feature_extractor,
            visual_shift_thresh=visual_shift_thresh,
        )
        ref_engines.add(ref_tr.meta.engine)
        cand_engines.add(cand_tr.meta.engine)
        ref_sources.add(ref_tr.meta.source_type)
        cand_sources.add(cand_tr.meta.source_type)
        task_ids.add(ref_tr.meta.task_id)
        items.append(
            BatchPairItem(
                pair_id=spec.pair_id,
                split=spec.split,
                ref_dir=str(spec.ref_dir),
                cand_dir=str(spec.cand_dir),
                replay_cmd=_build_replay_cmd(spec.ref_dir, spec.cand_dir, rep.visual.encoder_name),
                report=rep,
            )
        )

    n = len(items)
    ref_succ = sum(1 for it in items if it.report.ref_success)
    cand_succ = sum(1 for it in items if it.report.cand_success)
    agreements = sum(1 for it in items if it.report.outcome_match)

    confusion = {
        "both_success": sum(
            1 for it in items if it.report.ref_success and it.report.cand_success
        ),
        "ref_only_success": sum(
            1 for it in items if it.report.ref_success and not it.report.cand_success
        ),
        "cand_only_success": sum(
            1 for it in items if not it.report.ref_success and it.report.cand_success
        ),
        "both_fail": sum(
            1 for it in items if not it.report.ref_success and not it.report.cand_success
        ),
    }

    delays = [it.report.temporal.relative_delay_ms for it in items]
    abs_delays = [abs(d) for d in delays]
    joint_rmses = [it.report.dynamics.mean_joint_rmse_rad for it in items]
    ee_rmses = [it.report.dynamics.ee_pos_rmse_mm for it in items]
    rot_rmses = [it.report.dynamics.ee_rot_rmse_deg for it in items]
    obj_rmses = [
        it.report.dynamics.obj_pos_rmse_mm
        for it in items
        if it.report.dynamics.obj_pos_rmse_mm is not None
    ]
    vis_means = [it.report.visual.mean_patch_cosine_dist for it in items]
    vis_maxes = [it.report.visual.max_patch_cosine_dist for it in items]

    cause_counts_raw: dict[str, int] = {}
    for it in items:
        for cause in it.report.attributed_causes:
            cause_counts_raw[cause] = cause_counts_raw.get(cause, 0) + 1
    cause_counts = dict(sorted(cause_counts_raw.items(), key=lambda kv: (-kv[1], kv[0])))

    hm_stack = np.asarray([it.report.visual.spatial_heatmap_8x8 for it in items], dtype=np.float64)
    mean_hm = np.mean(hm_stack, axis=0)

    # Split breakdown
    split_groups: dict[str, list[BatchPairItem]] = {}
    for it in items:
        split_groups.setdefault(it.split, []).append(it)
    split_summaries: dict[str, SplitSummary] = {}
    for split_name, grp in sorted(split_groups.items()):
        m = len(grp)
        rs = sum(1 for x in grp if x.report.ref_success)
        cs = sum(1 for x in grp if x.report.cand_success)
        ag = sum(1 for x in grp if x.report.outcome_match)
        split_summaries[split_name] = SplitSummary(
            num_pairs=m,
            ref_successes=rs,
            ref_success_rate=round(rs / m, 4),
            ref_wilson_ci_95=wilson_ci_95(rs, m),
            cand_successes=cs,
            cand_success_rate=round(cs / m, 4),
            cand_wilson_ci_95=wilson_ci_95(cs, m),
            outcome_agreements=ag,
            outcome_agreement_rate=round(ag / m, 4),
            mean_ee_pos_rmse_mm=round(
                float(np.mean([x.report.dynamics.ee_pos_rmse_mm for x in grp])), 3
            ),
            mean_abs_delay_ms=round(
                float(np.mean([abs(x.report.temporal.relative_delay_ms) for x in grp])), 2
            ),
        )

    # Rank worst cases: outcome divergence first, then combined Cartesian + visual gap
    ranked = sorted(
        items,
        key=lambda it: (
            0 if not it.report.outcome_match else 1,
            -(
                it.report.dynamics.ee_pos_rmse_mm
                + 100.0 * it.report.visual.mean_patch_cosine_dist
                + 0.2 * abs(it.report.temporal.relative_delay_ms)
            ),
        ),
    )
    worst_cases = ranked[: max(1, min(top_k_worst, n))]

    return BatchComparisonReport(
        batch_name=batch_name,
        pairing_mode=pairing_mode,
        comparison_kind=_infer_comparison_kind(ref_sources, cand_sources),
        ref_engine=", ".join(sorted(ref_engines)),
        cand_engine=", ".join(sorted(cand_engines)),
        ref_source_type=", ".join(sorted(ref_sources)),
        cand_source_type=", ".join(sorted(cand_sources)),
        task_ids=sorted(task_ids),
        vision_encoder=items[0].report.visual.encoder_name,
        num_pairs=n,
        unmatched_ref=list(unmatched_ref or []),
        unmatched_cand=list(unmatched_cand or []),
        ref_successes=ref_succ,
        ref_success_rate=round(ref_succ / n, 4),
        ref_wilson_ci_95=wilson_ci_95(ref_succ, n),
        cand_successes=cand_succ,
        cand_success_rate=round(cand_succ / n, 4),
        cand_wilson_ci_95=wilson_ci_95(cand_succ, n),
        success_rate_gap=round((cand_succ - ref_succ) / n, 4),
        outcome_agreements=agreements,
        outcome_agreement_rate=round(agreements / n, 4),
        agreement_wilson_ci_95=wilson_ci_95(agreements, n),
        confusion_matrix=confusion,
        relative_delay_ms=_summarize_distribution(delays, digits=2),
        abs_relative_delay_ms=_summarize_distribution(abs_delays, digits=2),
        mean_joint_rmse_rad=_summarize_distribution(joint_rmses, digits=5),
        ee_pos_rmse_mm=_summarize_distribution(ee_rmses, digits=3),
        ee_rot_rmse_deg=_summarize_distribution(rot_rmses, digits=3),
        obj_pos_rmse_mm=_summarize_distribution(obj_rmses, digits=3) if obj_rmses else None,
        visual_mean_cosine_dist=_summarize_distribution(vis_means, digits=5),
        visual_max_cosine_dist=_summarize_distribution(vis_maxes, digits=5),
        contact_slip_mismatch_count=sum(
            1 for it in items if it.report.dynamics.contact_slip_mismatch
        ),
        cause_counts=cause_counts,
        mean_spatial_heatmap_8x8=[[round(float(v), 4) for v in row] for row in mean_hm],
        split_summaries=split_summaries,
        worst_cases=worst_cases,
        pairs=items,
    )


def compare_trace_batches(
    ref_root: str | Path,
    cand_root: str | Path,
    *,
    match_by: MatchStrategy = "auto",
    batch_name: str | None = None,
    divergence_thresh_mm: float = 15.0,
    feature_extractor: PatchFeatureExtractor | None = None,
    visual_shift_thresh: float | None = None,
    top_k_worst: int = 5,
) -> BatchComparisonReport:
    """Discover paired traces under two directories and build an aggregated batch report."""
    ref_p = Path(ref_root).resolve()
    cand_p = Path(cand_root).resolve()
    pairs, mode, un_ref, un_cand = discover_trace_pairs(ref_p, cand_p, match_by=match_by)
    name = batch_name or f"{ref_p.name}_vs_{cand_p.name}"
    return compare_trace_pairs(
        pairs,
        batch_name=name,
        pairing_mode=mode,
        unmatched_ref=un_ref,
        unmatched_cand=un_cand,
        divergence_thresh_mm=divergence_thresh_mm,
        feature_extractor=feature_extractor,
        visual_shift_thresh=visual_shift_thresh,
        top_k_worst=top_k_worst,
    )


def build_eval_benchmark_report(spec: EvalBenchmarkInput) -> EvalBenchmarkReport:
    """Compute Wilson 95% CIs, Pearson r, Spearman rho, and ablation deltas."""
    if not spec.checkpoints and not spec.ablation_groups:
        raise ValueError("EvalBenchmarkInput must contain at least one checkpoint or ablation group.")

    ckpt_summaries: list[CheckpointEvalSummary] = []
    for ck in spec.checkpoints:
        if ck.sim_successes > ck.sim_trials or ck.real_successes > ck.real_trials:
            raise ValueError(f"Checkpoint '{ck.checkpoint_id}' successes cannot exceed trials.")
        s_rate = round(ck.sim_successes / ck.sim_trials, 4)
        r_rate = round(ck.real_successes / ck.real_trials, 4)
        ckpt_summaries.append(
            CheckpointEvalSummary(
                checkpoint_id=ck.checkpoint_id,
                sim_successes=ck.sim_successes,
                sim_trials=ck.sim_trials,
                sim_rate=s_rate,
                sim_wilson_ci_95=wilson_ci_95(ck.sim_successes, ck.sim_trials),
                real_successes=ck.real_successes,
                real_trials=ck.real_trials,
                real_rate=r_rate,
                real_wilson_ci_95=wilson_ci_95(ck.real_successes, ck.real_trials),
                abs_rate_gap=round(abs(s_rate - r_rate), 4),
                notes=ck.notes,
            )
        )

    pearson_r: float | None = None
    spearman_rho: float | None = None
    mean_gap: float | None = None
    max_gap: float | None = None
    fit_slope: float | None = None
    fit_intercept: float | None = None

    if ckpt_summaries:
        s_arr = np.asarray([c.sim_rate for c in ckpt_summaries], dtype=np.float64)
        r_arr = np.asarray([c.real_rate for c in ckpt_summaries], dtype=np.float64)
        gaps = np.abs(s_arr - r_arr)
        mean_gap = round(float(np.mean(gaps)), 4)
        max_gap = round(float(np.max(gaps)), 4)
        if len(ckpt_summaries) >= 2:
            corr = compute_sim_real_correlation(s_arr.tolist(), r_arr.tolist())
            pearson_r = corr["pearson_r"]
            spearman_rho = corr["spearman_rho"]
            s_var = float(np.var(s_arr))
            if s_var > 1e-12:
                cov = float(np.mean((s_arr - np.mean(s_arr)) * (r_arr - np.mean(r_arr))))
                slope = cov / s_var
                intercept = float(np.mean(r_arr) - slope * np.mean(s_arr))
                fit_slope = round(slope, 4)
                fit_intercept = round(intercept, 4)

    ablation_summaries: list[AblationGroupSummary] = []
    baseline_rate: float | None = None
    for grp in spec.ablation_groups:
        if grp.in_dist_successes > grp.in_dist_trials or grp.ood_successes > grp.ood_trials:
            raise ValueError(f"Ablation group '{grp.policy_name}' successes cannot exceed trials.")
        tot_s = grp.in_dist_successes + grp.ood_successes
        tot_n = grp.in_dist_trials + grp.ood_trials
        if tot_n <= 0:
            raise ValueError(f"Ablation group '{grp.policy_name}' must have at least 1 trial.")
        id_rate = round(grp.in_dist_successes / grp.in_dist_trials, 4) if grp.in_dist_trials else 0.0
        ood_rate = round(grp.ood_successes / grp.ood_trials, 4) if grp.ood_trials else 0.0
        tot_rate = round(tot_s / tot_n, 4)
        if baseline_rate is None:
            baseline_rate = tot_rate
        delta_pp = round((tot_rate - baseline_rate) * 100.0, 2)
        ablation_summaries.append(
            AblationGroupSummary(
                policy_name=grp.policy_name,
                training_source=grp.training_source,
                in_dist_successes=grp.in_dist_successes,
                in_dist_trials=grp.in_dist_trials,
                in_dist_rate=id_rate,
                in_dist_wilson_ci_95=wilson_ci_95(grp.in_dist_successes, grp.in_dist_trials),
                ood_successes=grp.ood_successes,
                ood_trials=grp.ood_trials,
                ood_rate=ood_rate,
                ood_wilson_ci_95=wilson_ci_95(grp.ood_successes, grp.ood_trials),
                total_successes=tot_s,
                total_trials=tot_n,
                total_rate=tot_rate,
                total_wilson_ci_95=wilson_ci_95(tot_s, tot_n),
                delta_vs_baseline_pp=delta_pp,
                shadow_block_count=grp.shadow_block_count,
                dominant_failure_cause=grp.dominant_failure_cause,
            )
        )

    return EvalBenchmarkReport(
        title=spec.title,
        task_id=spec.task_id,
        sim_engine=spec.sim_engine,
        real_engine=spec.real_engine,
        num_checkpoints=len(ckpt_summaries),
        pearson_r=pearson_r,
        spearman_rho=spearman_rho,
        mean_abs_sim_real_gap=mean_gap,
        max_abs_sim_real_gap=max_gap,
        fit_slope=fit_slope,
        fit_intercept=fit_intercept,
        checkpoints=ckpt_summaries,
        ablation_groups=ablation_summaries,
    )


def _svg_wilson_bars(
    bars: list[tuple[str, float, tuple[float, float], str]],
    *,
    width: int = 440,
    height: int = 210,
) -> str:
    """Render a zero-dependency inline SVG bar chart with Wilson 95% CI error whiskers."""
    pad_l, pad_r, pad_t, pad_b = 44, 18, 22, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    n = max(1, len(bars))
    slot_w = plot_w / n
    bar_w = min(44.0, slot_w * 0.52)

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'style="background:#111520;border-radius:8px;border:1px solid #262e40;">'
        )
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + plot_h * (1.0 - tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="#232b3d" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" fill="#8d97aa" '
            f'font-size="10" font-family="monospace">{int(tick * 100)}%</text>'
        )

    for i, (label, rate, (lo, hi), color) in enumerate(bars):
        cx = pad_l + (i + 0.5) * slot_w
        y_val = pad_t + plot_h * (1.0 - rate)
        h_val = plot_h * rate
        y_lo = pad_t + plot_h * (1.0 - lo)
        y_hi = pad_t + plot_h * (1.0 - hi)
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y_val:.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.0, h_val):.1f}" rx="4" fill="{color}" fill-opacity="0.82"/>'
            f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" '
            f'stroke="#f8fafc" stroke-width="1.8"/>'
            f'<line x1="{cx - 5:.1f}" y1="{y_hi:.1f}" x2="{cx + 5:.1f}" y2="{y_hi:.1f}" '
            f'stroke="#f8fafc" stroke-width="1.6"/>'
            f'<line x1="{cx - 5:.1f}" y1="{y_lo:.1f}" x2="{cx + 5:.1f}" y2="{y_lo:.1f}" '
            f'stroke="#f8fafc" stroke-width="1.6"/>'
            f'<text x="{cx:.1f}" y="{max(12.0, y_hi - 5):.1f}" text-anchor="middle" '
            f'fill="#e2e8f0" font-size="10" font-family="monospace">{rate * 100:.1f}%</text>'
            f'<text x="{cx:.1f}" y="{height - 14}" text-anchor="middle" fill="#cbd5e1" '
            f'font-size="10" font-family="system-ui">{html.escape(label[:16])}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _svg_episode_ee_bars(items: list[BatchPairItem], *, width: int = 460, height: int = 210) -> str:
    """Render per-episode TCP RMSE (mm) bars colored by outcome match/mismatch."""
    pad_l, pad_r, pad_t, pad_b = 44, 16, 20, 40
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    vals = [it.report.dynamics.ee_pos_rmse_mm for it in items]
    max_v = max(20.0, max(vals) * 1.15) if vals else 20.0
    n = max(1, len(items))
    slot_w = plot_w / n
    bar_w = max(4.0, min(36.0, slot_w * 0.65))

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'style="background:#111520;border-radius:8px;border:1px solid #262e40;">'
        )
    ]
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" '
            f'stroke="#232b3d" stroke-width="1"/>'
            f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" fill="#8d97aa" '
            f'font-size="10" font-family="monospace">{max_v * frac:.0f}</text>'
        )
    for i, it in enumerate(items):
        v = it.report.dynamics.ee_pos_rmse_mm
        cx = pad_l + (i + 0.5) * slot_w
        h_val = plot_h * (v / max_v)
        y_val = pad_t + plot_h - h_val
        color = "#22c55e" if it.report.outcome_match else "#ef4444"
        parts.append(
            f'<rect x="{cx - bar_w / 2:.1f}" y="{y_val:.1f}" width="{bar_w:.1f}" '
            f'height="{max(1.5, h_val):.1f}" rx="3" fill="{color}" fill-opacity="0.85">'
            f"<title>{html.escape(it.pair_id)}: {v:.2f} mm</title></rect>"
        )
        if n <= 12:
            parts.append(
                f'<text x="{cx:.1f}" y="{height - 14}" text-anchor="middle" fill="#cbd5e1" '
                f'font-size="9" font-family="monospace">{html.escape(it.pair_id[:10])}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def _svg_correlation_scatter(report: EvalBenchmarkReport, *, width: int = 480, height: int = 340) -> str:
    """Render an inline SVG Sim-vs-Real scatter plot with 2D Wilson 95% CI crosshairs."""
    pad_l, pad_r, pad_t, pad_b = 54, 24, 24, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    def sx(val: float) -> float:
        return pad_l + np.clip(val, 0.0, 1.0) * plot_w

    def sy(val: float) -> float:
        return pad_t + (1.0 - np.clip(val, 0.0, 1.0)) * plot_h

    parts = [
        (
            f'<svg viewBox="0 0 {width} {height}" width="100%" height="{height}" '
            f'style="background:#111520;border-radius:8px;border:1px solid #262e40;">'
        )
    ]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        tx, ty = sx(tick), sy(tick)
        parts.append(
            f'<line x1="{pad_l}" y1="{ty:.1f}" x2="{width - pad_r}" y2="{ty:.1f}" stroke="#232b3d"/>'
            f'<line x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{height - pad_b}" stroke="#232b3d"/>'
            f'<text x="{pad_l - 8}" y="{ty + 3:.1f}" text-anchor="end" fill="#8d97aa" '
            f'font-size="10" font-family="monospace">{int(tick * 100)}%</text>'
            f'<text x="{tx:.1f}" y="{height - pad_b + 16}" text-anchor="middle" fill="#8d97aa" '
            f'font-size="10" font-family="monospace">{int(tick * 100)}%</text>'
        )

    # Ideal y = x parity dashed line
    parts.append(
        f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" '
        f'stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )

    # Linear fit trend line if available
    if report.fit_slope is not None and report.fit_intercept is not None:
        y0 = float(np.clip(report.fit_intercept, 0.0, 1.0))
        y1 = float(np.clip(report.fit_slope + report.fit_intercept, 0.0, 1.0))
        parts.append(
            f'<line x1="{sx(0):.1f}" y1="{sy(y0):.1f}" x2="{sx(1):.1f}" y2="{sy(y1):.1f}" '
            f'stroke="#38bdf8" stroke-width="1.8" stroke-opacity="0.8"/>'
        )

    for ck in report.checkpoints:
        cx, cy = sx(ck.sim_rate), sy(ck.real_rate)
        x_lo, x_hi = sx(ck.sim_wilson_ci_95[0]), sx(ck.sim_wilson_ci_95[1])
        y_lo, y_hi = sy(ck.real_wilson_ci_95[0]), sy(ck.real_wilson_ci_95[1])
        parts.append(
            f'<line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" '
            f'stroke="#38bdf8" stroke-width="1.4" stroke-opacity="0.7"/>'
            f'<line x1="{cx:.1f}" y1="{y_hi:.1f}" x2="{cx:.1f}" y2="{y_lo:.1f}" '
            f'stroke="#fb923c" stroke-width="1.4" stroke-opacity="0.85"/>'
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.5" fill="#fb923c" stroke="#f8fafc" stroke-width="1.4"/>'
            f'<text x="{min(width - pad_r - 4, cx + 8):.1f}" y="{max(pad_t + 10, cy - 6):.1f}" '
            f'fill="#e2e8f0" font-size="10" font-family="monospace">{html.escape(ck.checkpoint_id)}</text>'
        )

    parts.append(
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" '
        f'fill="#cbd5e1" font-size="11">Sim Success Rate ({html.escape(report.sim_engine)})</text>'
        f'<text x="14" y="{pad_t + plot_h / 2:.1f}" text-anchor="middle" fill="#cbd5e1" '
        f'font-size="11" transform="rotate(-90 14 {pad_t + plot_h / 2:.1f})">'
        f"Real Success Rate ({html.escape(report.real_engine)})</text>"
        "</svg>"
    )
    return "".join(parts)


def render_batch_comparison_html(report: BatchComparisonReport) -> str:
    """Render a zero-dependency standalone dark-mode Cross-Engine / Batch HTML report."""
    kind_badge = report.comparison_kind.upper()
    ci_bars = [
        (
            f"Ref ({report.ref_engine[:10]})",
            report.ref_success_rate,
            report.ref_wilson_ci_95,
            "#22d3ee",
        ),
        (
            f"Cand ({report.cand_engine[:10]})",
            report.cand_success_rate,
            report.cand_wilson_ci_95,
            "#fb923c",
        ),
        ("Agreement", report.outcome_agreement_rate, report.agreement_wilson_ci_95, "#22c55e"),
    ]
    svg_ci = _svg_wilson_bars(ci_bars)
    svg_ee = _svg_episode_ee_bars(report.pairs)

    cause_rows = ""
    for cause, cnt in report.cause_counts.items():
        pct = 100.0 * cnt / max(1, report.num_pairs)
        cause_rows += (
            f'<div style="margin-bottom:6px;">'
            f'<div style="display:flex;justify-content:space-between;font-size:12px;">'
            f"<code>{html.escape(cause)}</code><span>{cnt}/{report.num_pairs} ({pct:.0f}%)</span></div>"
            f'<div style="background:#1e293b;height:7px;border-radius:4px;overflow:hidden;margin-top:3px;">'
            f'<div style="background:#3b82f6;width:{pct:.1f}%;height:100%;"></div></div></div>'
        )

    hm_cells = ""
    for row in report.mean_spatial_heatmap_8x8:
        for val in row:
            alpha = min(0.92, max(0.08, val * 4.5))
            hm_cells += (
                f'<div style="background:rgba(239,68,68,{alpha:.2f});height:22px;'
                f'border-radius:3px;display:flex;align-items:center;justify-content:center;'
                f'font-size:10px;font-family:monospace;">{val:.2f}</div>'
            )

    worst_rows = ""
    for it in report.worst_cases:
        rep = it.report
        status = "MATCH" if rep.outcome_match else "DIVERGED"
        st_color = "#22c55e" if rep.outcome_match else "#ef4444"
        worst_rows += (
            f"<tr>"
            f"<td><code>{html.escape(it.pair_id)}</code></td>"
            f'<td><span style="color:{st_color};font-weight:700;">{status}</span> '
            f"({int(rep.ref_success)} vs {int(rep.cand_success)})</td>"
            f"<td>{rep.temporal.relative_delay_ms:+.1f} ms</td>"
            f"<td>{rep.dynamics.ee_pos_rmse_mm:.2f} mm</td>"
            f"<td>{rep.visual.mean_patch_cosine_dist:.4f}</td>"
            f'<td><code style="font-size:11px;word-break:break-all;">{html.escape(it.replay_cmd)}</code></td>'
            f"</tr>"
        )

    pair_rows = ""
    for it in report.pairs:
        rep = it.report
        obj_s = f"{rep.dynamics.obj_pos_rmse_mm:.1f}" if rep.dynamics.obj_pos_rmse_mm is not None else "—"
        causes_s = ", ".join(rep.attributed_causes)
        pair_rows += (
            f"<tr>"
            f"<td><code>{html.escape(it.pair_id)}</code></td>"
            f"<td>{html.escape(it.split)}</td>"
            f"<td>{'OK' if rep.ref_success else 'FAIL'} / {'OK' if rep.cand_success else 'FAIL'}</td>"
            f"<td>{rep.temporal.relative_delay_ms:+.1f}</td>"
            f"<td>{rep.dynamics.mean_joint_rmse_rad:.4f}</td>"
            f"<td>{rep.dynamics.ee_pos_rmse_mm:.2f}</td>"
            f"<td>{obj_s}</td>"
            f"<td>{rep.visual.mean_patch_cosine_dist:.4f}</td>"
            f'<td style="font-size:11px;">{html.escape(causes_s)}</td>'
            f"</tr>"
        )

    obj_line = (
        f"Obj RMSE mean/p95: {report.obj_pos_rmse_mm.mean:.1f} / {report.obj_pos_rmse_mm.p95:.1f} mm"
        if report.obj_pos_rmse_mm is not None
        else "Obj GT: unavailable"
    )
    cm = report.confusion_matrix

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>SimDiff Batch Report: {html.escape(report.batch_name)}</title>
<style>
  body {{ margin:0; padding:24px; background:#0f1117; color:#e6e9f0; font-family:system-ui,sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
  .card {{ background:#171a23; border:1px solid #2a3040; border-radius:10px; padding:16px; }}
  .grid4 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:14px; }}
  .kpi {{ font-size:22px; font-weight:700; font-family:monospace; color:#38bdf8; margin:4px 0; }}
  .lbl {{ font-size:12px; color:#9aa3b2; }}
  .badge {{ background:#1e293b; border:1px solid #38bdf8; padding:3px 9px; border-radius:999px; font-size:11px; margin-right:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:8px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #252c3d; }}
  th {{ color:#94a3b8; font-weight:600; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="lbl">SimDiff Cross-Engine / Batch Diagnostic Report · Pairing: {html.escape(report.pairing_mode)}</div>
      <h2 style="margin:6px 0;">{html.escape(report.batch_name)}: {html.escape(report.ref_engine)} vs {html.escape(report.cand_engine)}</h2>
      <div style="margin-top:8px;">
        <span class="badge">{kind_badge}</span>
        <span class="badge">{report.num_pairs} paired episodes</span>
        <span class="badge">Vision: {html.escape(report.vision_encoder)}</span>
        <span class="badge">Slip mismatch: {report.contact_slip_mismatch_count}/{report.num_pairs}</span>
      </div>
    </div>

    <div class="grid4">
      <div class="card">
        <div class="lbl">Ref Success ({html.escape(report.ref_engine)})</div>
        <div class="kpi">{report.ref_success_rate * 100:.1f}%</div>
        <div class="lbl">{report.ref_successes}/{report.num_pairs} · Wilson 95% CI [{report.ref_wilson_ci_95[0]*100:.1f}%, {report.ref_wilson_ci_95[1]*100:.1f}%]</div>
      </div>
      <div class="card">
        <div class="lbl">Cand Success ({html.escape(report.cand_engine)})</div>
        <div class="kpi" style="color:#fb923c;">{report.cand_success_rate * 100:.1f}%</div>
        <div class="lbl">{report.cand_successes}/{report.num_pairs} · Wilson 95% CI [{report.cand_wilson_ci_95[0]*100:.1f}%, {report.cand_wilson_ci_95[1]*100:.1f}%]</div>
      </div>
      <div class="card">
        <div class="lbl">Outcome Agreement Rate</div>
        <div class="kpi" style="color:#22c55e;">{report.outcome_agreement_rate * 100:.1f}%</div>
        <div class="lbl">both_ok={cm['both_success']} ref_only={cm['ref_only_success']} cand_only={cm['cand_only_success']} both_fail={cm['both_fail']}</div>
      </div>
      <div class="card">
        <div class="lbl">TCP RMSE &amp; |Delay| (Mean / P95)</div>
        <div class="kpi">{report.ee_pos_rmse_mm.mean:.1f} / {report.ee_pos_rmse_mm.p95:.1f} mm</div>
        <div class="lbl">|Lag|: {report.abs_relative_delay_ms.mean:.1f}/{report.abs_relative_delay_ms.p95:.1f} ms · {html.escape(obj_line)}</div>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <div class="lbl" style="margin-bottom:8px;">Success Rate &amp; Agreement (Wilson 95% CI)</div>
        {svg_ci}
      </div>
      <div class="card">
        <div class="lbl" style="margin-bottom:8px;">Per-Episode TCP RMSE (mm) — Green=Match, Red=Diverged</div>
        {svg_ee}
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <div class="lbl" style="margin-bottom:10px;">Attributed Root-Cause Frequency</div>
        {cause_rows}
      </div>
      <div class="card">
        <div class="lbl" style="margin-bottom:8px;">Mean Visual Domain Shift 8x8 Heatmap ({html.escape(report.vision_encoder)})</div>
        <div style="display:grid;grid-template-columns:repeat(8,1fr);gap:4px;">{hm_cells}</div>
      </div>
    </div>

    <div class="card">
      <div class="lbl">Top-{len(report.worst_cases)} Worst-Case Triage (Copy Command for 3D Ghost-Arm Replay)</div>
      <table>
        <thead><tr><th>Pair ID</th><th>Outcome</th><th>Delay</th><th>TCP RMSE</th><th>Visual Dist</th><th>3D Replay Command</th></tr></thead>
        <tbody>{worst_rows}</tbody>
      </table>
    </div>

    <div class="card">
      <div class="lbl">All Paired Episodes ({report.num_pairs})</div>
      <table>
        <thead><tr><th>Pair ID</th><th>Split</th><th>Ref / Cand</th><th>Delay (ms)</th><th>Joint (rad)</th><th>TCP (mm)</th><th>Obj (mm)</th><th>Visual</th><th>Attributed Causes</th></tr></thead>
        <tbody>{pair_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>"""


def render_eval_benchmark_html(report: EvalBenchmarkReport) -> str:
    """Render a standalone dark-mode Sim-Real correlation scatter & ablation CI HTML report."""
    r_str = f"{report.pearson_r:.4f}" if report.pearson_r is not None else "N/A"
    rho_str = f"{report.spearman_rho:.4f}" if report.spearman_rho is not None else "N/A"
    gap_str = (
        f"{report.mean_abs_sim_real_gap * 100:.1f} pp"
        if report.mean_abs_sim_real_gap is not None
        else "N/A"
    )

    scatter_section = ""
    if report.checkpoints:
        svg_scatter = _svg_correlation_scatter(report)
        ckpt_rows = ""
        for ck in report.checkpoints:
            ckpt_rows += (
                f"<tr><td><code>{html.escape(ck.checkpoint_id)}</code></td>"
                f"<td>{ck.sim_successes}/{ck.sim_trials} ({ck.sim_rate*100:.1f}%) "
                f"[{ck.sim_wilson_ci_95[0]*100:.1f}%, {ck.sim_wilson_ci_95[1]*100:.1f}%]</td>"
                f"<td>{ck.real_successes}/{ck.real_trials} ({ck.real_rate*100:.1f}%) "
                f"[{ck.real_wilson_ci_95[0]*100:.1f}%, {ck.real_wilson_ci_95[1]*100:.1f}%]</td>"
                f"<td>{ck.abs_rate_gap*100:.1f} pp</td>"
                f"<td>{html.escape(ck.notes)}</td></tr>"
            )
        scatter_section = f"""
        <div class="grid2">
          <div class="card">
            <div class="lbl" style="margin-bottom:8px;">Sim vs Real Correlation Scatter (2D Wilson 95% CI)</div>
            {svg_scatter}
          </div>
          <div class="card">
            <div class="lbl">Checkpoint Sim-Real Parity Table</div>
            <table>
              <thead><tr><th>Checkpoint</th><th>Sim (95% CI)</th><th>Real (95% CI)</th><th>|Gap|</th><th>Notes</th></tr></thead>
              <tbody>{ckpt_rows}</tbody>
            </table>
          </div>
        </div>"""

    ablation_section = ""
    if report.ablation_groups:
        ab_bars = [
            (grp.policy_name, grp.total_rate, grp.total_wilson_ci_95, "#38bdf8" if i == 0 else "#22c55e")
            for i, grp in enumerate(report.ablation_groups)
        ]
        svg_ab = _svg_wilson_bars(ab_bars, width=520, height=230)
        ab_rows = ""
        for grp in report.ablation_groups:
            ab_rows += (
                f"<tr><td><strong>{html.escape(grp.policy_name)}</strong></td>"
                f"<td>{html.escape(grp.training_source)}</td>"
                f"<td>{grp.in_dist_successes}/{grp.in_dist_trials} ({grp.in_dist_rate*100:.1f}%)</td>"
                f"<td>{grp.ood_successes}/{grp.ood_trials} ({grp.ood_rate*100:.1f}%)</td>"
                f"<td>{grp.total_successes}/{grp.total_trials} ({grp.total_rate*100:.1f}%) "
                f"[{grp.total_wilson_ci_95[0]*100:.1f}%, {grp.total_wilson_ci_95[1]*100:.1f}%]</td>"
                f"<td>{grp.delta_vs_baseline_pp:+.1f} pp</td>"
                f"<td>{grp.shadow_block_count}</td>"
                f"<td>{html.escape(grp.dominant_failure_cause)}</td></tr>"
            )
        ablation_section = f"""
        <div class="card">
          <div class="lbl" style="margin-bottom:8px;">Controlled Real-Robot Ablation (Total Success Rate + Wilson 95% CI)</div>
          {svg_ab}
          <table>
            <thead><tr><th>Policy</th><th>Data Source</th><th>In-Dist</th><th>OOD</th><th>Total (Wilson 95% CI)</th><th>Δ Baseline</th><th>Shadow Blocks</th><th>Dominant Failure</th></tr></thead>
            <tbody>{ab_rows}</tbody>
          </table>
        </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>{html.escape(report.title)}</title>
<style>
  body {{ margin:0; padding:24px; background:#0f1117; color:#e6e9f0; font-family:system-ui,sans-serif; }}
  .wrap {{ max-width:1120px; margin:0 auto; display:flex; flex-direction:column; gap:16px; }}
  .card {{ background:#171a23; border:1px solid #2a3040; border-radius:10px; padding:16px; }}
  .grid3 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:14px; }}
  .kpi {{ font-size:24px; font-weight:700; font-family:monospace; color:#38bdf8; margin:4px 0; }}
  .lbl {{ font-size:12px; color:#9aa3b2; }}
  table {{ width:100%; border-collapse:collapse; font-size:12.5px; margin-top:10px; }}
  th, td {{ text-align:left; padding:7px 8px; border-bottom:1px solid #252c3d; }}
  th {{ color:#94a3b8; font-weight:600; }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="lbl">SimDiff Statistical Benchmark Report · Task: {html.escape(report.task_id)}</div>
      <h2 style="margin:6px 0;">{html.escape(report.title)}</h2>
      <div class="lbl">Sim Engine: <code>{html.escape(report.sim_engine)}</code> · Real Engine: <code>{html.escape(report.real_engine)}</code></div>
    </div>
    <div class="grid3">
      <div class="card">
        <div class="lbl">Sim-Real Linear Correlation (Pearson r)</div>
        <div class="kpi">{r_str}</div>
        <div class="lbl">Across {report.num_checkpoints} paired checkpoints</div>
      </div>
      <div class="card">
        <div class="lbl">Sim-Real Rank Correlation (Spearman ρ)</div>
        <div class="kpi" style="color:#22c55e;">{rho_str}</div>
        <div class="lbl">Predictive ranking fidelity of simulation benchmark</div>
      </div>
      <div class="card">
        <div class="lbl">Mean Absolute Sim-Real Gap</div>
        <div class="kpi" style="color:#fb923c;">{gap_str}</div>
        <div class="lbl">Ablation policy groups evaluated: {len(report.ablation_groups)}</div>
      </div>
    </div>
    {scatter_section}
    {ablation_section}
  </div>
</body>
</html>"""
