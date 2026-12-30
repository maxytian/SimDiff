"""Deterministic offline tests for optional DINOv2 semantic visual channel."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

import simdiff.cli as cli_mod
from simdiff.cli import _write_synthetic_demo_trace, main
from simdiff.diagnostics import MultiscalePatchExtractor, compare_traces, render_comparison_html
from simdiff.vision import DINOv2PatchExtractor, create_vision_extractor


def _make_mock_timm_vit(torch_mod: object, *, num_prefix_tokens: int = 5, dim: int = 16) -> object:
    """Create a deterministic offline ViT-like module emitting (B, prefix + 256, dim) tokens."""
    torch = torch_mod

    class _MockTimmDINOv2(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.num_prefix_tokens = num_prefix_tokens
            # Deterministic fixed-seed patchify conv (14x14 patches -> 16x16 grid for 224x224)
            gen = torch.Generator().manual_seed(42)
            self.proj = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14, bias=True)
            with torch.no_grad():
                self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * 0.2)
                self.proj.bias.copy_(torch.linspace(-0.3, 0.3, dim))

        def forward_features(self, x: object) -> object:
            # x: (B, 3, 224, 224) -> (B, dim, 16, 16) -> (B, 256, dim)
            feat = self.proj(x)
            b, d, h, w = feat.shape
            patches = feat.permute(0, 2, 3, 1).reshape(b, h * w, d)
            prefix = torch.ones((b, self.num_prefix_tokens, d), device=patches.device) * 9.0
            return torch.cat([prefix, patches], dim=1)

    return _MockTimmDINOv2()


def _make_mock_torchhub_vit(torch_mod: object, *, dim: int = 16) -> object:
    """Create a deterministic offline module matching facebookresearch/dinov2 dict output."""
    torch = torch_mod

    class _MockHubDINOv2(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(7)
            self.proj = torch.nn.Conv2d(3, dim, kernel_size=14, stride=14, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.randn(self.proj.weight.shape, generator=gen) * 0.25)

        def forward_features(self, x: object) -> dict[str, object]:
            feat = self.proj(x)
            b, d, h, w = feat.shape
            return {"x_norm_patchtokens": feat.permute(0, 2, 3, 1).reshape(b, h * w, d)}

    return _MockHubDINOv2()


def test_missing_torch_raises_clean_install_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify core multiscale stays torch-free and CLI emits actionable [dinov2] install hint."""
    ref_dir = _write_synthetic_demo_trace(
        tmp_path / "ref",
        run_id="ref",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    cand_dir = _write_synthetic_demo_trace(
        tmp_path / "cand",
        run_id="cand",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=1,
        slip_drop=False,
    )

    real_import = builtins.__import__

    def _block_torch(name: str, *args: object, **kwargs: object) -> object:
        if name == "torch" or name.startswith("torch."):
            raise ImportError("Simulated missing torch")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_torch)
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    ext = create_vision_extractor("multiscale")
    assert isinstance(ext, MultiscalePatchExtractor)

    with pytest.raises(RuntimeError, match=r'pip install -e "\.\[dinov2\]"'):
        create_vision_extractor("dinov2")

    runner = CliRunner()
    res_cmp = runner.invoke(
        main,
        ["compare", str(ref_dir), str(cand_dir), "--vision-encoder", "dinov2"],
    )
    assert res_cmp.exit_code != 0
    assert 'pip install -e ".[dinov2]"' in res_cmp.output

    res_rep = runner.invoke(
        main,
        [
            "replay",
            str(ref_dir),
            str(cand_dir),
            "--vision-encoder",
            "dinov2",
            "--out",
            str(tmp_path / "x.rrd"),
        ],
    )
    assert res_rep.exit_code != 0
    assert 'pip install -e ".[dinov2]"' in res_rep.output


def test_dinov2_extractor_mock_timm_and_torchhub_batch_equivalence() -> None:
    """Verify prefix stripping, L2 normalization, batching, adaptive pooling, and localization."""
    torch = pytest.importorskip("torch")

    with pytest.raises(ValueError, match="multiple of patch_size"):
        DINOv2PatchExtractor(device="cpu", input_size=225, model=_make_mock_timm_vit(torch))

    # 1. timm-style backbone with 5 prefix tokens (CLS + 4 registers)
    ext_timm = DINOv2PatchExtractor(
        model_name="dinov2_vits14_reg",
        device="cpu",
        input_size=224,
        batch_size=2,
        model=_make_mock_timm_vit(torch, num_prefix_tokens=5, dim=16),
    )
    assert ext_timm.name == "dinov2:dinov2_vits14_reg"

    rng = np.random.default_rng(123)
    f0 = rng.integers(20, 220, size=(96, 128, 3), dtype=np.uint8)
    f1 = f0.copy()
    # Inject a strong localized visual distractor ONLY in the bottom-right quadrant
    f1[48:, 64:, :] = np.array([250, 20, 20], dtype=np.uint8)
    f2 = rng.integers(30, 180, size=(120, 160, 3), dtype=np.uint8)  # different resolution!

    g0 = ext_timm.extract_grid(f0, grid_size=8)
    g1 = ext_timm.extract_grid(f1, grid_size=8)
    assert g0.shape == (8, 8, 16)
    assert g0.dtype == np.float32
    assert np.allclose(np.linalg.norm(g0, axis=-1), 1.0, atol=1e-5)

    # Batch path (with mixed resolutions + chunking across batch_size=2) matches single-frame
    g_batch = ext_timm.extract_grid_batch([f0, f1, f2], grid_size=8)
    assert g_batch.shape == (3, 8, 8, 16)
    assert np.allclose(g_batch[0], g0, atol=1e-5)
    assert np.allclose(g_batch[1], g1, atol=1e-5)
    assert np.allclose(g_batch[2], ext_timm.extract_grid(f2, grid_size=8), atol=1e-5)

    # Spatial localization check: top-left unchanged (~0), bottom-right strongly shifted (>0.2)
    cos_dist = np.clip(1.0 - np.sum(g0 * g1, axis=-1), 0.0, 2.0)
    assert float(np.mean(cos_dist[:3, :3])) < 1e-4
    assert float(np.mean(cos_dist[5:, 5:])) > 0.25

    # Arbitrary grid_size works via adaptive_avg_pool2d
    g4 = ext_timm.extract_grid(f0, grid_size=4)
    assert g4.shape == (4, 4, 16)
    assert np.allclose(np.linalg.norm(g4, axis=-1), 1.0, atol=1e-5)

    # 2. torch.hub dict-style backbone
    ext_hub = DINOv2PatchExtractor(
        model_name="dinov2_vits14",
        device="cpu",
        model=_make_mock_torchhub_vit(torch, dim=16),
    )
    gh = ext_hub.extract_grid(f0, grid_size=8)
    assert gh.shape == (8, 8, 16)
    assert np.allclose(np.linalg.norm(gh, axis=-1), 1.0, atol=1e-5)


def test_compare_traces_and_cli_with_mock_dinov2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify batched DINOv2 integration across compare_traces, HTML report, and CLI."""
    torch = pytest.importorskip("torch")

    ref_dir = _write_synthetic_demo_trace(
        tmp_path / "ref_sim",
        run_id="ref_sim",
        source_type="sim",
        engine="mujoco",
        delay_steps=0,
        slip_drop=False,
    )
    cand_dir = _write_synthetic_demo_trace(
        tmp_path / "cand_real",
        run_id="cand_real",
        source_type="real",
        engine="b601_rs_hardware",
        delay_steps=2,
        slip_drop=True,
    )

    batch_calls = 0

    class _CountingDINOv2(DINOv2PatchExtractor):
        def extract_grid_batch(self, frames_rgb, grid_size: int = 8) -> np.ndarray:  # type: ignore[override]
            nonlocal batch_calls
            batch_calls += 1
            return super().extract_grid_batch(frames_rgb, grid_size=grid_size)

    ext = _CountingDINOv2(
        model_name="dinov2_vits14",
        device="cpu",
        model=_make_mock_timm_vit(torch, num_prefix_tokens=1, dim=16),
    )
    rep = compare_traces(ref_dir, cand_dir, feature_extractor=ext)
    assert rep.visual.encoder_name == "dinov2:dinov2_vits14"
    assert rep.visual.evaluated_frames == 12
    assert batch_calls == 2  # ref batch + cand batch
    html = render_comparison_html(rep)
    assert "dinov2:dinov2_vits14" in html

    # Also test localized max-patch trigger: small distractor with high peak cosine distance
    class _LocalizedPeakExtractor(DINOv2PatchExtractor):
        def extract_grid_batch(self, frames_rgb, grid_size: int = 8) -> np.ndarray:  # type: ignore[override]
            n = len(frames_rgb)
            arr = np.zeros((n, grid_size, grid_size, 4), dtype=np.float32)
            arr[..., 0] = 1.0
            # Differentiate cand frames slightly on a single patch (mean ~ 0.0156, max = 1.0)
            if float(np.mean(frames_rgb[0])) > 50.0:
                arr[:, 0, 0, 0] = 0.0
                arr[:, 0, 0, 1] = 1.0
            return arr

    peak_ext = _LocalizedPeakExtractor(
        model_name="dinov2_vits14",
        device="cpu",
        model=_make_mock_timm_vit(torch, num_prefix_tokens=1, dim=16),
    )
    rep_peak = compare_traces(ref_dir, cand_dir, feature_extractor=peak_ext)
    assert rep_peak.visual.mean_patch_cosine_dist < 0.08
    assert rep_peak.visual.max_patch_cosine_dist >= 0.35
    assert "visual_domain_shift" in rep_peak.attributed_causes
    # Explicit visual_shift_thresh overrides default max-patch heuristic
    rep_override = compare_traces(
        ref_dir, cand_dir, feature_extractor=peak_ext, visual_shift_thresh=0.50
    )
    assert "visual_domain_shift" not in rep_override.attributed_causes

    # Verify CLI compare & replay wire --vision-encoder dinov2 end-to-end
    monkeypatch.setattr(cli_mod, "create_vision_extractor", lambda *args, **kwargs: ext)
    runner = CliRunner()
    out_html = tmp_path / "dinov2_report.html"
    res_cmp = runner.invoke(
        main,
        [
            "compare",
            str(ref_dir),
            str(cand_dir),
            "--vision-encoder",
            "dinov2",
            "--dinov2-model",
            "dinov2_vits14",
            "--device",
            "cpu",
            "--out-html",
            str(out_html),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    cmp_json = json.loads(res_cmp.output)
    assert cmp_json["visual"]["encoder_name"] == "dinov2:dinov2_vits14"
    assert "dinov2:dinov2_vits14" in out_html.read_text(encoding="utf-8")

    # Also test replay --vision-encoder dinov2 if rerun is installed
    pytest.importorskip("rerun")
    out_rrd = tmp_path / "dinov2_replay.rrd"
    res_rep = runner.invoke(
        main,
        [
            "replay",
            str(ref_dir),
            str(cand_dir),
            "--vision-encoder",
            "dinov2",
            "--no-video",
            "--out",
            str(out_rrd),
        ],
    )
    assert res_rep.exit_code == 0, res_rep.output
    rep_json = json.loads(res_rep.output.split("\n\n[SimDiff]")[0])
    assert rep_json["visual_encoder"] == "dinov2:dinov2_vits14"
    assert out_rrd.is_file() and out_rrd.stat().st_size > 2048


def test_core_import_isolation_never_loads_torch_or_timm() -> None:
    """Verify importing simdiff and running simdiff demo never eagerly loads torch/timm/rerun."""
    code = (
        "import sys, tempfile\n"
        "import simdiff\n"
        "from click.testing import CliRunner\n"
        "from simdiff.cli import main\n"
        "with tempfile.TemporaryDirectory() as td:\n"
        "    res = CliRunner().invoke(main, ['demo', '--work-dir', td])\n"
        "    assert res.exit_code == 0, res.output\n"
        "bad = [m for m in ('torch', 'timm', 'rerun', 'mujoco') if m in sys.modules]\n"
        "assert not bad, f'Unexpected eager imports: {bad}'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
