"""Pluggable visual patch feature extractors (optional DINOv2 semantic channel).

Zero hard runtime dependency on PyTorch or ``timm``: importing ``simdiff`` or
``simdiff.vision`` never imports ``torch``. Heavy dependencies are loaded lazily only
when ``DINOv2PatchExtractor`` is instantiated via the optional ``[dinov2]`` extra.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

from simdiff.diagnostics import MultiscalePatchExtractor, PatchFeatureExtractor

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

DINOV2_TIMM_MODEL_MAP: dict[str, str] = {
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
    "dinov2_vitb14": "vit_base_patch14_dinov2.lvd142m",
    "dinov2_vitl14": "vit_large_patch14_dinov2.lvd142m",
    "dinov2_vits14_reg": "vit_small_patch14_reg4_dinov2.lvd142m",
    "dinov2_vitb14_reg": "vit_base_patch14_reg4_dinov2.lvd142m",
}

VisionEncoderKind = Literal["multiscale", "dinov2"]
DINOv2BackendKind = Literal["auto", "timm", "torchhub"]


def _import_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for the DINOv2 visual channel. Install optional dependencies:\n"
            '  pip install -e ".[dinov2]"   # or: pip install torch timm'
        ) from exc
    return torch


def _import_timm() -> Any:
    try:
        import timm
    except ImportError as exc:
        raise RuntimeError(
            "timm is required for the 'timm' DINOv2 backend. Install optional dependencies:\n"
            '  pip install -e ".[dinov2]"   # or: pip install timm'
        ) from exc
    return timm


def _resolve_device(torch: Any, device: str) -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def _resolve_backend(backend: DINOv2BackendKind) -> Literal["timm", "torchhub"]:
    if backend == "timm":
        _import_timm()
        return "timm"
    if backend == "torchhub":
        return "torchhub"
    try:
        _import_timm()
        return "timm"
    except RuntimeError:
        return "torchhub"


class DINOv2PatchExtractor:
    """Semantic spatial patch extractor powered by pretrained DINOv2 ViT patch tokens.

    Implements ``PatchFeatureExtractor`` (plus batched ``extract_grid_batch`` for fast GPU
    evaluation across multi-frame traces). Supports ``timm`` (default, HuggingFace Hub
    compatible with no remote code execution) and ``torch.hub`` fallback, as well as direct
    ``model`` injection for deterministic offline testing without downloading weights.
    """

    # Empirically calibrated on RTX 5090 (w2_mujoco_contact_*): benign warm-lamp lighting
    # yields mean~0.021 / max~0.034; 16px camera shift yields mean~0.096; local clutter
    # yields mean~0.097 / max~0.672.
    default_shift_threshold: float = 0.08
    default_max_patch_threshold: float = 0.35

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        *,
        device: str = "auto",
        backend: DINOv2BackendKind = "auto",
        input_size: int = 224,
        patch_size: int = 14,
        batch_size: int = 16,
        model: Any | None = None,
        num_prefix_tokens: int | None = None,
    ) -> None:
        if patch_size <= 0:
            raise ValueError(f"patch_size must be positive, got {patch_size}.")
        if input_size <= 0 or input_size % patch_size != 0:
            raise ValueError(
                f"input_size ({input_size}) must be a positive multiple of patch_size ({patch_size})."
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        self._torch = _import_torch()
        self.model_name = model_name
        self.device = _resolve_device(self._torch, device)
        self.input_size = input_size
        self.patch_size = patch_size
        self.batch_size = batch_size
        self._explicit_num_prefix = num_prefix_tokens

        if model is not None:
            self.backend: Literal["timm", "torchhub", "custom"] = "custom"
            self._model: Any | None = model.to(self.device).eval()
        else:
            self.backend = _resolve_backend(backend)
            self._model = None

    @property
    def name(self) -> str:
        return f"dinov2:{self.model_name}"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        if self.backend == "timm":
            timm = _import_timm()
            timm_name = DINOV2_TIMM_MODEL_MAP.get(self.model_name, self.model_name)
            model = timm.create_model(
                timm_name,
                pretrained=True,
                num_classes=0,
                dynamic_img_size=True,
            )
        elif self.backend == "torchhub":
            model = self._torch.hub.load("facebookresearch/dinov2", self.model_name)
        else:
            raise RuntimeError("Custom DINOv2 model was unexpectedly cleared.")

        self._model = model.to(self.device).eval()
        return self._model

    def _prepare_batch_tensor(self, frames_rgb: Sequence[np.ndarray]) -> Any:
        torch = self._torch
        f_nn = torch.nn.functional

        tensors = []
        for frame in frames_rgb:
            arr = np.asarray(frame)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected RGB image of shape (H, W, 3), got {arr.shape}.")
            if arr.dtype == np.uint8:
                t = torch.from_numpy(np.ascontiguousarray(arr)).float() / 255.0
            else:
                t = torch.from_numpy(np.ascontiguousarray(arr)).float()
                if float(t.max()) > 1.0:
                    t = t / 255.0
            tensors.append(t.permute(2, 0, 1))  # (3, H, W)

        # Resize each frame individually if resolutions differ, then stack cleanly.
        same_shape = all(t.shape == tensors[0].shape for t in tensors)
        if same_shape:
            batch = torch.stack(tensors, dim=0).to(self.device)
            batch = f_nn.interpolate(
                batch,
                size=(self.input_size, self.input_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        else:
            resized = [
                f_nn.interpolate(
                    t.unsqueeze(0).to(self.device),
                    size=(self.input_size, self.input_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )[0]
                for t in tensors
            ]
            batch = torch.stack(resized, dim=0)

        mean = torch.tensor(IMAGENET_MEAN, device=self.device, dtype=batch.dtype).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=self.device, dtype=batch.dtype).view(1, 3, 1, 1)
        return (batch - mean) / std

    def _tokens_to_spatial_grid(
        self,
        features: Any,
        model: Any,
        *,
        grid_size: int,
    ) -> Any:
        torch = self._torch
        f_nn = torch.nn.functional
        patch_grid = self.input_size // self.patch_size
        expected_patches = patch_grid * patch_grid

        if isinstance(features, dict):
            if "x_norm_patchtokens" in features:
                patch_tokens = features["x_norm_patchtokens"]
            elif "x_prenorm" in features:
                raw = features["x_prenorm"]
                n_pref = self._resolve_prefix_tokens(model, raw.shape[1], expected_patches)
                patch_tokens = raw[:, n_pref:, :]
            else:
                raise ValueError(
                    f"Unsupported DINOv2 feature dict keys: {sorted(features.keys())}."
                )
        elif features.ndim == 4:
            # Direct (B, D, H_p, W_p) spatial feature map
            pooled = f_nn.adaptive_avg_pool2d(features, (grid_size, grid_size))
            grid = pooled.permute(0, 2, 3, 1)
            return f_nn.normalize(grid, p=2.0, dim=-1, eps=1e-8)
        elif features.ndim == 3:
            n_pref = self._resolve_prefix_tokens(model, features.shape[1], expected_patches)
            patch_tokens = features[:, n_pref:, :]
        else:
            raise ValueError(f"Unsupported DINOv2 feature shape: {tuple(features.shape)}.")

        if patch_tokens.shape[1] != expected_patches:
            raise ValueError(
                f"Expected {expected_patches} ({patch_grid}x{patch_grid}) patch tokens, "
                f"got {patch_tokens.shape[1]}."
            )

        b, _, d = patch_tokens.shape
        spatial = patch_tokens.reshape(b, patch_grid, patch_grid, d).permute(0, 3, 1, 2)
        pooled = f_nn.adaptive_avg_pool2d(spatial, (grid_size, grid_size))
        grid = pooled.permute(0, 2, 3, 1)  # (B, grid_size, grid_size, D)
        return f_nn.normalize(grid, p=2.0, dim=-1, eps=1e-8)

    def _resolve_prefix_tokens(self, model: Any, total_tokens: int, expected_patches: int) -> int:
        if self._explicit_num_prefix is not None:
            return self._explicit_num_prefix
        inferred = getattr(model, "num_prefix_tokens", None)
        if isinstance(inferred, int) and total_tokens - inferred == expected_patches:
            return inferred
        diff = total_tokens - expected_patches
        if diff >= 0:
            return diff
        raise ValueError(
            f"Backbone emitted {total_tokens} tokens, fewer than expected "
            f"{expected_patches} spatial patches."
        )

    def extract_grid_batch(
        self,
        frames_rgb: Sequence[np.ndarray],
        grid_size: int = 8,
    ) -> np.ndarray:
        """Extract L2-normalized ``(N, grid_size, grid_size, D)`` patch grids in batches."""
        if grid_size <= 0:
            raise ValueError(f"grid_size must be positive, got {grid_size}.")
        if len(frames_rgb) == 0:
            return np.empty((0, grid_size, grid_size, 0), dtype=np.float32)

        model = self._ensure_model()
        outputs: list[np.ndarray] = []
        with self._torch.no_grad():
            for start in range(0, len(frames_rgb), self.batch_size):
                chunk = frames_rgb[start : start + self.batch_size]
                batch_tensor = self._prepare_batch_tensor(chunk)
                feats = (
                    model.forward_features(batch_tensor)
                    if hasattr(model, "forward_features")
                    else model(batch_tensor)
                )
                grid = self._tokens_to_spatial_grid(feats, model, grid_size=grid_size)
                outputs.append(grid.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outputs, axis=0)

    def extract_grid(self, rgb_uint8: np.ndarray, grid_size: int = 8) -> np.ndarray:
        """Extract L2-normalized ``(grid_size, grid_size, D)`` patch embeddings for one RGB frame."""
        return self.extract_grid_batch([rgb_uint8], grid_size=grid_size)[0]


def create_vision_extractor(
    encoder: VisionEncoderKind = "multiscale",
    *,
    dinov2_model: str = "dinov2_vits14",
    device: str = "auto",
    backend: DINOv2BackendKind = "auto",
    input_size: int = 224,
) -> PatchFeatureExtractor:
    """Factory creating either the zero-dependency multiscale or optional DINOv2 extractor."""
    if encoder == "multiscale":
        return MultiscalePatchExtractor()
    if encoder == "dinov2":
        return DINOv2PatchExtractor(
            model_name=dinov2_model,
            device=device,
            backend=backend,
            input_size=input_size,
        )
    raise ValueError(f"Unknown vision encoder '{encoder}'. Expected 'multiscale' or 'dinov2'.")
