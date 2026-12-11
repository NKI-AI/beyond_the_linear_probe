"""Pillar-0 Atlas backbone + classification heads (same probe styles as TAP/VoCo).

Method mapping (config knobs, not separate classes)::

    lin        → training_mode=frozen_backbone, head_type=linear,  feature_mode=pooled
    attn       → frozen_backbone, head_type=attention, feature_mode=spatial
    lora       → training_mode=lora, head_type=attention (or linear)
    lora_deep  → lora + broader lora_include_pattern / higher r
    fullft     → training_mode=full_finetune
    babmil     → multi_crop_abmil=true
    lorag      → lora + probe_init_checkpoint=null
    lpft       → lora + probe_init_checkpoint=<lin ckpt>
    attn_lpft  → lora + probe_init_checkpoint=<attn ckpt>
"""

from __future__ import annotations

import logging
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from ctfm.models.networks.adapters.attentive_probe import AttentiveProbe
from ctfm.models.networks.adapters.lora import apply_lora_to_module
from ctfm.models.networks.adapters.dora import apply_dora_to_module
from ctfm.models.networks.adapters.lora import unfreeze_attention_modules

logger = logging.getLogger(__name__)

TrainingModeLiteral = Literal["frozen_backbone", "lora", "dora", "attention_finetune", "mlp_finetune", "full_finetune"]
HeadTypeLiteral = Literal["linear", "attention"]
FeatureModeLiteral = Literal["pooled", "spatial"]


# RATE-Evals ``configs/model/pillar0.yaml`` MR defaults
_MR_NORM_MEAN = 0.289
_MR_NORM_STD = 0.198


def _mr_percentiles(flat: torch.Tensor, q_lo: float, q_hi: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Percentiles for large volumes — ``torch.quantile`` fails above ~16M elems."""
    import numpy as np

    x = flat.detach().float().reshape(-1)
    # Cap work: stratified subsample keeps p20/p99 stable for breast MR volumes.
    max_n = 4_000_000
    if x.numel() > max_n:
        step = int(x.numel() // max_n)
        x = x[::step][:max_n]
    vals = np.percentile(x.cpu().numpy(), [q_lo * 100.0, q_hi * 100.0])
    lo = torch.tensor(float(vals[0]), device=flat.device, dtype=torch.float32)
    hi = torch.tensor(float(vals[1]), device=flat.device, dtype=torch.float32)
    return lo, hi


def _mr_window(volume: torch.Tensor, window: str = "high_contrast") -> torch.Tensor:
    """Per-sample MR intensity window → [0, 1]. Matches RVE ``PERCENTILE_WINDOWS['MR']``.

    ``high_contrast`` = p20–p99 (Pillar-0 / RATE-Evals ``mr_window_type``).
    ``volume`` is ``(B, C, D, H, W)``.
    """
    if window in ("none", ""):
        return volume
    out = torch.empty_like(volume)
    for b in range(volume.shape[0]):
        for c in range(volume.shape[1]):
            v = volume[b, c]
            flat = v.reshape(-1).float()
            if window == "minmax":
                lo = flat.min()
                hi = flat.max()
            else:  # high_contrast ≈ RVE MR percentiles 20–99
                lo, hi = _mr_percentiles(flat, 0.20, 0.99)
            denom = (hi - lo).clamp_min(1e-6)
            out[b, c] = ((v.float() - lo) / denom).clamp(0.0, 1.0).to(dtype=volume.dtype)
    return out


def _mr_normalize(
    volume: torch.Tensor,
    mean: float = _MR_NORM_MEAN,
    std: float = _MR_NORM_STD,
) -> torch.Tensor:
    """RATE-Evals Pillar-0 MR channel normalize after windowing."""
    return (volume - float(mean)) / max(float(std), 1e-6)


# RATE-Evals / RAVE ``ANATOMICAL_WINDOWS['CT']`` + ``minmax`` → 11 channels (``ct_window_type=all``).
_CT_ANATOMICAL_WINDOWS: dict[str, tuple[float, float]] = {
    "lung": (-600.0, 1500.0),
    "mediastinum": (50.0, 400.0),
    "abdomen": (40.0, 400.0),
    "liver": (80.0, 150.0),
    "bone": (400.0, 1800.0),
    "brain": (40.0, 80.0),
    "subdural": (75.0, 215.0),
    "stroke": (40.0, 40.0),
    "temporal_bone": (600.0, 2800.0),
    "soft_tissue": (50.0, 350.0),
}
_CT_ALL_WINDOW_NAMES: tuple[str, ...] = tuple(_CT_ANATOMICAL_WINDOWS.keys()) + ("minmax",)


def _ct_apply_one(volume: torch.Tensor, center: float, width: float) -> torch.Tensor:
    """HU center/width → [0, 1]. ``volume`` is ``(D, H, W)``."""
    lo = center - width / 2.0
    hi = center + width / 2.0
    denom = max(hi - lo, 1e-6)
    return ((volume.float() - lo) / denom).clamp(0.0, 1.0)


def _ct_window_all(volume: torch.Tensor) -> torch.Tensor:
    """Expand ``(B, 1|C, D, H, W)`` HU → ``(B, 11, D, H, W)`` via all CT windows + minmax."""
    B, _C, D, H, W = volume.shape
    src = volume[:, 0]
    out = torch.empty((B, len(_CT_ALL_WINDOW_NAMES), D, H, W), device=volume.device, dtype=volume.dtype)
    for b in range(B):
        v = src[b]
        for i, name in enumerate(_CT_ALL_WINDOW_NAMES):
            if name == "minmax":
                lo = v.float().amin()
                hi = v.float().amax()
                denom = (hi - lo).clamp_min(1e-6)
                out[b, i] = ((v.float() - lo) / denom).clamp(0.0, 1.0).to(dtype=volume.dtype)
            else:
                center, width = _CT_ANATOMICAL_WINDOWS[name]
                out[b, i] = _ct_apply_one(v, center, width).to(dtype=volume.dtype)
    return out


class Pillar0ClsModel(nn.Module):
    """Classify volumes with a Pillar-0 encoder + lightweight probe."""

    def __init__(
        self,
        pretrained_name: str = "YalaLab/Pillar0-BreastMRI",
        modality: str = "breast_mr",
        num_tasks: int = 1,
        training_mode: TrainingModeLiteral = "frozen_backbone",
        feature_mode: FeatureModeLiteral = "pooled",
        head_type: HeadTypeLiteral = "linear",
        hidden_dim: int = 1152,
        head_dropout: float = 0.2,
        probe_num_layers: int = 2,
        probe_num_heads: int = 8,
        probe_mlp_ratio: float = 4.0,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        lora_target_names: tuple[str, ...] = (
            "qkv",
            "proj",
            "fc1",
            "fc2",
            "q_proj",
            "k_proj",
            "v_proj",
            "out_proj",
        ),
        lora_include_pattern: str | None = None,
        lora_rank_stabilized: bool = False,
        trust_remote_code: bool = True,
        normalize_input: bool = True,
        mr_window_type: str = "high_contrast",
        apply_mr_normalization: bool = False,
        mr_normalize_mean: float = _MR_NORM_MEAN,
        mr_normalize_std: float = _MR_NORM_STD,
        ct_window_type: str = "all",
        apply_ct_normalization: bool = False,
        ct_normalize_mean: float = _MR_NORM_MEAN,
        ct_normalize_std: float = _MR_NORM_STD,
        probe_init_checkpoint: str | None = None,
        probe_init_max_iteration: int | None = None,
        backbone_lr: float | None = None,
        head_lr: float | None = None,
        backbone_weight_decay: float | None = None,
        backbone_layer_decay: float | None = None,
        head_weight_decay: float | None = None,
        multi_crop_abmil: bool = False,
        num_crops: int = 4,
        crop_depth: int = 96,  # must be divisible by BreastMRI patch_size D=6 / HeadCT D=4
        multi_crop_pool: str = "abmil",
        bag_attn_hidden: int = 128,
        max_spatial_tokens: int = 4096,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("Pillar0ClsModel ignoring unused kwargs: %s", sorted(kwargs))

        self.modality = str(modality)
        self.num_tasks = int(num_tasks)
        self.training_mode = training_mode
        self.backbone_lr = backbone_lr
        self.head_lr = head_lr
        self.backbone_weight_decay = backbone_weight_decay
        self.backbone_layer_decay = backbone_layer_decay
        self.head_weight_decay = head_weight_decay
        self.feature_mode = feature_mode
        self.head_type = head_type
        self.embed_dim = int(hidden_dim)
        self.normalize_input = bool(normalize_input)
        self.mr_window_type = str(mr_window_type)
        # RATE-Evals default apply_normalization: false — window only unless enabled.
        self.apply_mr_normalization = bool(apply_mr_normalization)
        self.mr_normalize_mean = float(mr_normalize_mean)
        self.mr_normalize_std = float(mr_normalize_std)
        self.ct_window_type = str(ct_window_type)
        self.apply_ct_normalization = bool(apply_ct_normalization)
        self.ct_normalize_mean = float(ct_normalize_mean)
        self.ct_normalize_std = float(ct_normalize_std)
        self.multi_crop_abmil = bool(multi_crop_abmil)
        self.max_spatial_tokens = int(max_spatial_tokens)
        self.num_crops = int(num_crops)
        self.crop_depth = int(crop_depth)
        self.multi_crop_pool = str(multi_crop_pool)
        if self.multi_crop_abmil and self.multi_crop_pool not in {"abmil", "mean", "sum", "max"}:
            raise ValueError(f"Unknown multi_crop_pool={self.multi_crop_pool!r}")
        if self.head_type == "attention" and self.feature_mode == "pooled" and not self.multi_crop_abmil:
            logger.warning(
                "head_type=attention with feature_mode=pooled degenerates to a 1×1×1 map; "
                "prefer feature_mode=spatial for attn probes."
            )

        from transformers import AutoModel
        from transformers.modeling_utils import PreTrainedModel

        # transformers>=5 expects ``all_tied_weights_keys`` on remote-code models;
        # Pillar-0 CLIPMultimodalAtlas only defines ``_tied_weights_keys``.
        if not getattr(PreTrainedModel, "_pillar0_tied_keys_patched", False):
            _orig_move = PreTrainedModel._move_missing_keys_from_meta_to_device

            def _move_missing_keys_from_meta_to_device(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                if not hasattr(self, "all_tied_weights_keys"):
                    tied = getattr(self, "_tied_weights_keys", None) or {}
                    try:
                        object.__setattr__(self, "all_tied_weights_keys", tied)
                    except Exception:
                        self.__dict__["all_tied_weights_keys"] = tied
                return _orig_move(self, *args, **kwargs)

            PreTrainedModel._move_missing_keys_from_meta_to_device = (  # type: ignore[method-assign]
                _move_missing_keys_from_meta_to_device
            )
            PreTrainedModel._pillar0_tied_keys_patched = True  # type: ignore[attr-defined]

        logger.info("Loading Pillar-0 backbone from '%s' (modality=%s) ...", pretrained_name, modality)
        self.backbone = self._load_backbone(AutoModel, pretrained_name, trust_remote_code)
        # CLIPMultimodalAtlas nests visual under .model.visual or .model
        inner = getattr(self.backbone, "model", self.backbone)
        self._visual = getattr(inner, "visual", inner)
        # Prefer embed dim from the HF model when available
        for attr in ("embed_dim", "hidden_dim", "hidden_size"):
            if hasattr(self._visual, attr):
                try:
                    self.embed_dim = int(getattr(self._visual, attr))
                    break
                except Exception:
                    pass

        self._configure_backbone(
            training_mode=training_mode,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_target_names=tuple(lora_target_names),
            lora_include_pattern=lora_include_pattern,
            lora_rank_stabilized=lora_rank_stabilized,
        )

        if head_type == "linear":
            self.probe = nn.Sequential(
                nn.Dropout(head_dropout),
                nn.Linear(self.embed_dim, self.num_tasks),
            )
        elif head_type == "attention":
            self.probe = AttentiveProbe(
                in_channels=self.embed_dim,
                num_classes=self.num_tasks,
                hidden_dim=self.embed_dim,
                num_attn_layers=probe_num_layers,
                num_heads=probe_num_heads,
                mlp_ratio=probe_mlp_ratio,
                head_dropout=head_dropout,
            )
        else:
            raise ValueError(f"Unknown head_type={head_type!r}")

        self.crop_abmil: nn.Module | None = None
        if self.multi_crop_abmil and self.multi_crop_pool == "abmil":
            from ctfm.models.networks.adapters.abmil import GatedAttentionMILPool

            self.crop_abmil = GatedAttentionMILPool(self.embed_dim, int(bag_attn_hidden))

        if probe_init_checkpoint:
            self._maybe_load_probe_init(probe_init_checkpoint, max_iteration=probe_init_max_iteration)

        self._log_param_summary()

    def _load_backbone(self, auto_model: type, pretrained_name: str, trust_remote_code: bool) -> nn.Module:
        """Load the Hugging Face backbone (subclasses can return a sub-module, e.g. only the vision tower)."""
        return auto_model.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)

    def get_optimizer_param_groups(self, *, base_lr: float, base_wd: float) -> list[dict]:
        from ctfm.models.networks.optim_groups import (
            build_backbone_head_param_groups,
            build_decay_param_groups,
        )

        named = list(self.named_parameters())
        if (
            self.training_mode in ("full_finetune", "attention_finetune", "mlp_finetune", "lora", "dora")
            and self.backbone_lr is not None
            and self.head_lr is not None
        ):
            return build_backbone_head_param_groups(
                named,
                backbone_prefixes=("backbone.",),
                head_prefixes=("probe.", "crop_abmil."),
                backbone_lr=float(self.backbone_lr),
                head_lr=float(self.head_lr),
                backbone_weight_decay=float(
                    self.backbone_weight_decay if self.backbone_weight_decay is not None else base_wd
                ),
                head_weight_decay=float(self.head_weight_decay if self.head_weight_decay is not None else base_wd),
                backbone_layer_decay=self.backbone_layer_decay,
            )
        return build_decay_param_groups(named, lr=base_lr, weight_decay=base_wd)

    def _maybe_load_probe_init(self, checkpoint_ref: str, max_iteration: int | None = None) -> None:
        from ctfm.models.networks.adapters.probe_init import resolve_checkpoint_path

        ckpt_path = resolve_checkpoint_path(checkpoint_ref, max_iteration=max_iteration)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            other = state["model"]
            source_state = other.state_dict() if isinstance(other, nn.Module) else other
        elif isinstance(state, dict):
            source_state = state
        else:
            logger.warning("probe_init_checkpoint: unsupported type %s; skipping.", type(state))
            return

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in source_state.items():
            kk = k
            for prefix in ("_forward_module.", "module."):
                if kk.startswith(prefix):
                    kk = kk[len(prefix) :]
            cleaned[kk] = v

        my_state = self.state_dict()
        loadable = {
            k: v
            for k, v in cleaned.items()
            if k.startswith("probe.") and k in my_state and my_state[k].shape == v.shape
        }
        if not loadable:
            raise ValueError(
                f"probe_init_checkpoint='{checkpoint_ref}' ({ckpt_path}) has no probe.* keys compatible "
                f"with this model (head_type/num_tasks mismatch?). First keys: {sorted(cleaned)[:10]}"
            )
        self.load_state_dict(loadable, strict=False)
        logger.info("Warm-started %d probe params from %s.", len(loadable), ckpt_path)

    def _configure_backbone(
        self,
        training_mode: TrainingModeLiteral,
        lora_r: int,
        lora_alpha: float,
        lora_dropout: float,
        lora_target_names: tuple[str, ...],
        lora_include_pattern: str | None,
        lora_rank_stabilized: bool = False,
    ) -> None:
        if training_mode == "full_finetune":
            for p in self.backbone.parameters():
                p.requires_grad_(True)
            return

        for p in self.backbone.parameters():
            p.requires_grad_(False)

        if training_mode in ("lora", "dora"):
            kwargs = dict(
                r=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                target_names=lora_target_names,
                include_path_pattern=lora_include_pattern,
            )
            if training_mode == "lora":
                n = apply_lora_to_module(self.backbone, rank_stabilized=lora_rank_stabilized, **kwargs)
            else:
                n = apply_dora_to_module(self.backbone, **kwargs)
            logger.info(
                "Pillar-0 %s: adapted %d Linear layers (targets=%s, rank_stabilized=%s).",
                training_mode, n, lora_target_names, lora_rank_stabilized if training_mode == "lora" else "n/a",
            )
            if n == 0:
                raise RuntimeError(f"{training_mode} requested but no Linear layers matched lora_target_names.")
        elif training_mode == "attention_finetune":
            # Attention-only fine-tuning: every attention module that LoRA would adapt is trained in
            # full (q/k/v and output projections with their biases); the rest of the backbone stays frozen.
            n_mod, n_par = unfreeze_attention_modules(
                self.backbone, target_names=lora_target_names, include_path_pattern=lora_include_pattern
            )
            logger.info("Pillar-0 attention_finetune: unfroze %d attention modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("attention_finetune requested but no attention modules matched lora_target_names.")
        elif training_mode == "mlp_finetune":
            # MLP-only fine-tuning (control for attention-only tuning): the modules holding the Linear layers named in
            # lora_target_names (fc1 / fc2) are trained in full, attention and everything else stay frozen.
            n_mod, n_par = unfreeze_attention_modules(
                self.backbone, target_names=lora_target_names, include_path_pattern=lora_include_pattern
            )
            logger.info("Pillar-0 mlp_finetune: unfroze %d MLP modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("mlp_finetune requested but no modules matched lora_target_names.")

    def _log_param_summary(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        bb_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        bb_tot = sum(p.numel() for p in self.backbone.parameters())
        logger.info(
            "Pillar0ClsModel [mode=%s, feature=%s, head=%s, tasks=%d, modality=%s]: "
            "%d / %d trainable (%.2f%%); backbone %d / %d (%.4f%%).",
            self.training_mode,
            self.feature_mode,
            self.head_type,
            self.num_tasks,
            self.modality,
            trainable,
            total,
            100.0 * trainable / max(total, 1),
            bb_train,
            bb_tot,
            100.0 * bb_train / max(bb_tot, 1),
        )

    def train(self, mode: bool = True) -> "Pillar0ClsModel":  # type: ignore[override]
        super().train(mode)
        if self.training_mode == "frozen_backbone":
            self.backbone.eval()
        elif mode and self.training_mode in ("lora", "dora", "attention_finetune", "mlp_finetune"):
            # Base weights are frozen under LoRA; keep the stem BatchNorm running
            # statistics frozen as well (batch size is 1, so train-mode BN would drift).
            for m in self.backbone.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    def _expected_in_chans(self) -> int:
        """Atlas modality ``in_chans`` (BreastMRI breast_mr → 3)."""
        try:
            modal = self._visual.model_config["modalities"][self.modality]
            return int(modal.get("in_chans", 1))
        except Exception:
            return 3 if "breast" in self.modality.lower() else 1

    def _match_in_chans(self, data: torch.Tensor) -> torch.Tensor:
        """Repeat/truncate channels to match the backbone stem (UCSF BMR uses 3 phases)."""
        need = self._expected_in_chans()
        have = int(data.shape[1])
        if have == need:
            return data
        if have == 1 and need > 1:
            return data.repeat(1, need, 1, 1, 1)
        if have > need:
            return data[:, :need]
        # pad by repeating last channel
        reps = []
        for i in range(need):
            reps.append(data[:, min(i, have - 1) : min(i, have - 1) + 1])
        return torch.cat(reps, dim=1)

    def _prep_input(self, data: torch.Tensor) -> torch.Tensor:
        if data.ndim != 5:
            raise ValueError(f"Expected (B,C,D,H,W), got {tuple(data.shape)}")
        out = data
        mod = self.modality.lower()
        if self.normalize_input and ("mr" in mod or mod.endswith("_mr")):
            out = _mr_window(out, self.mr_window_type)
            if self.apply_mr_normalization and self.mr_window_type not in ("none", ""):
                out = _mr_normalize(out, self.mr_normalize_mean, self.mr_normalize_std)
        elif self.normalize_input and ("ct" in mod or mod.endswith("_ct")):
            # HeadCT / ChestCT / AbdomenCT: RATE-Evals ``ct_window_type=all`` → 11 channels.
            if self.ct_window_type in ("all", "default", ""):
                out = _ct_window_all(out)
            elif self.ct_window_type not in ("none",):
                # Single named anatomical window → 1 channel (then `_match_in_chans` may expand).
                if self.ct_window_type not in _CT_ANATOMICAL_WINDOWS and self.ct_window_type != "minmax":
                    raise ValueError(f"Unknown ct_window_type={self.ct_window_type!r}")
                B, _C, D, H, W = out.shape
                src = out[:, 0]
                ch = torch.empty((B, 1, D, H, W), device=out.device, dtype=out.dtype)
                for b in range(B):
                    v = src[b]
                    if self.ct_window_type == "minmax":
                        lo = v.float().amin()
                        hi = v.float().amax()
                        denom = (hi - lo).clamp_min(1e-6)
                        ch[b, 0] = ((v.float() - lo) / denom).clamp(0.0, 1.0).to(dtype=out.dtype)
                    else:
                        center, width = _CT_ANATOMICAL_WINDOWS[self.ct_window_type]
                        ch[b, 0] = _ct_apply_one(v, center, width).to(dtype=out.dtype)
                out = ch
            if self.apply_ct_normalization and self.ct_window_type not in ("none",):
                out = _mr_normalize(out, self.ct_normalize_mean, self.ct_normalize_std)
        elif not self.normalize_input:
            pass
        out = self._match_in_chans(out)
        return out

    def _extract_pooled(self, data: torch.Tensor) -> torch.Tensor:
        """``(B, C)`` vision embedding via HF ``extract_vision_feats``."""
        payload = {self.modality: data}
        encode = getattr(self.backbone, "extract_vision_feats", None)
        if encode is None:
            # Fallback: some snapshots expose the method one level down
            encode = getattr(getattr(self.backbone, "model", self.backbone), "extract_vision_feats", None)
        if encode is None:
            raise RuntimeError(
                "Pillar-0 checkpoint has no extract_vision_feats; cannot run feature_mode=pooled."
            )

        def _call() -> torch.Tensor:
            out = encode(payload)
            if isinstance(out, dict):
                out = out.get("pooled") or out.get("features") or next(iter(out.values()))
            if not isinstance(out, torch.Tensor):
                out = torch.as_tensor(out, device=data.device)
            if out.ndim > 2:
                out = out.flatten(1)
            return out.float()

        if self.training_mode == "frozen_backbone":
            with torch.no_grad():
                return _call()
        return _call()

    def _extract_spatial(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(activ (B,C,D,H,W), pooled (B,C))`` via Atlas visual when possible."""
        visual = self._visual
        if not hasattr(visual, "build_scales"):
            emb = self._extract_pooled(data)
            return emb[:, :, None, None, None], emb

        from einops import rearrange

        bsz = data.shape[0]
        x, _grid = visual.build_scales({self.modality: data}, batch=None)
        modal_config = visual.model_config["modalities"][self.modality]
        image_size = modal_config["image_size"]
        merge_ratio = modal_config["merge_ratio"]
        local2global = modal_config["local2global"]
        patch_size = modal_config["patch_size"]
        multiscale_layout = visual.prepare_multiscale_layout(
            img_size=image_size,
            merge_ratio=merge_ratio,
            local2global=local2global,
            patch_size=patch_size,
        )
        grid_sizes = [layout["grid_size"] for layout in multiscale_layout]

        multiscale_feats = []
        for level, atlas_model in enumerate(visual.atlas_models):
            is_last = len(x) == 1 or level == len(visual.atlas_models) - 1
            x = atlas_model(
                x,
                grid_sizes=grid_sizes[level:],
                multiscale_layout=multiscale_layout[level:],
                merge_ratio=merge_ratio,
                local2global=local2global,
                modality=self.modality,
            )
            if not is_last:
                multiscale_feats.append(x[0])
                x = x[1:]
        multiscale_feats.append(x[0])

        feats_for_head = []
        for i, scale_tokens in enumerate(multiscale_feats):
            if math.prod(grid_sizes[i]) > 1 and scale_tokens.ndim == 3:
                feats_for_head.append(rearrange(scale_tokens, "(b nw) k c -> b (nw k) c", b=bsz))
            elif scale_tokens.ndim == 3 and scale_tokens.shape[0] == bsz:
                feats_for_head.append(scale_tokens)
            else:
                feats_for_head.append(rearrange(scale_tokens, "(b nw) k c -> b (nw k) c", b=bsz))

        if visual.multiscale_feats:
            pooled_parts = [visual.maxpool(s.transpose(1, 2)).squeeze(2) for s in feats_for_head]
            pooled = torch.cat(pooled_parts, dim=1)
        else:
            pooled = visual.maxpool(feats_for_head[0].transpose(1, 2)).squeeze(2)
        pooled = F.normalize(pooled, dim=-1)

        if visual.multiscale_feats and len(feats_for_head) > 1:
            # Every Atlas scale as one token set, (B, C, N, 1, 1). Scale ``s`` keeps its
            # own channel block ``[off_s, off_s + c_s)`` — the same layout the official
            # multiscale pooled embedding uses — so the token space matches ``pooled``.
            # (Using only the last scale left attention heads with 8 tokens of a
            # zero-padded 2³ grid; nearest-upsampling to the stem grid would instead
            # repeat tokens and blow up self-attention memory.)
            # A scale with more tokens than ``max_spatial_tokens`` (BreastMRI / HeadCT stem
            # grid: 32³ ≈ 33k) is average-pooled on its own grid to fit; self-attention over
            # the raw grid is quadratic and OOMs.
            budget = int(getattr(self, "max_spatial_tokens", 4096))
            blocks: list[torch.Tensor] = []
            offset = 0
            for i, s in enumerate(feats_for_head):
                c = int(s.shape[-1])
                if s.shape[1] > budget:
                    layout = multiscale_layout[i]
                    m0, m1, m2 = layout["window_dims"]
                    g0, g1, g2 = layout["grid_size"]
                    grid = rearrange(
                        s, "b (g2 g0 g1 m2 m0 m1) c -> b c (g2 m2) (g0 m0) (g1 m1)",
                        g2=g2, g1=g1, g0=g0, m2=m2, m1=m1, m0=m0,
                    )
                    factor = int(math.ceil((s.shape[1] / budget) ** (1.0 / 3.0)))
                    grid = F.avg_pool3d(grid, kernel_size=factor, stride=factor, ceil_mode=True)
                    s = grid.flatten(2).transpose(1, 2)
                padded = F.pad(s, (offset, max(0, self.embed_dim - offset - c)))[..., : self.embed_dim]
                blocks.append(padded)
                offset += c
            activ = torch.cat(blocks, dim=1).transpose(1, 2)[:, :, :, None, None].contiguous()
        else:
            # Single scale at its native grid.
            layout = multiscale_layout[-1]
            scale = feats_for_head[-1]
            m0, m1, m2 = layout["window_dims"]
            g0, g1, g2 = layout["grid_size"]
            activ = rearrange(
                scale,
                "b (g2 g0 g1 m2 m0 m1) c -> b c (g2 m2) (g0 m0) (g1 m1)",
                g2=g2,
                g1=g1,
                g0=g0,
                m2=m2,
                m1=m1,
                m0=m0,
            )
            if activ.shape[1] != self.embed_dim:
                if activ.shape[1] > self.embed_dim:
                    activ = activ[:, : self.embed_dim]
                else:
                    activ = F.pad(activ, (0, 0, 0, 0, 0, 0, 0, self.embed_dim - activ.shape[1]))

        if pooled.shape[-1] != self.embed_dim:
            if pooled.shape[-1] > self.embed_dim:
                pooled = pooled[:, : self.embed_dim]
            else:
                pooled = F.pad(pooled, (0, self.embed_dim - pooled.shape[-1]))

        return activ, pooled

    def _encode_volume(self, data: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Return ``(spatial_or_None, pooled)``."""
        data = self._prep_input(data)
        if self.feature_mode == "spatial" or (self.head_type == "attention" and not self.multi_crop_abmil):
            if self.training_mode == "frozen_backbone":
                with torch.no_grad():
                    activ, pooled = self._extract_spatial(data)
            else:
                activ, pooled = self._extract_spatial(data)
            return activ, pooled
        pooled = self._extract_pooled(data)
        return None, pooled

    def _expected_image_size_dhw(self) -> tuple[int, int, int]:
        """Atlas modality image_size as ``(D, H, W)``. Config stores ``[H, W, D]``."""
        try:
            h, w, d = self._visual.model_config["modalities"][self.modality]["image_size"]
            return int(d), int(h), int(w)
        except Exception:
            return 192, 384, 384

    def _pad_to_expected_size(self, crop: torch.Tensor) -> torch.Tensor:
        """Pad/crop a ``(B,C,d,h,w)`` tensor to the backbone's fixed ``image_size``."""
        ed, eh, ew = self._expected_image_size_dhw()
        _, _, d, h, w = crop.shape

        def _axis_pad(size: int, target: int) -> tuple[int, int]:
            if size >= target:
                return 0, 0
            pad = target - size
            return pad // 2, pad - pad // 2

        # Center-crop if larger than expected
        if d > ed:
            z0 = (d - ed) // 2
            crop = crop[:, :, z0 : z0 + ed]
            d = ed
        if h > eh:
            y0 = (h - eh) // 2
            crop = crop[:, :, :, y0 : y0 + eh]
            h = eh
        if w > ew:
            x0 = (w - ew) // 2
            crop = crop[:, :, :, :, x0 : x0 + ew]
            w = ew

        pd0, pd1 = _axis_pad(d, ed)
        ph0, ph1 = _axis_pad(h, eh)
        pw0, pw1 = _axis_pad(w, ew)
        if pd0 or pd1 or ph0 or ph1 or pw0 or pw1:
            crop = F.pad(crop, (pw0, pw1, ph0, ph1, pd0, pd1))
        return crop

    def _multi_crop_stack(self, data: torch.Tensor) -> torch.Tensor:
        """Depth crops → pooled CLS stack ``(B, K, C)``.

        Crops are padded back to the Atlas fixed ``image_size`` (BreastMRI:
        192×384×384) so stem / multiscale layouts stay valid.
        """
        data = self._prep_input(data)
        _, _, d, _, _ = data.shape
        ed, _, _ = self._expected_image_size_dhw()
        # Crop window along depth; always pad/crop to expected D for the backbone.
        rd = min(self.crop_depth, d, ed)
        if rd < 1:
            rd = min(d, ed)
        max_z0 = max(0, d - rd)
        if self.training and max_z0 > 0:
            z0s = torch.randint(0, max_z0 + 1, (self.num_crops,), device=data.device).tolist()
        elif max_z0 == 0:
            z0s = [0] * self.num_crops
        else:
            z0s = [int(round(i * max_z0 / max(self.num_crops - 1, 1))) for i in range(self.num_crops)]
        cls_list = []
        for z0 in z0s:
            crop = data[:, :, z0 : z0 + rd]
            crop = self._pad_to_expected_size(crop)
            cls_list.append(self._extract_pooled(crop))
        return torch.stack(cls_list, dim=1)

    def _full_volume_token_bag(self, data: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pillar/RATE paper: full Atlas volume → spatial tokens as MIL bag ``(B,N,C)``."""
        data = self._prep_input(data)
        if self.training_mode == "frozen_backbone":
            with torch.no_grad():
                activ, pooled = self._extract_spatial(data)
        else:
            activ, pooled = self._extract_spatial(data)
        # (B, C, D', H', W') → (B, N, C)
        inst = activ.flatten(2).transpose(1, 2).contiguous()
        if inst.shape[-1] != self.embed_dim:
            if inst.shape[-1] > self.embed_dim:
                inst = inst[..., : self.embed_dim]
            else:
                inst = F.pad(inst, (0, self.embed_dim - inst.shape[-1]))
        return inst, pooled

    def forward(self, data: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.multi_crop_abmil:
            # Full-volume spatial-token bag (not sparse depth crops) — paper covers
            # the whole Atlas grid; ABMIL selects tokens within that volume.
            inst, pooled = self._full_volume_token_bag(data)
            b, k, _ = inst.shape
            pool = self.multi_crop_pool
            if pool == "abmil":
                assert self.crop_abmil is not None
                emb, crop_attn = self.crop_abmil(inst)
            elif pool == "mean":
                emb = inst.mean(dim=1)
                crop_attn = torch.full((b, k), 1.0 / k, device=data.device, dtype=inst.dtype)
            elif pool == "sum":
                emb = inst.sum(dim=1)
                crop_attn = torch.ones((b, k), device=data.device, dtype=inst.dtype)
            else:
                emb, _ = inst.max(dim=1)
                crop_attn = torch.full((b, k), 1.0 / k, device=data.device, dtype=inst.dtype)
            if self.head_type == "linear":
                logits = self.probe(emb)
            else:
                logits = self.probe(emb[:, :, None, None, None])
            return {
                "logits": logits,
                "probabilities": torch.sigmoid(logits),
                "cls_embedding": emb if emb is not None else pooled,
                "crop_mil_attention": crop_attn,
            }

        spatial, pooled = self._encode_volume(data)
        if self.head_type == "linear":
            logits = self.probe(pooled)
        else:
            feat = spatial if spatial is not None else pooled[:, :, None, None, None]
            logits = self.probe(feat)
        return {
            "logits": logits,
            "probabilities": torch.sigmoid(logits),
            "cls_embedding": pooled,
        }


# Registry alias: Pillar0ClsConfig → Pillar0Cls
Pillar0Cls = Pillar0ClsModel

__all__ = ["Pillar0Cls", "Pillar0ClsModel"]
