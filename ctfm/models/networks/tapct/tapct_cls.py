"""TAP-CT-B-3D backbone + classification heads (linear / attention, frozen / LoRA / FT).

Feature extraction mirrors the TAP-CT paper / HF pipeline
(https://huggingface.co/fomofo/tap-ct-b-3d, arXiv:2512.00872):
full-volume coverage via sliding ``(12, 224, 224)`` windows (overlap 0.75),
per-window ``[CLS]`` embeddings, then mean or ABMIL pooling for classification.
"""

from __future__ import annotations

import logging
import types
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
FeatureModeLiteral = Literal["sliding_window", "multi_crop_cls"]

# TAP-CT official intensity stats (HU after clip to [-1008, 822]).
TAPCT_HU_MEAN = -86.8086
TAPCT_HU_STD = 322.6347


def _sdpa_attention_forward(self: nn.Module, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
    """Drop-in replacement for the TAP-CT (DINOv2-style) ``Attention.forward``.

    The remote code only uses xFormers' memory-efficient kernel when xFormers is
    installed; otherwise it materialises ``softmax(q kᵀ)`` explicitly. A 12×224×224
    window is 2357 tokens (patch 4×8×8), so that is 12 heads × 2357² values per
    layer per window — several GB of saved activations per window under
    gradients, which makes LoRA / full fine-tuning OOM even for a handful of
    windows. ``F.scaled_dot_product_attention`` computes the same function with
    O(N) memory (default scale = head_dim^-0.5, matching ``self.scale``).
    """
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    drop = self.attn_drop.p if (self.training and isinstance(self.attn_drop, nn.Dropout)) else 0.0
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=drop)
    x = x.transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x))


def patch_tapct_attention_to_sdpa(vit: nn.Module) -> int:
    """Route every TAP-CT attention block through SDPA; returns the number patched."""
    n = 0
    for m in vit.modules():
        if type(m).__name__ in ("Attention", "MemEffAttention") and all(
            hasattr(m, a) for a in ("qkv", "proj", "num_heads", "attn_drop", "proj_drop")
        ):
            m.forward = types.MethodType(_sdpa_attention_forward, m)  # type: ignore[method-assign]
            n += 1
    return n


class TapCTClsModel(nn.Module):
    """Classify CT volumes with a TAP-CT-B-3D encoder + lightweight probe."""

    def __init__(
        self,
        pretrained_name: str = "fomofo/tap-ct-b-3d",
        num_tasks: int = 1,
        training_mode: TrainingModeLiteral = "frozen_backbone",
        feature_mode: FeatureModeLiteral = "multi_crop_cls",
        roi_size: tuple[int, int, int] = (12, 224, 224),
        sw_overlap: float = 0.75,
        sw_batch_size: int = 4,
        num_crops: int = 4,
        cover_full_volume: bool = True,
        max_train_windows: int | None = None,
        head_type: HeadTypeLiteral = "linear",
        hidden_dim: int = 768,
        head_dropout: float = 0.2,
        probe_num_layers: int = 2,
        probe_num_heads: int = 8,
        probe_mlp_ratio: float = 4.0,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        lora_target_names: tuple[str, ...] = ("qkv", "proj", "fc1", "fc2"),
        lora_include_pattern: str | None = None,
        lora_rank_stabilized: bool = False,
        trust_remote_code: bool = True,
        normalize_input: bool = True,
        probe_init_checkpoint: str | None = None,
        probe_init_max_iteration: int | None = None,
        backbone_lr: float | None = None,
        head_lr: float | None = None,
        backbone_weight_decay: float | None = None,
        backbone_layer_decay: float | None = None,
        head_weight_decay: float | None = None,
        # Window-bag ABMIL (TAP-CT paper classification: ABMIL over SW [CLS])
        multi_crop_abmil: bool = False,
        multi_crop_pool: str = "abmil",
        bag_attn_hidden: int = 128,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("TapCTClsModel ignoring unused kwargs: %s", sorted(kwargs))

        self.num_tasks = int(num_tasks)
        self.training_mode = training_mode
        self.backbone_lr = backbone_lr
        self.head_lr = head_lr
        self.backbone_weight_decay = backbone_weight_decay
        self.backbone_layer_decay = backbone_layer_decay
        self.head_weight_decay = head_weight_decay
        self.feature_mode = feature_mode
        self.roi_size = tuple(int(x) for x in roi_size)
        self.sw_overlap = float(sw_overlap)
        self.sw_batch_size = int(sw_batch_size)
        self.num_crops = int(num_crops)
        self.cover_full_volume = bool(cover_full_volume)
        self.max_train_windows = int(max_train_windows) if max_train_windows is not None else None
        self.head_type = head_type
        self.embed_dim = int(hidden_dim)
        self.normalize_input = bool(normalize_input)
        self.multi_crop_abmil = bool(multi_crop_abmil)
        self.multi_crop_pool = str(multi_crop_pool)
        if self.multi_crop_abmil and self.feature_mode != "multi_crop_cls":
            raise ValueError("multi_crop_abmil requires feature_mode='multi_crop_cls'")
        if self.multi_crop_abmil and self.multi_crop_pool not in {"abmil", "mean", "sum", "max"}:
            raise ValueError(f"Unknown multi_crop_pool={self.multi_crop_pool!r}")

        from transformers import AutoModel

        logger.info("Loading TAP-CT backbone from '%s' ...", pretrained_name)
        self.backbone = AutoModel.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        # HF wrapper nests the ViT under `.model`
        self._vit = getattr(self.backbone, "model", self.backbone)
        n_attn = patch_tapct_attention_to_sdpa(self.backbone)
        if n_attn == 0:
            raise RuntimeError("TAP-CT backbone has no recognisable attention blocks to patch (remote code changed?).")
        logger.info("TAP-CT: %d attention blocks routed through scaled_dot_product_attention.", n_attn)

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
                backbone_prefixes=("backbone.", "_vit."),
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
        """Warm-start ``probe.*`` weights from a prior frozen lin/attn checkpoint (LP-FT)."""
        from ctfm.models.networks.adapters.probe_init import resolve_checkpoint_path

        ckpt_path = resolve_checkpoint_path(checkpoint_ref, max_iteration=max_iteration)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            other = state["model"]
            if isinstance(other, nn.Module):
                source_state = other.state_dict()
            elif isinstance(other, dict):
                source_state = other
            else:
                logger.warning("probe_init_checkpoint: unsupported model type %s; skipping.", type(other))
                return
        elif isinstance(state, dict):
            source_state = state
        else:
            logger.warning("probe_init_checkpoint: unsupported checkpoint type %s; skipping.", type(state))
            return

        cleaned: dict[str, torch.Tensor] = {}
        for k, v in source_state.items():
            kk = k
            for prefix in ("_forward_module.", "module."):
                if kk.startswith(prefix):
                    kk = kk[len(prefix) :]
            cleaned[kk] = v

        my_state = self.state_dict()
        # Prefer probe keys only (backbone stays HF-pretrained + fresh LoRA).
        loadable = {
            k: v
            for k, v in cleaned.items()
            if k.startswith("probe.") and k in my_state and my_state[k].shape == v.shape
        }
        if not loadable:
            # A warm start that silently falls back to a random head would make the
            # two-stage method indistinguishable from the cold one. Fail instead.
            raise ValueError(
                f"probe_init_checkpoint='{checkpoint_ref}' ({ckpt_path}) has no probe.* keys compatible "
                f"with this model (head_type/num_tasks mismatch?). First keys: {sorted(cleaned)[:10]}"
            )
        missing = self.load_state_dict(loadable, strict=False)
        logger.info(
            "Warm-started %d probe params from probe_init_checkpoint='%s' (unexpected=%d).",
            len(loadable),
            ckpt_path,
            len(missing.unexpected_keys),
        )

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
                "TAP-CT %s: adapted %d Linear layers (targets=%s, rank_stabilized=%s).",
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
            logger.info("TAP-CT attention_finetune: unfroze %d attention modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("attention_finetune requested but no attention modules matched lora_target_names.")
        elif training_mode == "mlp_finetune":
            # MLP-only fine-tuning (control for attention-only tuning): the modules holding the Linear layers named in
            # lora_target_names (fc1 / fc2) are trained in full, attention and everything else stay frozen.
            n_mod, n_par = unfreeze_attention_modules(
                self.backbone, target_names=lora_target_names, include_path_pattern=lora_include_pattern
            )
            logger.info("TAP-CT mlp_finetune: unfroze %d MLP modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("mlp_finetune requested but no modules matched lora_target_names.")

    def _log_param_summary(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        bb_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        bb_tot = sum(p.numel() for p in self.backbone.parameters())
        logger.info(
            "TapCTClsModel [mode=%s, feature=%s, head=%s, tasks=%d]: "
            "%d / %d trainable (%.2f%%); backbone %d / %d (%.4f%%).",
            self.training_mode,
            self.feature_mode,
            self.head_type,
            self.num_tasks,
            trainable,
            total,
            100.0 * trainable / max(total, 1),
            bb_train,
            bb_tot,
            100.0 * bb_train / max(bb_tot, 1),
        )

    def train(self, mode: bool = True) -> "TapCTClsModel":  # type: ignore[override]
        super().train(mode)
        if self.training_mode == "frozen_backbone":
            self.backbone.eval()
        return self

    def _tapct_normalize(self, data: torch.Tensor) -> torch.Tensor:
        """Clip to TAP-CT HU window and apply official z-score."""
        data = data.clamp(-1008.0, 822.0)
        return (data - TAPCT_HU_MEAN) / TAPCT_HU_STD

    def _pad_value(self) -> float:
        """Depth-padding fill: air at the lower end of the TAP-CT HU window (after z-score if applied)."""
        air = -1008.0
        return (air - TAPCT_HU_MEAN) / TAPCT_HU_STD if self.normalize_input else air

    def _ensure_min_roi(self, data: torch.Tensor) -> torch.Tensor:
        """Normalize (optional) and pad/interpolate so volume covers ``roi_size``."""
        if data.ndim != 5:
            raise ValueError(f"Expected (B,1,D,H,W), got {tuple(data.shape)}")
        if self.normalize_input:
            data = self._tapct_normalize(data)
        rd, rh, rw = self.roi_size
        _, _, d, h, w = data.shape
        # spatial resize to roi H/W if needed
        if h != rh or w != rw:
            data = F.interpolate(data, size=(d, rh, rw), mode="trilinear", align_corners=False)
            _, _, d, h, w = data.shape
        fill = self._pad_value()
        if d < rd:
            pad_d = rd - d
            data = F.pad(data, (0, 0, 0, 0, 0, pad_d), mode="constant", value=fill)
            d = data.shape[2]
        # depth divisible by patch size 4
        if d % 4 != 0:
            data = F.pad(data, (0, 0, 0, 0, 0, 4 - (d % 4)), mode="constant", value=fill)
        return data

    def _encode_window(self, windows: torch.Tensor, reshape: bool) -> torch.Tensor:
        """Run backbone on ``(B,1,12,224,224)`` windows."""
        if self.training_mode == "frozen_backbone":
            with torch.no_grad():
                out = self.backbone(windows, reshape=reshape)
        else:
            out = self.backbone(windows, reshape=reshape)
        if reshape:
            return out.last_hidden_state  # (B, C, d, h, w)
        assert out.pooler_output is not None
        return out.pooler_output  # (B, C)

    def _features_sliding_window(self, data: torch.Tensor) -> torch.Tensor:
        from monai.inferers import SlidingWindowInferer

        data = self._ensure_min_roi(data)
        inferer = SlidingWindowInferer(
            roi_size=list(self.roi_size),
            sw_batch_size=self.sw_batch_size,
            overlap=self.sw_overlap,
            mode="gaussian",
        )

        def _pred(x: torch.Tensor) -> torch.Tensor:
            return self._encode_window(x, reshape=True)

        if self.training_mode == "frozen_backbone":
            with torch.no_grad():
                feat = inferer(data, _pred)
        else:
            feat = inferer(data, _pred)
        return feat  # (B, C, D', H', W')

    def _depth_window_starts(self, depth: int, roi_d: int) -> list[int]:
        """Axial window starts covering ``depth`` with ``sw_overlap`` (paper: 0.75)."""
        max_z0 = max(0, depth - roi_d)
        if max_z0 == 0:
            return [0]
        if self.cover_full_volume:
            stride = max(1, int(round(roi_d * (1.0 - self.sw_overlap))))
            z0s = list(range(0, max_z0 + 1, stride))
            if z0s[-1] != max_z0:
                z0s.append(max_z0)
            return z0s
        # Legacy sparse bag (not paper pipeline).
        if self.training and max_z0 > 0:
            return torch.randint(0, max_z0 + 1, (self.num_crops,), device="cpu").tolist()
        return [
            int(round(i * max_z0 / max(self.num_crops - 1, 1))) for i in range(self.num_crops)
        ]

    def _multi_crop_cls_stack(self, data: torch.Tensor) -> torch.Tensor:
        """Per-window CLS embeddings ``(B, K, C)`` covering the volume (paper pipeline)."""
        data = self._ensure_min_roi(data)
        rd, rh, rw = self.roi_size
        _, _, d, h, w = data.shape
        # In-plane must match ROI (HF resize to (z, 224, 224)); pad/crop if needed.
        if h != rh or w != rw:
            data = F.interpolate(data, size=(d, rh, rw), mode="trilinear", align_corners=False)
            _, _, d, h, w = data.shape
        z0s = self._depth_window_starts(d, rd)
        if self.training and self.max_train_windows is not None and len(z0s) > self.max_train_windows:
            # Random subset of the full-coverage tiling (sorted to keep depth order).
            keep = torch.randperm(len(z0s))[: self.max_train_windows].sort().values.tolist()
            z0s = [z0s[i] for i in keep]
        b = int(data.shape[0])
        cls_chunks: list[torch.Tensor] = []
        bs = max(1, self.sw_batch_size)
        fill = self._pad_value()
        for i in range(0, len(z0s), bs):
            batch_z = z0s[i : i + bs]
            crops = []
            for z0 in batch_z:
                crop = data[:, :, z0 : z0 + rd, :rh, :rw]
                if crop.shape[2] < rd:
                    crop = F.pad(crop, (0, 0, 0, 0, 0, rd - crop.shape[2]), mode="constant", value=fill)
                crops.append(crop)
            # Stack windows on batch dim: (B*K, 1, rd, rh, rw)
            stacked = torch.cat(crops, dim=0)
            emb = self._encode_window(stacked, reshape=False)  # (B*K, C)
            k = len(batch_z)
            emb = emb.view(k, b, -1).transpose(0, 1).contiguous()  # (B, K, C)
            cls_chunks.append(emb)
        return torch.cat(cls_chunks, dim=1)

    def _features_multi_crop_cls(self, data: torch.Tensor) -> torch.Tensor:
        return self._multi_crop_cls_stack(data).mean(dim=1)  # (B, C)

    def _probe_from_cls_bag(
        self, inst: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Pool SW ``[CLS]`` bag ``(B,K,C)`` → logits for *any* head / method.

        * ``multi_crop_abmil``: ABMIL / mean / sum / max over windows, then probe.
        * ``head_type=linear``: mean CLS → linear.
        * ``head_type=attention``: AttentiveProbe over all window CLS (K as depth).
        """
        b, k, _ = inst.shape
        crop_attn: torch.Tensor | None = None
        if self.multi_crop_abmil:
            pool = self.multi_crop_pool
            if pool == "abmil":
                assert self.crop_abmil is not None
                emb, crop_attn = self.crop_abmil(inst)
            elif pool == "mean":
                emb = inst.mean(dim=1)
                crop_attn = torch.full((b, k), 1.0 / k, device=inst.device, dtype=inst.dtype)
            elif pool == "sum":
                emb = inst.sum(dim=1)
                crop_attn = torch.ones((b, k), device=inst.device, dtype=inst.dtype)
            elif pool == "max":
                emb, _ = inst.max(dim=1)
                crop_attn = torch.full((b, k), 1.0 / k, device=inst.device, dtype=inst.dtype)
            else:
                raise ValueError(f"Unknown multi_crop_pool={pool!r}")
            if self.head_type != "linear":
                logits = self.probe(emb[:, :, None, None, None])
            else:
                logits = self.probe(emb)
            return logits, emb, crop_attn

        emb = inst.mean(dim=1)
        if self.head_type == "linear":
            logits = self.probe(emb)
        else:
            # Full bag into AttentiveProbe: (B, C, K, 1, 1) — every window used.
            feat = inst.transpose(1, 2).unsqueeze(-1).unsqueeze(-1)
            logits = self.probe(feat)
        return logits, emb, crop_attn

    def forward(self, data: torch.Tensor) -> dict[str, torch.Tensor]:
        if self.feature_mode == "sliding_window":
            feat = self._features_sliding_window(data)
            if self.head_type == "linear":
                emb = feat.mean(dim=(2, 3, 4))
                logits = self.probe(emb)
            else:
                logits = self.probe(feat)
                emb = feat.mean(dim=(2, 3, 4))
            return {
                "logits": logits,
                "probabilities": torch.sigmoid(logits),
                "cls_embedding": emb,
            }
        if self.feature_mode == "multi_crop_cls":
            # Same full-volume SW CLS bag for lin / attn / lora / babmil / fullft.
            inst = self._multi_crop_cls_stack(data)  # (B, K, C)
            logits, emb, crop_attn = self._probe_from_cls_bag(inst)
            out = {
                "logits": logits,
                "probabilities": torch.sigmoid(logits),
                "cls_embedding": emb,
            }
            if crop_attn is not None:
                out["crop_mil_attention"] = crop_attn
            return out
        raise ValueError(f"Unknown feature_mode={self.feature_mode!r}")


# Registry alias: TapCTClsConfig → TapCTCls
TapCTCls = TapCTClsModel

__all__ = ["TapCTCls", "TapCTClsModel", "TAPCT_HU_MEAN", "TAPCT_HU_STD"]
