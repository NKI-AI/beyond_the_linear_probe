"""Segmentation probe: a CT foundation model + linear / decoder head, trained frozen,
with LoRA / DoRA, or fully fine-tuned.

Training ``forward(data)`` runs one crop through the backbone and head and returns
``seg_logits (B, C, D, H, W)`` at the crop resolution for the Dice+BCE loss.

Evaluation ``forward(data, seg_target, seg_mask)`` slides ``roi_size`` windows over
the whole volume (MONAI, Gaussian blending), thresholds the sigmoid at 0.5 and
returns per-case, per-class ``dice (B, C)`` and ``dice_valid (B, C)`` only; dense
logits never leave the model because the framework's inferencer keeps every model
output of a validation pass in memory. A class is valid when it is labelled
(``seg_mask``) and target or prediction has foreground.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Literal

import torch
from torch import nn

from ctfm.models.networks.seg_probe.backbones import DenseBackbone, build_dense_backbone
from ctfm.models.networks.seg_probe.heads import LinearSegHead, MultiTapSegDecoder
from ctfm.models.networks.adapters.dora import apply_dora_to_module
from ctfm.models.networks.adapters.lora import apply_lora_to_module

logger = logging.getLogger(__name__)

TrainingModeLiteral = Literal["frozen_backbone", "lora", "dora", "full_finetune"]
HeadTypeLiteral = Literal["linear", "decoder"]


def load_prefixed_weights(model: nn.Module, checkpoint_ref: str, prefix: str, max_iteration: int | None) -> int:
    """Warm-start every ``<prefix>*`` parameter of ``model`` from a prior checkpoint.

    Raises ``ValueError`` when nothing matches: a two-stage method whose warm start
    silently fell back to a random head would be indistinguishable from the cold one.
    """
    from ctfm.models.networks.adapters.probe_init import resolve_checkpoint_path

    ckpt_path = resolve_checkpoint_path(checkpoint_ref, max_iteration=max_iteration)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    source = state.get("model", state) if isinstance(state, dict) else None
    if isinstance(source, nn.Module):
        source = source.state_dict()
    if not isinstance(source, dict):
        raise ValueError(f"head_init_checkpoint {ckpt_path}: unsupported checkpoint content {type(state)}")
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in source.items():
        for p in ("_forward_module.", "module."):
            if k.startswith(p):
                k = k[len(p) :]
        cleaned[k] = v
    my_state = model.state_dict()
    loadable = {k: v for k, v in cleaned.items() if k.startswith(prefix) and k in my_state and my_state[k].shape == v.shape}
    if not loadable:
        raise ValueError(
            f"head_init_checkpoint='{checkpoint_ref}' ({ckpt_path}) has no '{prefix}*' keys compatible with this "
            f"model (head_type / num_classes mismatch?). First keys: {sorted(cleaned)[:10]}"
        )
    model.load_state_dict(loadable, strict=False)
    logger.info("Warm-started %d '%s*' tensors from %s", len(loadable), prefix, ckpt_path)
    return len(loadable)


def reinitialize_(module: nn.Module) -> int:
    """Re-initialize a ViT in place, as when training from scratch: Linear weights truncated-normal (std 0.02) with zero
    bias, norms at identity, other layers (patch-embedding convolutions) by their own ``reset_parameters``, and learned
    tokens / position embeddings truncated-normal (std 0.02). Returns the number of modules and tokens touched."""
    n = 0
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
            n += 1
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)) or "Norm" in type(m).__name__:
            if getattr(m, "weight", None) is not None:
                nn.init.ones_(m.weight)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)
            n += 1
        elif hasattr(m, "reset_parameters") and not list(m.children()):
            m.reset_parameters()
            n += 1
    for name, p in module.named_parameters(recurse=True):
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("cls_token", "pos_embed", "register_tokens", "reg_token", "mask_token", "position_embeddings"):
            nn.init.trunc_normal_(p, std=0.02)
            n += 1
    return n


class SegProbeModel(nn.Module):
    def __init__(
        self,
        backbone: str = "tapct",
        pretrained_name: str | None = None,
        num_classes: int = 1,
        head_type: HeadTypeLiteral = "linear",
        taps: list[int] | None = None,
        roi_size: tuple[int, int, int] = (12, 224, 224),
        sw_overlap: float = 0.5,
        sw_batch_size: int = 2,
        training_mode: TrainingModeLiteral = "frozen_backbone",
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        lora_target_names: tuple[str, ...] | None = None,
        lora_include_pattern: str | None = None,
        decoder_channels: int = 128,
        head_init_checkpoint: str | None = None,
        head_init_max_iteration: int | None = None,
        backbone_lr: float | None = None,
        head_lr: float | None = None,
        backbone_weight_decay: float | None = None,
        head_weight_decay: float | None = None,
        trust_remote_code: bool = True,
        random_init: bool = False,
        dice_threshold: float = 0.5,
        class_values: list[list[int]] | None = None,
        sw_output_device: str = "cpu",
        dense_backbone: DenseBackbone | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("SegProbeModel ignoring unused kwargs: %s", sorted(kwargs))
        if training_mode not in ("frozen_backbone", "lora", "dora", "full_finetune"):
            raise ValueError(f"unknown training_mode {training_mode!r}")
        if head_type not in ("linear", "decoder"):
            raise ValueError(f"unknown head_type {head_type!r}")
        self.num_classes = int(num_classes)
        self.head_type = head_type
        self.training_mode = training_mode
        self.roi_size = tuple(int(s) for s in roi_size)
        self.sw_overlap = float(sw_overlap)
        self.sw_batch_size = int(sw_batch_size)
        self.dice_threshold = float(dice_threshold)
        if class_values is not None and len(class_values) != self.num_classes:
            raise ValueError(f"class_values has {len(class_values)} entries for {self.num_classes} classes")
        self.class_values = [sorted({int(v) for v in vals}) for vals in class_values] if class_values is not None else None
        if sw_output_device not in ("cpu", "same"):
            raise ValueError("sw_output_device must be 'cpu' or 'same'")
        self.sw_output_device = sw_output_device
        self.backbone_lr = backbone_lr
        self.head_lr = head_lr
        self.backbone_weight_decay = backbone_weight_decay
        self.head_weight_decay = head_weight_decay

        self.backbone: DenseBackbone = (
            dense_backbone
            if dense_backbone is not None
            else build_dense_backbone(backbone, pretrained_name, taps, trust_remote_code)
        )
        if random_init:
            if training_mode != "full_finetune":
                raise ValueError("random_init needs training_mode='full_finetune' (a frozen random encoder is not a control)")
            n = reinitialize_(self.backbone.module)
            logger.info("random_init: re-initialized %d backbone modules / tokens (no pretrained weights).", n)
        if head_type == "linear":
            self.head: nn.Module = LinearSegHead(self.backbone.embed_dim, self.num_classes)
        else:
            self.head = MultiTapSegDecoder(
                in_channels=self.backbone.tap_channels,
                num_taps=len(self.backbone.taps),
                num_classes=self.num_classes,
                stride=self.backbone.stride,
                base_channels=int(decoder_channels),
                fuse_index=self.backbone.fuse_index,
            )
        self._configure_backbone(lora_r, lora_alpha, lora_dropout, lora_target_names, lora_include_pattern)
        if head_init_checkpoint:
            load_prefixed_weights(self, head_init_checkpoint, "head.", head_init_max_iteration)
        self._log_param_summary()

    # ------------------------------------------------------------------ setup
    def _configure_backbone(
        self,
        lora_r: int,
        lora_alpha: float,
        lora_dropout: float,
        lora_target_names: tuple[str, ...] | None,
        lora_include_pattern: str | None,
    ) -> None:
        module = self.backbone.module
        if self.training_mode == "full_finetune":
            for p in module.parameters():
                p.requires_grad_(True)
            return
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        if self.training_mode in ("lora", "dora"):
            apply = apply_lora_to_module if self.training_mode == "lora" else apply_dora_to_module
            targets = tuple(lora_target_names) if lora_target_names else tuple(self.backbone.lora_target_names)
            n = apply(
                module,
                r=int(lora_r),
                alpha=float(lora_alpha),
                dropout=float(lora_dropout),
                target_names=targets,
                include_path_pattern=lora_include_pattern,
            )
            if n == 0:
                raise RuntimeError(f"{self.training_mode}: no Linear layers matched {targets} / {lora_include_pattern!r}")
            logger.info("%s adapted %d Linear layers (targets=%s, pattern=%s)", self.training_mode, n, targets, lora_include_pattern)

    def _log_param_summary(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        bb_train = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        bb_total = sum(p.numel() for p in self.backbone.parameters())
        logger.info(
            "SegProbeModel [mode=%s, head=%s, classes=%d, roi=%s]: %d / %d trainable (%.2f%%); backbone %d / %d (%.4f%%).",
            self.training_mode,
            self.head_type,
            self.num_classes,
            self.roi_size,
            trainable,
            total,
            100.0 * trainable / max(total, 1),
            bb_train,
            bb_total,
            100.0 * bb_train / max(bb_total, 1),
        )

    def get_optimizer_param_groups(self, *, base_lr: float, base_wd: float) -> list[dict]:
        from ctfm.models.networks.optim_groups import build_backbone_head_param_groups, build_decay_param_groups

        named = list(self.named_parameters())
        if self.training_mode in ("full_finetune", "lora", "dora") and self.backbone_lr is not None and self.head_lr is not None:
            return build_backbone_head_param_groups(
                named,
                backbone_prefixes=("backbone.",),
                head_prefixes=("head.",),
                backbone_lr=float(self.backbone_lr),
                head_lr=float(self.head_lr),
                backbone_weight_decay=float(self.backbone_weight_decay if self.backbone_weight_decay is not None else base_wd),
                head_weight_decay=float(self.head_weight_decay if self.head_weight_decay is not None else base_wd),
            )
        return build_decay_param_groups(named, lr=base_lr, weight_decay=base_wd)

    def train(self, mode: bool = True) -> "SegProbeModel":  # type: ignore[override]
        super().train(mode)
        if self.training_mode == "frozen_backbone":
            self.backbone.module.eval()
        elif mode and self.training_mode in ("lora", "dora"):
            # The base weights are frozen under LoRA, so the BatchNorm running statistics stay frozen too
            # (Jolia's convolutional stem; the ViT backbones have none), as in the classification models.
            for m in self.backbone.module.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.eval()
        return self

    # ------------------------------------------------------------------ forward
    def _predict_window(self, x: torch.Tensor) -> torch.Tensor:
        grad = self.training and self.training_mode != "frozen_backbone"
        with torch.set_grad_enabled(grad and torch.is_grad_enabled()):
            feats = self.backbone.features(x)
        if self.training_mode == "frozen_backbone":
            feats = [f.detach() for f in feats]
        return self.head(feats, tuple(int(s) for s in x.shape[-3:]))

    @staticmethod
    def _dice(
        logits: torch.Tensor,
        target: torch.Tensor,
        seg_mask: torch.Tensor | None,
        threshold: float = 0.5,
        class_values: list[list[int]] | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-case, per-class Dice of ``sigmoid(logits) > threshold`` against the target.

        ``target`` is either one-hot ``(B, C, D, H, W)`` (compared ``> 0.5``) or, when
        ``class_values`` is given and it has one channel, a raw ``(B, 1, D, H, W)`` label map
        whose class ``k`` is ``isin(target, class_values[k])``.

        One class at a time on ``device``: a whole 1 mm abdomen is ~10^8 voxels, so
        materialising ``(B, C, D, H, W)`` sigmoid / bool / one-hot copies for 15 classes
        exhausted a 40 GB GPU. ``sigmoid(x) > t`` ⇔ ``x > logit(t)`` avoids the sigmoid copy.
        ``logits`` and ``target`` may live on other devices (CPU-accumulated windows).
        """
        b, c = logits.shape[:2]
        dev = device if device is not None else logits.device
        # A raw label map is one uint8 channel (a 1-class one-hot target is float).
        labelmap = class_values is not None and target.shape[1] == 1 and target.dtype == torch.uint8
        if labelmap and len(class_values) != c:  # type: ignore[arg-type]
            raise ValueError(f"class_values has {len(class_values)} entries for {c} classes")  # type: ignore[arg-type]
        if not labelmap and target.shape[1] != c:
            raise ValueError(f"target has {target.shape[1]} channels for {c} classes (uint8 label map needs class_values)")
        thr = math.log(threshold / (1.0 - threshold))
        inter = torch.zeros(b, c, dtype=torch.float64, device=dev)
        denom = torch.zeros(b, c, dtype=torch.float64, device=dev)
        lab = target[:, 0].to(dev, non_blocking=True) if labelmap else None
        for k in range(c):
            p = logits[:, k].to(dev, non_blocking=True) > thr  # (B, D, H, W) bool
            if labelmap:
                assert lab is not None and class_values is not None
                t = torch.isin(lab, torch.as_tensor(class_values[k], device=dev, dtype=lab.dtype))
            else:
                t = target[:, k].to(dev, non_blocking=True) > 0.5
            inter[:, k] = (p & t).flatten(1).sum(1).double()
            denom[:, k] = p.flatten(1).sum(1).double() + t.flatten(1).sum(1).double()
            del p, t
        valid = denom > 0
        if seg_mask is not None:
            valid = valid & seg_mask.to(valid.device).bool()
        dice = torch.where(valid, 2.0 * inter / denom.clamp(min=1.0), torch.zeros_like(inter)).float()
        return dice, valid

    def forward(
        self, data: torch.Tensor, seg_target: torch.Tensor | None = None, seg_mask: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        if data.ndim != 5:
            raise ValueError(f"expected (B, 1, D, H, W), got {tuple(data.shape)}")
        if self.training:
            return {"seg_logits": self._predict_window(data)}
        from monai.inferers import sliding_window_inference

        compute_device = data.device
        # Whole-volume logits (C × ~10^8 voxels at 1 mm) are stitched on the CPU; windows still run on the GPU.
        out_device = torch.device("cpu") if self.sw_output_device == "cpu" else compute_device
        with torch.no_grad():
            logits = sliding_window_inference(
                data,
                roi_size=list(self.roi_size),
                sw_batch_size=self.sw_batch_size,
                predictor=self._predict_window,
                overlap=self.sw_overlap,
                mode="gaussian",
                padding_mode="constant",
                cval=float(self.backbone.input_pad_value),
                sw_device=compute_device,
                device=out_device,
                progress=False,
            )
            assert isinstance(logits, torch.Tensor)
            if seg_target is None:
                return {"seg_logits": logits.float()}
            if seg_target.shape[-3:] != logits.shape[-3:]:
                raise ValueError(f"seg_target {tuple(seg_target.shape)} does not match logits {tuple(logits.shape)}")
            if seg_target.shape[1] != logits.shape[1] and not (seg_target.shape[1] == 1 and self.class_values is not None):
                raise ValueError(
                    f"seg_target has {seg_target.shape[1]} channels for {logits.shape[1]} classes; a 1-channel "
                    "label map needs class_values in the model config"
                )
            dice, valid = self._dice(
                logits, seg_target, seg_mask, self.dice_threshold, class_values=self.class_values, device=compute_device
            )
            del logits
        return {"dice": dice, "dice_valid": valid}


# Registry alias: SegProbeConfig → SegProbe
SegProbe = SegProbeModel

__all__ = ["SegProbe", "SegProbeModel", "load_prefixed_weights"]
