"""SPECTRE-Large (https://huggingface.co/cclaess/SPECTRE-Large) + lightweight probes.

SPECTRE embeds a CT scan as a grid of non-overlapping ``128×128×64`` crops ((H, W, D) =
(X, Y, Z) in RAS): a ViT-Large backbone (24 blocks, 1080-d, 512 patch tokens + CLS per
crop) encodes every crop, each crop is pooled to ``[CLS, mean(patch tokens)]`` and a
4-block "feature combiner" ViT attends over the crop grid (rotary position on the grid)
and returns one CLS token for the scan plus one token per crop.

This wrapper keeps that pipeline for every adaptation method (same tokens for ``lin``,
``attn``, LoRA, ABMIL and full fine-tuning):

* ``lin``: the combiner CLS token → dropout → linear heads.
* ``attn``: :class:`AttentiveProbe` over the ``N + 1`` combiner tokens.
* ``babmil``: gated ABMIL over the ``N`` crop tokens.
* ``lora``: LoRA on the attention projections (``q`` / ``kv``) of the backbone and
  combiner blocks; ``lora_include_pattern`` restricts it (late blocks).
* ``full_finetune``: everything trains, backbone / head parameter groups.

Input is the dataset tensor ``(B, 1, D, H, W)`` already windowed to ``[0, 1]`` with the
SPECTRE HU window ``[-1000, 1000]``; ``input_axes="xyz"`` permutes it to the
``(X, Y, Z)`` layout SPECTRE was pretrained on (pair with dataset ``orientation: RAS``).
Volumes are tiled exactly as SPECTRE's own ``window_scan`` (centre crop to a multiple of
the crop size, depth varying fastest). Training can use a random contiguous sub-grid of
at most ``max_train_crops`` crops (eval always uses the full grid).
"""

from __future__ import annotations

import logging
from typing import Literal

import torch
import torch.nn as nn

from ctfm.models.networks.adapters.attentive_probe import AttentiveProbe
from ctfm.models.networks.adapters.lora import apply_lora_to_module
from ctfm.models.networks.adapters.dora import apply_dora_to_module
from ctfm.models.networks.adapters.lora import unfreeze_attention_modules

logger = logging.getLogger(__name__)

TrainingModeLiteral = Literal["frozen_backbone", "lora", "dora", "attention_finetune", "mlp_finetune", "full_finetune"]
HeadTypeLiteral = Literal["linear", "attention"]
FeatureModeLiteral = Literal["combiner", "backbone_cls"]


class SpectreClsModel(nn.Module):
    """Classify CT volumes with SPECTRE-Large + linear / attention / ABMIL probe."""

    def __init__(
        self,
        pretrained_name: str = "cclaess/SPECTRE-Large",
        num_tasks: int = 1,
        training_mode: TrainingModeLiteral = "frozen_backbone",
        feature_mode: FeatureModeLiteral = "combiner",
        crop_size: tuple[int, int, int] = (128, 128, 64),
        input_axes: str = "xyz",
        max_crops_per_forward: int = 16,
        max_train_crops: int | None = None,
        head_type: HeadTypeLiteral = "linear",
        head_dropout: float = 0.2,
        probe_num_layers: int = 2,
        probe_num_heads: int = 8,
        probe_mlp_ratio: float = 4.0,
        lora_r: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.1,
        lora_target_names: tuple[str, ...] = ("q", "kv"),
        lora_include_pattern: str | None = None,
        lora_rank_stabilized: bool = False,
        trust_remote_code: bool = True,
        probe_init_checkpoint: str | None = None,
        probe_init_max_iteration: int | None = None,
        backbone_lr: float | None = None,
        head_lr: float | None = None,
        backbone_weight_decay: float | None = None,
        backbone_layer_decay: float | None = None,
        head_weight_decay: float | None = None,
        multi_crop_abmil: bool = False,
        multi_crop_pool: str = "abmil",
        bag_attn_hidden: int = 128,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            logger.debug("SpectreClsModel ignoring unused kwargs: %s", sorted(kwargs))
        self.num_tasks = int(num_tasks)
        self.training_mode = training_mode
        self.feature_mode = feature_mode
        self.crop_size = tuple(int(c) for c in crop_size)
        self.input_axes = str(input_axes).lower().strip()
        if self.input_axes not in {"zyx", "xyz"}:
            raise ValueError(f"input_axes must be 'zyx' or 'xyz', got {input_axes!r}")
        self.max_crops_per_forward = max(1, int(max_crops_per_forward))
        self.max_train_crops = int(max_train_crops) if max_train_crops is not None else None
        self.head_type = head_type
        self.backbone_lr = backbone_lr
        self.head_lr = head_lr
        self.backbone_weight_decay = backbone_weight_decay
        self.backbone_layer_decay = backbone_layer_decay
        self.head_weight_decay = head_weight_decay
        self.multi_crop_abmil = bool(multi_crop_abmil)
        self.multi_crop_pool = str(multi_crop_pool)
        if self.multi_crop_abmil and self.multi_crop_pool not in {"abmil", "mean", "sum", "max"}:
            raise ValueError(f"Unknown multi_crop_pool={self.multi_crop_pool!r}")

        from transformers import AutoModel

        logger.info("Loading SPECTRE from '%s' ...", pretrained_name)
        self.spectre = AutoModel.from_pretrained(pretrained_name, trust_remote_code=trust_remote_code)
        # transformers wrapper → SpectreImageFeatureExtractor(backbone, feature_combiner)
        self._extractor = getattr(self.spectre, "model", self.spectre)
        if getattr(self._extractor, "feature_combiner", None) is None and feature_mode == "combiner":
            raise RuntimeError("SPECTRE checkpoint has no feature combiner; use feature_mode='backbone_cls'.")
        self.embed_dim = int(self._extractor.backbone.embed_dim)
        if tuple(self._extractor.crop_size) != self.crop_size:
            raise ValueError(
                f"crop_size {self.crop_size} does not match the checkpoint's {tuple(self._extractor.crop_size)}"
            )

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
            self.probe = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(self.embed_dim, self.num_tasks))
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

    # ------------------------------------------------------------------ setup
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
            for p in self.spectre.parameters():
                p.requires_grad_(True)
            return
        for p in self.spectre.parameters():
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
                n = apply_lora_to_module(self._extractor, rank_stabilized=lora_rank_stabilized, **kwargs)
            else:
                n = apply_dora_to_module(self._extractor, **kwargs)
            logger.info(
                "SPECTRE %s: adapted %d Linear layers (targets=%s, rank_stabilized=%s).",
                training_mode, n, lora_target_names, lora_rank_stabilized if training_mode == "lora" else "n/a",
            )
            if n == 0:
                raise RuntimeError(f"{training_mode} requested but no Linear layers matched lora_target_names.")
        elif training_mode == "attention_finetune":
            # Attention-only fine-tuning: every attention module that LoRA would adapt is trained in
            # full (q/k/v and output projections with their biases); the rest of the backbone stays frozen.
            n_mod, n_par = unfreeze_attention_modules(
                self._extractor, target_names=lora_target_names, include_path_pattern=lora_include_pattern
            )
            logger.info("SPECTRE attention_finetune: unfroze %d attention modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("attention_finetune requested but no attention modules matched lora_target_names.")
        elif training_mode == "mlp_finetune":
            # MLP-only fine-tuning (control for attention-only tuning): the modules holding the Linear layers named in
            # lora_target_names (fc1 / fc2) are trained in full, attention and everything else stay frozen.
            n_mod, n_par = unfreeze_attention_modules(
                self._extractor, target_names=lora_target_names, include_path_pattern=lora_include_pattern
            )
            logger.info("SPECTRE mlp_finetune: unfroze %d MLP modules (%d tensors).", n_mod, n_par)
            if n_mod == 0:
                raise RuntimeError("mlp_finetune requested but no modules matched lora_target_names.")

    def get_optimizer_param_groups(self, *, base_lr: float, base_wd: float) -> list[dict]:
        from ctfm.models.networks.optim_groups import (
            build_backbone_head_param_groups,
            build_decay_param_groups,
        )

        named = list(self.named_parameters())
        if self.training_mode in ("full_finetune", "attention_finetune", "mlp_finetune", "lora", "dora") and self.backbone_lr is not None and self.head_lr is not None:
            return build_backbone_head_param_groups(
                named,
                backbone_prefixes=("spectre.",),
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
        """Warm-start ``probe.*`` (and ``crop_abmil.*``) from a stage-1 checkpoint."""
        from ctfm.models.networks.adapters.probe_init import resolve_checkpoint_path

        ckpt_path = resolve_checkpoint_path(checkpoint_ref, max_iteration=max_iteration)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        source_state = state.get("model", state) if isinstance(state, dict) else None
        if isinstance(source_state, nn.Module):
            source_state = source_state.state_dict()
        if not isinstance(source_state, dict):
            raise ValueError(f"probe_init_checkpoint='{checkpoint_ref}': unsupported checkpoint content")
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in source_state.items():
            for prefix in ("_forward_module.", "module."):
                while k.startswith(prefix):
                    k = k[len(prefix) :]
            cleaned[k] = v
        my_state = self.state_dict()
        loadable = {
            k: v
            for k, v in cleaned.items()
            if k.startswith(("probe.", "crop_abmil.")) and k in my_state and my_state[k].shape == v.shape
        }
        if not loadable:
            raise ValueError(
                f"probe_init_checkpoint='{checkpoint_ref}' ({ckpt_path}) has no probe.* keys compatible "
                f"with this model (head_type/num_tasks mismatch?). First keys: {sorted(cleaned)[:10]}"
            )
        self.load_state_dict(loadable, strict=False)
        logger.info("Warm-started %d probe params from %s.", len(loadable), ckpt_path)

    def _log_param_summary(self) -> None:
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        bb_train = sum(p.numel() for p in self.spectre.parameters() if p.requires_grad)
        bb_tot = sum(p.numel() for p in self.spectre.parameters())
        logger.info(
            "SpectreClsModel [mode=%s, feature=%s, head=%s, tasks=%d]: %d / %d trainable (%.2f%%); "
            "backbone+combiner %d / %d (%.4f%%).",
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

    def train(self, mode: bool = True) -> "SpectreClsModel":  # type: ignore[override]
        super().train(mode)
        if self.training_mode == "frozen_backbone":
            self.spectre.eval()
        return self

    # --------------------------------------------------------------- features
    def _tile(self, volume: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """``(1, X, Y, Z)`` in [0, 1] → crops ``(N, 1, cH, cW, cD)`` and the grid, as SPECTRE does."""
        from spectre.windowing import window_scan

        return window_scan(volume, self.crop_size, scale_intensity=False, pad_value=0.0)

    def _train_subgrid(
        self, crops: torch.Tensor, grid: tuple[int, int, int]
    ) -> tuple[torch.Tensor, tuple[int, int, int]]:
        """Random contiguous sub-grid with at most ``max_train_crops`` crops (keeps grid geometry)."""
        if self.max_train_crops is None or crops.shape[0] <= self.max_train_crops:
            return crops, grid
        g = list(grid)
        while g[0] * g[1] * g[2] > self.max_train_crops:
            g[max(range(3), key=lambda i: g[i])] -= 1
        starts = [int(torch.randint(0, grid[i] - g[i] + 1, (1,))) for i in range(3)]
        n_h, n_w, n_d = grid
        index = [
            (h * n_w + w) * n_d + d
            for h in range(starts[0], starts[0] + g[0])
            for w in range(starts[1], starts[1] + g[1])
            for d in range(starts[2], starts[2] + g[2])
        ]
        return crops[index], (g[0], g[1], g[2])

    def _encode_crops(self, crops: torch.Tensor) -> torch.Tensor:
        """Backbone on ``(N, 1, cH, cW, cD)`` → pooled ``(N, 2F)`` (CLS ‖ mean patch tokens)."""
        ex = self._extractor
        outs = []
        for chunk in torch.split(crops, self.max_crops_per_forward, dim=0):
            feats = ex.backbone(chunk)  # (n, T, F)
            if feats.ndim == 2:
                feats = feats.unsqueeze(1)
            outs.append(ex._pool_crop_tokens(feats))
        return torch.cat(outs, dim=0)

    def _scan_tokens(self, volume: torch.Tensor) -> torch.Tensor:
        """One volume ``(1, X, Y, Z)`` → token bag ``(T, F)``: combiner CLS + crop tokens."""
        crops, grid = self._tile(volume)
        if self.training:
            crops, grid = self._train_subgrid(crops, grid)
        no_grad = self.training_mode == "frozen_backbone"
        with torch.set_grad_enabled(not no_grad and torch.is_grad_enabled()):
            pooled = self._encode_crops(crops)  # (N, 2F)
            if self.feature_mode == "backbone_cls":
                return pooled[:, : self.embed_dim]  # per-crop CLS, (N, F)
            tokens = self._extractor.feature_combiner(pooled.unsqueeze(0), grid)  # (1, N+1, F)
        return tokens[0]

    def _probe(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Token bag ``(B, T, F)`` → logits ``(B, num_tasks)``, embedding, optional MIL weights."""
        has_cls = self.feature_mode == "combiner"
        cls_emb = tokens[:, 0] if has_cls else tokens.mean(dim=1)
        crop_attn: torch.Tensor | None = None
        if self.multi_crop_abmil:
            inst = tokens[:, 1:] if has_cls else tokens
            b, k, _ = inst.shape
            pool = self.multi_crop_pool
            if pool == "abmil":
                assert self.crop_abmil is not None
                emb, crop_attn = self.crop_abmil(inst)
            elif pool == "mean":
                emb = inst.mean(dim=1)
            elif pool == "sum":
                emb = inst.sum(dim=1)
            else:
                emb, _ = inst.max(dim=1)
            if crop_attn is None:
                crop_attn = torch.full((b, k), 1.0 / k, device=inst.device, dtype=inst.dtype)
            # AttentiveProbe takes an already-flattened (B, N, C) sequence for 3-D input.
            logits = self.probe(emb) if self.head_type == "linear" else self.probe(emb[:, None, :])
            return logits, emb, crop_attn
        if self.head_type == "linear":
            return self.probe(cls_emb), cls_emb, None
        logits = self.probe(tokens)  # AttentiveProbe over the (B, T, F) token bag
        return logits, cls_emb, None

    def forward(self, data: torch.Tensor) -> dict[str, torch.Tensor]:
        if data.ndim != 5:
            raise ValueError(f"Expected (B, 1, D, H, W), got {tuple(data.shape)}")
        if self.input_axes == "xyz":
            data = data.permute(0, 1, 4, 3, 2).contiguous()  # (B, 1, X, Y, Z)
        bags = [self._scan_tokens(data[b]) for b in range(data.shape[0])]
        if len({t.shape[0] for t in bags}) != 1:
            raise RuntimeError("Volumes in one batch produce different crop counts; use batch_size 1.")
        tokens = torch.stack(bags, dim=0).float()
        logits, emb, crop_attn = self._probe(tokens)
        out = {"logits": logits, "probabilities": torch.sigmoid(logits), "cls_embedding": emb}
        if crop_attn is not None:
            out["crop_mil_attention"] = crop_attn
        return out


# Registry alias: SpectreClsConfig → SpectreCls
SpectreCls = SpectreClsModel

__all__ = ["SpectreCls", "SpectreClsModel"]
