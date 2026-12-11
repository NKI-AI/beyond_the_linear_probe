"""Dice + BCE segmentation loss for auxiliary per-disease mask prediction.

This loss is used as an **auxiliary regulariser** alongside the primary
classification loss in :class:`~ctfm.models.networks.voco.VoCoSegModel`.

Design
------
Binary segmentation loss for 3-D volumetric predictions.  Each of the 15
disease channels is treated independently.  For each disease channel :math:`c`:

.. math::

    \\mathcal{L}_c = \\lambda_{\\text{dice}} \\cdot \\mathcal{L}^{\\text{Dice}}_c
                    + \\lambda_{\\text{bce}}  \\cdot \\mathcal{L}^{\\text{BCE}}_c

where

.. math::

    \\mathcal{L}^{\\text{Dice}}_c
        = 1 - \\frac{2 \\sum p_c \\cdot y_c + \\varepsilon}
                     {\\sum p_c + \\sum y_c + \\varepsilon}

and :math:`p_c = \\sigma(\\hat{y}_c)` is the sigmoid probability, :math:`y_c`
is the binary target mask.

The final loss is the mean over **available** disease channels (i.e. those
where ``seg_mask[c] = True``).  This mirrors the masking strategy used by the
:class:`~ctfm.losses.MultiLabelBCELoss` on the classification
side.

Why Dice + BCE?
    * **Dice** is robust to foreground–background imbalance (disease regions
      are often small).  It is scale-invariant: a 5 k-voxel gallstone and a
      250 k-voxel fatty liver are treated equally.
    * **BCE** provides per-voxel gradient signal, which stabilises training
      early on when Dice can have very noisy gradients.

Argument names (configurable via ``arg_bindings``):

* ``seg_preds``   – model's segmentation logits ``(B, C, D_s, H_s, W_s)``
* ``seg_targets`` – binary masks ``(B, C, D_s, H_s, W_s)``  [0.0 or 1.0]
* ``seg_mask``    – bool tensor ``(B, C)``  [True = mask available for this case]
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ctfm.losses.base import CTFMLoss, LossResult


class DiceBCESegLoss(CTFMLoss):
    """Masked Dice + BCE segmentation loss for multi-disease binary masks.

    Parameters
    ----------
    dice_weight:
        Weight applied to the Dice component.  Default 1.0.
    bce_weight:
        Weight applied to the BCE component.  Default 1.0.
    smooth:
        Smoothing constant :math:`\\varepsilon` in the Dice numerator and
        denominator to prevent division by zero.  Default 1.0.
    multiplier:
        Overall loss scale factor (applied by the base class).
    arg_bindings:
        Argument name remapping for the framework.
    display_name:
        Name shown in logs and TensorBoard.
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        smooth: float = 1.0,
        multiplier: float = 1.0,
        arg_bindings: dict[str, str] | None = None,
        display_name: str | None = None,
    ) -> None:
        super().__init__(multiplier=multiplier, arg_bindings=arg_bindings, display_name=display_name)
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

    def compute(
        self,
        seg_preds: torch.Tensor,
        seg_targets: torch.Tensor,
        seg_mask: torch.Tensor | None = None,
    ) -> LossResult:
        """Compute masked Dice + BCE segmentation loss.

        Parameters
        ----------
        seg_preds:
            Raw (pre-sigmoid) segmentation logits, shape
            ``(B, num_diseases, D_s, H_s, W_s)``.
        seg_targets:
            Binary segmentation targets, shape
            ``(B, num_diseases, D_s, H_s, W_s)``, values in ``{0.0, 1.0}``.
        seg_mask:
            Boolean availability mask, shape ``(B, num_diseases)``.
            ``True`` = segmentation target is available for this case.
            When ``None``, all entries are treated as available.

        Returns
        -------
        LossResult
            Components: ``"seg_dice"``, ``"seg_bce"``, ``"seg_total"``
            (the sum of weighted Dice and BCE).
        """
        B, C, *spatial = seg_preds.shape
        probs = torch.sigmoid(seg_preds)  # (B, C, D_s, H_s, W_s)

        # ---------------------------------------------------------------
        # BCE per disease channel, spatially averaged
        # ---------------------------------------------------------------
        bce_per_channel = F.binary_cross_entropy_with_logits(
            seg_preds,
            seg_targets.float(),
            reduction="none",
        )  # (B, C, D_s, H_s, W_s)

        # Average over spatial dimensions → (B, C)
        n_spatial = bce_per_channel[0, 0].numel()
        bce_per_channel = bce_per_channel.view(B, C, -1).mean(dim=-1)  # (B, C)

        # ---------------------------------------------------------------
        # Dice per disease channel
        # ---------------------------------------------------------------
        # Flatten spatial dims for Dice: (B, C, N)
        p_flat = probs.view(B, C, -1)  # (B, C, N)
        y_flat = seg_targets.view(B, C, -1).float()  # (B, C, N)

        intersection = (p_flat * y_flat).sum(dim=-1)  # (B, C)
        union = p_flat.sum(dim=-1) + y_flat.sum(dim=-1)  # (B, C)
        dice_per_channel = 1.0 - (2.0 * intersection + self.smooth) / (union + self.smooth)  # (B, C)

        # ---------------------------------------------------------------
        # Mask and reduce
        # ---------------------------------------------------------------
        if seg_mask is None:
            # All channels available
            bce_loss = bce_per_channel.mean()
            dice_loss = dice_per_channel.mean()
        else:
            mask_f = seg_mask.float()  # (B, C)
            n_known = mask_f.sum().clamp(min=1.0)
            bce_loss = (bce_per_channel * mask_f).sum() / n_known
            dice_loss = (dice_per_channel * mask_f).sum() / n_known

        total = self.dice_weight * dice_loss + self.bce_weight * bce_loss

        return LossResult.from_components_unweighted(
            {
                "seg_dice": dice_loss,
                "seg_bce": bce_loss,
                self.display_name: total,
            }
        )
