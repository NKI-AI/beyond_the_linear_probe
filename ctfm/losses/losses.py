"""Loss functions for CTFM framework."""

from ctfm.losses.multilabel_bce import MultiLabelBCELoss

__all__ = [
    "AuxiliaryScalarLoss",
    "AsymmetricLoss",
    "CrossEntropyLoss",
    "DINOLoss",
    "FocalBCELoss",
    "MultiLabelBCELoss",
    "iBOTPatchLoss",
    "KoLeoLoss",
    "MAELoss",
    "MSELoss",
    "NMAELoss",
    "NMSELoss",
    "RMSELoss",
    "SpectreCosineDistillationLoss",
]
