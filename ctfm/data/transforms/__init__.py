"""This module contains the transforms for the CTFM framework."""

from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.compose import Compose
from ctfm.data.transforms.dim import DimSpec
from ctfm.data.transforms.modules.intensity import (
    ApplyScalingFactor,
    ComputeScalingFactor,
    MinMaxNormalizer,
    Normalize,
    PercentileClipper,
    RandomAdjustContrast,
    RandomBiasField,
    RandomGaussianNoise,
    RandomGaussianSharpen,
    RandomGaussianSmooth,
    RandomGibbsNoise,
    RandomRicianNoise,
    RandomScaleIntensity,
    RandomScaleIntensityFixedMean,
    RandomStdShiftIntensity,
    ScaleIntensityRange,
    ValueClipper,
    ZScoreNormalizer,
)
from ctfm.data.transforms.modules.spatial import (
    ChannelDuplicator,
    MultiCrop,
    RandomFlip3D,
    RandomResizedCrop,
    RandomRot90_3D,
    RandomZoom3D,
    RecordSpatialSizes,
    iBOTPatchMasks,
)
from ctfm.data.transforms.modules.utility import RemoveKey

__all__ = [
    "CTFMTransform",
    "ApplyScalingFactor",
    "ChannelDuplicator",
    "Compose",
    "ComputeScalingFactor",
    "DimSpec",
    "iBOTPatchMasks",
    "MinMaxNormalizer",
    "MultiCrop",
    "Normalize",
    "PercentileClipper",
    "ScaleIntensityRange",
    "RandomAdjustContrast",
    "RandomBiasField",
    "RandomFlip3D",
    "RandomGaussianNoise",
    "RandomGaussianSharpen",
    "RandomGaussianSmooth",
    "RandomGibbsNoise",
    "RandomResizedCrop",
    "RandomRicianNoise",
    "RandomRot90_3D",
    "RandomScaleIntensity",
    "RandomScaleIntensityFixedMean",
    "RandomStdShiftIntensity",
    "RandomZoom3D",
    "RecordSpatialSizes",
    "RemoveKey",
    "ValueClipper",
    "ZScoreNormalizer",
]
