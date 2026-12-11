"""Transforms configuration for the CTFM framework.

Includes configurations for:
    - Intensity transforms
    - Spatial transforms
"""

from typing import Literal

from pydantic import Field, NonNegativeFloat, NonNegativeInt, PositiveInt
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.transforms.masking.masking_config_types import MaskingConfigType


@register_config
class DimSpecConfig(BaseConfig):
    """Configuration for dimension specification."""

    spatial_ndims: PositiveInt = Field(..., description="Number of spatial dimensions.")
    has_channels: bool = Field(default=False, description="Whether the dimension specification has channels.")
    has_temporal: bool = Field(default=False, description="Whether the dimension specification has temporal dimension.")


class CTFMTransformConfig(BaseConfig):
    """Configuration for CTFM transform."""

    keys: str | list[str] | tuple[str, ...] = Field(..., description="Key or keys to apply the transform to.")
    dim: DimSpecConfig | None = Field(default=None, description="Dimension specification.")


class SeededCTFMTransformConfig(BaseConfig):
    """Configuration for seeded CTFM transform."""

    seed: int | str | None = Field(
        default=None,
        description=(
            "Seed for the transform. If None, a random seed will be used. "
            "If 'filename', the seed will be derived from the filename."
            "If an integer, the seed will be used directly."
        ),
    )
    filename_key: str = Field(default="filename", description="Key to fetch filename from when seed='filename'.")


@register_config
class ValueClipperConfig(CTFMTransformConfig):
    """Configuration for clip transform."""

    name: Literal["ValueClipper"] = "ValueClipper"
    min_val: float | list[float] | tuple[float, ...] = Field(
        default=0.0,
        description=(
            "Minimum value to clamp to. If a single value is provided, the same value will be used for all keys. "
            "If a list, this is expected to be of the same length as the number of keys."
        ),
    )
    max_val: float | list[float] | tuple[float, ...] = Field(
        default=1.0,
        description=(
            "Maximum value to clamp to. If a single value is provided, the same value will be used for all keys. "
            "If a list, this is expected to be of the same length as the number of keys."
        ),
    )


@register_config
class MinMaxNormalizerConfig(CTFMTransformConfig):
    """Configuration for minmax normalizer transform."""

    name: Literal["MinMaxNormalizer"] = "MinMaxNormalizer"
    per_slice: bool = Field(
        default=False,
        description=(
            "If True, normalise each depth slice independently (min/max over C×H×W). "
            "Removes scanner-to-scanner brightness variation along Z. "
            "Matches the v6/v7 reference pipeline."
        ),
    )


@register_config
class ScaleIntensityRangeConfig(CTFMTransformConfig):
    """Configuration for scale-intensity-range transform."""

    name: Literal["ScaleIntensityRange"] = "ScaleIntensityRange"
    a_min: float = Field(..., description="Input intensity range lower bound.")
    a_max: float = Field(..., description="Input intensity range upper bound.")
    b_min: float | None = Field(default=0.0, description="Target intensity range lower bound.")
    b_max: float | None = Field(default=1.0, description="Target intensity range upper bound.")
    clip: bool = Field(default=True, description="Whether to clip to [b_min, b_max] when provided.")

    @override
    def extra_validate(self) -> None:
        if self.a_max == self.a_min:
            raise ValueError("a_max must be different from a_min.")
        if self.b_min is not None and self.b_max is not None and self.b_max < self.b_min:
            raise ValueError("b_max must be >= b_min when both are provided.")
        return None


@register_config
class NormalizeConfig(CTFMTransformConfig):
    """Configuration for normalize transform."""

    name: Literal["Normalize"] = "Normalize"
    mean: float | list[float] | tuple[float, ...] = Field(
        default=0.0, description="Mean value to subtract. Scalar or per-channel vector."
    )
    std: float | list[float] | tuple[float, ...] = Field(
        default=1.0,
        description=("Standard deviation value to divide by. Scalar or per-channel vector."),
    )


@register_config
class PercentileClipperConfig(CTFMTransformConfig):
    """Configuration for percentile clipper transform."""

    name: Literal["PercentileClipper"] = "PercentileClipper"
    percentile: float = Field(default=99.0, description="Percentile threshold (0-100) above which values are clipped.")
    per_channel: bool = Field(default=False, description="Whether to clip per-channel.")

    @override
    def extra_validate(self) -> None:
        if self.percentile < 0.0 or self.percentile > 100.0:
            raise ValueError(f"Value of `percentile` must be between 0.0 and 100.0 but got {self.percentile}")
        return None


@register_config
class ZScoreNormalizerConfig(CTFMTransformConfig):
    """Configuration for z-score normalizer transform."""

    name: Literal["ZScoreNormalizer"] = "ZScoreNormalizer"
    store_mean_std: bool = Field(default=False, description="Whether to store the mean and standard deviation.")


@register_config
class ComputeScalingFactorConfig(CTFMTransformConfig):
    """Configuration for compute and store scaling factor transform."""

    name: Literal["ComputeScalingFactor"] = "ComputeScalingFactor"
    percentile: float | None = Field(
        default=99.0, description="Percentile threshold (0-100) above which values are clipped."
    )
    per_channel: bool = Field(default=False, description="Whether to compute the scaling factor per-channel.")


@register_config
class ApplyScalingFactorConfig(CTFMTransformConfig):
    """Configuration for apply scaling factor transform."""

    name: Literal["ApplyScalingFactor"] = "ApplyScalingFactor"
    scaling_factor_key: str = Field(
        default="scaling_factor", description="Key name in sample containing the scaling factor."
    )


@register_config
class ChannelDuplicatorConfig(CTFMTransformConfig):
    """Configuration for channel duplicator transform."""

    name: Literal["ChannelDuplicator"] = "ChannelDuplicator"
    num_channels: PositiveInt = Field(default=1, description="Target number of channels to duplicate to.")


@register_config
class RandomResizedCropConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random resized crop transform."""

    name: Literal["RandomResizedCrop"] = "RandomResizedCrop"
    size: tuple[int, int, int] | tuple[int, int] = Field(
        default=(4, 224, 224), description="Output size of the random resized crops as (D, H, W)."
    )
    scale: tuple[float, float] = Field(
        default=(0.08, 1.0), description="Sampled scale of the area (2D) of the random resized crops."
    )
    ratio: tuple[float, float] = Field(default=(3 / 4, 4 / 3), description="Sampled aspect ratio (2D) of the crops.")
    align_corners: bool = Field(default=False, description="Whether to align corners during bilinear interpolation.")


@register_config
class RecordSpatialSizesConfig(CTFMTransformConfig):
    """Configuration for record spatial sizes transform."""

    name: Literal["RecordSpatialSizes"] = "RecordSpatialSizes"


@register_config
class iBOTPatchMasksConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for multi-crop mask generation (DINOv2-style). Run on CPU before device transfer."""

    name: Literal["iBOTPatchMasks"] = "iBOTPatchMasks"
    num_global_crops: PositiveInt = Field(default=2, description="Number of global crops (must match crop transform).")
    global_crops_size: tuple[PositiveInt, PositiveInt] | tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(224, 224), description="Global crop size (must match crop transform)."
    )
    patch_size: tuple[PositiveInt, PositiveInt] | tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(16, 16), description="Model patch size for mask grid."
    )
    mask_ratio_min_max: tuple[NonNegativeFloat, NonNegativeFloat] = Field(
        default=(0.1, 0.5),
        description="Range (min, max) for stratified mask-ratio scheduling per crop.",
    )
    mask_sample_probability: NonNegativeFloat = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Fraction of crops that receive actual masks.",
    )
    mask_generator: MaskingConfigType | None = Field(
        default=None,
        description="Mask generator configuration. If None, masking is disabled.",
    )
    masks_key: str = Field(default="dinov2_masks", description="Key to store generated boolean masks.")

    @override
    def extra_validate(self) -> None:
        min_p, max_p = self.mask_ratio_min_max
        if not (0.0 <= min_p < max_p <= 1.0):
            raise ValueError(
                f"Value of `mask_ratio_min_max` must be between 0.0 and 1.0 but got {self.mask_ratio_min_max}"
            )
        return None


@register_config
class MultiCropConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for multi-crop (global + local) transform. Use :class:`iBOTPatchMasksConfig` for masking."""

    name: Literal["MultiCrop"] = "MultiCrop"
    spatial_sizes_key: str | None = Field(
        default=None, description="Key containing spatial sizes. Defaults to '<input_key>_spatial_sizes'."
    )
    global_crops_key: str = Field(default="global_crops", description="Key to store concatenated global crops.")
    local_crops_key: str | None = Field(
        default="local_crops", description="Key to store concatenated local crops. Set to null to skip emission."
    )
    num_global_crops: PositiveInt = Field(default=2, description="Number of global crops to create.")
    num_local_crops: NonNegativeInt = Field(default=4, description="Number of local crops to create.")
    global_crops_size: tuple[PositiveInt, PositiveInt] | tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(224, 224), description="Global crop size."
    )
    local_crops_size: tuple[PositiveInt, PositiveInt] | tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(96, 96), description="Local crop size."
    )
    global_crops_scale: tuple[float, float] = Field(default=(0.4, 1.0), description="Scale range for global crops.")
    local_crops_scale: tuple[float, float] = Field(default=(0.05, 0.4), description="Scale range for local crops.")
    patch_size: tuple[PositiveInt, PositiveInt] | tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(16, 16), description="Model patch size (used for validation)."
    )


@register_config
class RandomGaussianNoiseConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random Gaussian noise transform."""

    name: Literal["RandomGaussianNoise"] = "RandomGaussianNoise"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    mean: float = Field(default=0.0, description="Mean of the Gaussian noise.")
    std: NonNegativeFloat = Field(default=0.1, description="Standard deviation of the Gaussian noise.")
    relative: bool = Field(default=False, description="Whether to use relative noise (std * sample_std).")
    sample_std: bool = Field(default=True, description="Whether to sample std from the data.")
    per_channel: bool = Field(default=False, description="Whether to apply noise per-channel.")


@register_config
class RandomRicianNoiseConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random Rician noise transform."""

    name: Literal["RandomRicianNoise"] = "RandomRicianNoise"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    mean: float = Field(default=0.0, description="Mean of the Rician noise.")
    std: NonNegativeFloat = Field(default=0.1, description="Standard deviation of the Rician noise.")
    relative: bool = Field(default=False, description="Whether to use relative noise (std * sample_std).")
    sample_std: bool = Field(default=True, description="Whether to sample std from the data.")
    per_channel: bool = Field(default=False, description="Whether to apply noise per-channel.")


@register_config
class RandomGibbsNoiseConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random Gibbs noise transform."""

    name: Literal["RandomGibbsNoise"] = "RandomGibbsNoise"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    alpha: float = Field(default=0.5, description="Alpha parameter for Gibbs noise.")
    per_channel: bool = Field(default=False, description="Whether to apply noise per-channel.")


@register_config
class RandomGaussianSharpenConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random Gaussian sharpen transform."""

    name: Literal["RandomGaussianSharpen"] = "RandomGaussianSharpen"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    sigma1_x: float | tuple[float, float] = Field(default=1.0, description="Sigma1 x parameter.")
    sigma1_y: float | tuple[float, float] = Field(default=1.0, description="Sigma1 y parameter.")
    sigma2_x: float | tuple[float, float] = Field(default=0.5, description="Sigma2 x parameter.")
    sigma2_y: float | tuple[float, float] = Field(default=0.5, description="Sigma2 y parameter.")
    alpha: float | tuple[float, float] = Field(default=20.0, description="Alpha parameter.")
    per_channel: bool = Field(default=False, description="Whether to apply sharpen per-channel.")


@register_config
class RandomGaussianSmoothConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random Gaussian smooth transform."""

    name: Literal["RandomGaussianSmooth"] = "RandomGaussianSmooth"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    sigma: tuple[float, float] | tuple[tuple[float, float], tuple[float, float], tuple[float, float]] | float = Field(
        default=(0.5, 1.5),
        description="Sigma specification: fixed isotropic float, isotropic range, or per-axis ranges for 3D.",
    )
    kernel_size: tuple[int, int] | tuple[int, int, int] = Field(
        default=(9, 9, 9), description="Kernel size for filtering."
    )
    border_type: str = Field(default="reflect", description="Border type for filtering.")
    per_channel: bool = Field(default=False, description="Whether to apply smooth per-channel.")


@register_config
class RandomBiasFieldConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random bias field transform."""

    name: Literal["RandomBiasField"] = "RandomBiasField"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    coeff_range: tuple[float, float] = Field(default=(0.0, 0.1), description="Range for bias field coefficients.")
    per_channel: bool = Field(default=False, description="Whether to apply bias field per-channel.")


@register_config
class RandomScaleIntensityConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random scale intensity transform."""

    name: Literal["RandomScaleIntensity"] = "RandomScaleIntensity"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    factors: float | tuple[float, float] = Field(default=0.1, description="Scaling factors.")
    per_channel: bool = Field(default=False, description="Whether to apply scaling per-channel.")


@register_config
class RandomScaleIntensityFixedMeanConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random scale intensity fixed mean transform."""

    name: Literal["RandomScaleIntensityFixedMean"] = "RandomScaleIntensityFixedMean"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    factors: float | tuple[float, float] = Field(default=0.1, description="Scaling factors.")


@register_config
class RandomStdShiftIntensityConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random std shift intensity transform."""

    name: Literal["RandomStdShiftIntensity"] = "RandomStdShiftIntensity"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    factors: float | tuple[float, float] = Field(default=0.1, description="Std shift factors.")
    nonzero: bool = Field(default=False, description="Whether to avoid zero std regions.")
    per_channel: bool = Field(default=False, description="Whether to apply shift per-channel.")


@register_config
class RandomAdjustContrastConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for random adjust contrast transform."""

    name: Literal["RandomAdjustContrast"] = "RandomAdjustContrast"
    prob: float = Field(default=0.1, description="Probability to apply the transform per-sample.")
    gamma: float | tuple[float, float] = Field(default=1.0, description="Gamma parameter for contrast adjustment.")
    per_channel: bool = Field(default=False, description="Whether to apply contrast adjustment per-channel.")


@register_config
class RemoveKeyConfig(CTFMTransformConfig):
    """Configuration for remove key transform."""

    name: Literal["RemoveKey"] = "RemoveKey"


@register_config
class RandomFlip3DConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for 3-D random flip transform.

    Applies the same flip decision to all listed keys, so ``data`` and
    ``fg_mask`` always match.
    """

    name: Literal["RandomFlip3D"] = "RandomFlip3D"
    prob: float = Field(default=0.5, description="Probability of applying any flip.")
    axis_prob: float = Field(default=0.5, description="Per-axis probability of flipping.")
    axes: list[int] | None = Field(
        default=None,
        description="Spatial axes eligible for flipping as indices into (D, H, W); None = all. "
        "E.g. [2] = left–right only for (z, y, x) CT volumes.",
    )


@register_config
class RandomRot90_3DConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for 3-D random 90° rotation transform.

    A random spatial plane (D/H, D/W, or H/W) is selected and the volume is
    rotated by k ∈ {1, 2, 3} quarter-turns.  Applied identically to all keys.
    """

    name: Literal["RandomRot90_3D"] = "RandomRot90_3D"
    prob: float = Field(default=0.5, description="Probability of applying the rotation.")


@register_config
class RandomZoom3DConfig(CTFMTransformConfig, SeededCTFMTransformConfig):
    """Configuration for 3-D random zoom (crop + resize) transform.

    Zooms in (scale < 1) or out (scale > 1) by cropping a sub-volume and
    resizing it back to the original spatial size.  Applied identically to
    all keys; keys listed in ``mask_keys`` use nearest-neighbour resampling.
    """

    name: Literal["RandomZoom3D"] = "RandomZoom3D"
    prob: float = Field(default=0.5, description="Probability of applying the zoom.")
    scale: tuple[float, float] = Field(
        default=(0.85, 1.15),
        description="(min_scale, max_scale) zoom range; <1 = zoom-in, >1 = zoom-out.",
    )
    mask_keys: list[str] = Field(
        default=["fg_mask"],
        description="Keys containing binary masks — resampled with nearest-neighbour.",
    )


IntensityTransformConfigType = (
    MinMaxNormalizerConfig
    | ScaleIntensityRangeConfig
    | ValueClipperConfig
    | NormalizeConfig
    | PercentileClipperConfig
    | ComputeScalingFactorConfig
    | ApplyScalingFactorConfig
    | ZScoreNormalizerConfig
    | RandomGaussianNoiseConfig
    | RandomRicianNoiseConfig
    | RandomGibbsNoiseConfig
    | RandomGaussianSharpenConfig
    | RandomGaussianSmoothConfig
    | RandomBiasFieldConfig
    | RandomScaleIntensityConfig
    | RandomScaleIntensityFixedMeanConfig
    | RandomStdShiftIntensityConfig
    | RandomAdjustContrastConfig
)
"""Intensity transforms configuration for the CTFM framework."""

SpatialTransformConfigType = (
    ChannelDuplicatorConfig
    | RandomResizedCropConfig
    | iBOTPatchMasksConfig
    | MultiCropConfig
    | RecordSpatialSizesConfig
    | RandomFlip3DConfig
    | RandomRot90_3DConfig
    | RandomZoom3DConfig
)
"""Spatial transforms configuration for the CTFM framework."""

UtilityTransformConfigType = RemoveKeyConfig
"""Utility transforms configuration for the CTFM framework."""

TransformConfigType = IntensityTransformConfigType | SpatialTransformConfigType | UtilityTransformConfigType
"""All transforms configuration for the CTFM framework."""
