"""Configuration for the datasets for the CTFM framework."""

from typing import Annotated, Literal

from pydantic import Field, PositiveInt
from typing_extensions import override

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.transforms_config import TransformConfigType

__all__ = [
    "AMOSClassificationDatasetConfig",
    "COVIDCTClassificationDatasetConfig",
    "CTBinaryClassificationDatasetConfig",
    "CTSegmentationDatasetConfig",
    "DatasetConfig",
    "DatasetConfigType",
    "LUNA25ClassificationDatasetConfig",
    "RSNA2022MultiLabelDatasetConfig",
    "RSNA2023MultiLabelDatasetConfig",
    "RSNA2019ICHMultiLabelDatasetConfig",
    "FDGAutoPETClassificationDatasetConfig",
]


class DatasetConfig(BaseConfig):
    """Configuration for the datasets for the CTFM framework."""

    data_root: str | None = Field(default=None, description="Root directory of the dataset.")
    text_description: str = Field(default_factory=str, description="Text description of the dataset.")
    transform: TransformConfigType | list[TransformConfigType] | None = Field(
        default=None, description="Transforms to be applied on the target device."
    )










@register_config
class CTBinaryClassificationDatasetConfig(DatasetConfig):
    """Config for :class:`~ctfm.data.datasets.CTBinaryClassificationDataset`.

    Split manifest: ``<data_root>/<labels_subdir>/<target>.csv`` with columns
    ``case_id,<target>,split`` (``train``/``val`` only). Volumes under
    ``images/``. See the dataset class for val/test carving of official ``val``.
    """

    name: Literal["ct_binary_cls"] = "ct_binary_cls"
    data_root: str = Field(..., description="Root directory of the dataset.")
    dataset_name: Literal["amos", "covid_ct", "luna25"] = Field(
        ..., description="Short dataset tag used to resolve the global task index."
    )
    target: str = Field(..., description="Target / disease name (e.g. 'liver_lesion', 'covid').")
    split: Literal["train", "val", "test", "val_train", "val_holdout"] = Field(
        default="train",
        description=(
            "Split to load. ``val_train`` / ``val_holdout`` are a stratified 50/50 "
            "partition of the official val CSV (paper val / test), with equal class "
            "counts via even/odd ranks after sorting case_id within each label."
        ),
    )
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(96, 96, 96),
        description=(
            "Resample target (D, H, W). With ``keep_native_depth=True`` (TAP-CT), only "
            "H/W are applied; axial slice count is preserved."
        ),
    )
    keep_native_depth: bool = Field(
        default=False,
        description="If True, do not resample the axial dimension (TAP-CT: native z, in-plane H×W only).",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description=(
            "Optional (x, y, z) mm spacing. When set, resample to this spacing then crop/pad to "
            "target_size (VoCo: 1.5³ mm → 96³). Mutually exclusive with keep_native_depth."
        ),
    )
    orientation: str | None = Field(
        default=None,
        description=(
            "Anatomical axcodes to reorient every volume to before the (X,Y,Z)→(D,H,W) "
            "transpose, e.g. 'LPS' (TAP-CT / SimpleITK DICOMOrient) or 'RAS' (VoCo / MONAI). "
            "None keeps the on-disk index order (cohorts are stored in mixed orientations)."
        ),
    )
    crop_mode: Literal["center", "random", "pad"] = Field(
        default="center",
        description=(
            "After spacing resample: ``center``/``random`` crop to target_size, or ``pad`` "
            "(never crop; pad up to target_size only — VoCo full-volume SW)."
        ),
    )
    images_subdir: str = Field(default="images", description="Subdirectory under data_root holding NIfTI volumes.")
    labels_subdir: str = Field(default="labels", description="Subdirectory under data_root holding label CSVs.")
    fg_masks_root: str | None = Field(
        default=None,
        description="Optional path to organ-masks root (AMOS ``fg_masks/``).",
    )
    fg_mask_channels: int | None = Field(
        default=None,
        description=(
            "Channels of the emitted ``fg_mask``. ``0`` emits an empty (0, D, H, W) tensor for models "
            "that never read it (saves 15 planes of IPC/pinning/augmentation per case); default keeps 15."
        ),
    )
    pyramid_mode: bool = Field(default=False, description="Whether to emit multi-resolution pyramid volumes.")
    pyramid_sizes: list[tuple[PositiveInt, PositiveInt, PositiveInt]] | None = Field(
        default=None,
        description="Optional list of (D,H,W) pyramid sizes. Emits data_p0, data_p1, ... when enabled.",
    )
    pyramid_strategy: Literal["resize", "fov"] = Field(
        default="resize",
        description="'resize' = same whole volume at each scale; 'fov' = coarse whole + mask/center crops.",
    )
    fov_p1_frac: float = Field(
        default=0.72,
        ge=0.05,
        le=1.0,
        description="Fallback center-crop fraction for pyramid level 1 when no organ mask.",
    )
    fov_p2_frac: float = Field(
        default=0.42,
        ge=0.05,
        le=1.0,
        description="Fallback center-crop fraction for pyramid level 2 when no organ mask.",
    )
    fov_bbox_margin: float = Field(
        default=0.08,
        ge=0.0,
        le=0.5,
        description="Relative margin around mask union bbox for FoV crops (AMOS).",
    )
    oversample_minority_class: bool = Field(
        default=False,
        description=(
            "When True on split='train', repeat minority-class volumes so positives and negatives "
            "are cycled in lockstep (balanced exposure). No effect when class counts match or one class is absent."
        ),
    )
    use_external_embeddings: bool = Field(
        default=False,
        description="If True, load per-case external embeddings and emit `ctnexus_embedding` in each sample.",
    )
    external_embeddings_root: str | None = Field(
        default=None,
        description=(
            "Root directory for external embeddings. Expected layout: "
            "<root>/<dataset_name>/<target>/<case_stem>.h5 (e.g. amos/cholecystitis/amos_1234.h5)."
        ),
    )
    external_embedding_key: str = Field(
        default="y_hat",
        description="Dataset key inside H5 embeddings file to load (default: y_hat).",
    )
    use_spectre_teacher: bool = Field(
        default=False,
        description=(
            "If True, load SPECTRE combiner targets from spectre_root for VoCo distillation "
            "(pancancer train_vla_distillation style). Emits spectre_combiner and spectre_valid."
        ),
    )
    spectre_root: str | None = Field(
        default=None,
        description=(
            "Root with per-condition H5s: <root>/<target>/<case_stem>.h5, key y_hat, first D dims. "
            "Falls back to <root>/_global/<stem>.h5 for AMOS when the per-target file is missing."
        ),
    )
    spectre_combiner_dim: int = Field(
        default=1080,
        ge=1,
        description="Number of leading dimensions of y_hat to use as the combiner CLS target (SPECTRE default: 1080).",
    )
    spectre_backbone_dim: int = Field(
        default=0,
        ge=0,
        description=(
            "If >0, load an optional SPECTRE backbone-CLS target (H5 key backbone_cls, or y_hat[1080:1080+D]) "
            "and emit spectre_backbone + spectre_backbone_valid (AMOS ROI tasks only). Default 0 = disabled."
        ),
    )
    pre_resize_size: tuple[PositiveInt, PositiveInt, PositiveInt] | None = Field(
        default=None,
        description=(
            "Optional larger resample size used when loading volume + mask before any FoV crop. "
            "When ``crop_to_fg_mask=True`` this lets the per-target organ-mask crop run at higher "
            "spatial resolution than ``target_size`` and recover detail that would otherwise be "
            "lost to the default whole-body downsample (used by v18 for small focal tasks)."
        ),
    )
    crop_to_fg_mask: bool = Field(
        default=False,
        description=(
            "When True, crop both volume and organ masks to the per-target ``fg_mask`` bbox "
            "(expanded by ``crop_margin_frac``) and resample the crop to ``target_size``. "
            "Falls back to a plain whole-volume resample when no per-target mask is available "
            "(non-AMOS datasets, or AMOS cases lacking the per-target mask file)."
        ),
    )
    crop_margin_frac: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Relative bbox expansion when ``crop_to_fg_mask=True`` (0.0 = tight, 0.5 = +50% per axis).",
    )
    hu_fov_crop_range: tuple[float, float] | None = Field(
        default=None,
        description=(
            "When set to ``[lo, hi]``, enables mask-free HU-based FoV cropping for datasets "
            "without pre-computed organ masks (e.g. LUNA25).  After loading at ``pre_resize_size``, "
            "a pseudo-mask is computed as raw_HU ∈ [lo, hi] and the volume is cropped to its "
            "bounding box (expanded by ``crop_margin_frac``) before resampling to ``target_size``. "
            "Typical use: ``[-900, -200]`` crops full-CT LUNA25 volumes to the lung parenchyma "
            "region, giving ~2-3× higher effective resolution for nodule classification."
        ),
    )
    single_task_label_vec: bool = Field(
        default=False,
        description=(
            "When True, emit ``label_vec`` / ``label_mask`` of length 1 for this binary target "
            "(pertask heads with ``num_tasks=1``). When False, use the canonical 17-wide layout "
            "with the active bit at ``task_index`` (joint multi-task training)."
        ),
    )
    targets: list[str] | None = Field(
        default=None,
        description=(
            "Multi-label rows: one sample per case carrying the label of every listed target "
            "(``labels/<target>.csv`` each; unknown → label_mask False). ``target`` then only names "
            "the primary task. Joint mode uses this so each AMOS case trains all its heads at once."
        ),
    )
    val_split_mode: Literal["per_task", "per_case"] = Field(
        default="per_task",
        description=(
            "How official ``val`` is carved into val/test. ``per_task``: even/odd ranks within each "
            "label of this target's CSV (legacy; a case can be val for one task and test for another). "
            "``per_case``: even/odd ranks over the union of official-val cases of all label CSVs, so "
            "every task shares one assignment (required for multi-label rows)."
        ),
    )

    @override
    def extra_validate(self) -> None:
        super().extra_validate()
        if self.pyramid_strategy == "fov" and not self.pyramid_mode:
            raise ValueError("pyramid_strategy='fov' requires pyramid_mode=True.")
        if self.use_spectre_teacher and not self.spectre_root:
            raise ValueError("use_spectre_teacher=True requires spectre_root to be set.")
        if self.crop_to_fg_mask and self.pyramid_mode:
            raise ValueError("crop_to_fg_mask=True is incompatible with pyramid_mode=True.")


@register_config
class AMOSClassificationDatasetConfig(CTBinaryClassificationDatasetConfig):
    """Config for :class:`~ctfm.data.datasets.AMOSClassificationDataset`.

    Split manifest: ``labels/<target>.csv`` (``case_id,<target>,split``).
    Optional organ masks: ``fg_masks/<target>/<case_id>.nii.gz``.
    """

    name: Literal["amos_cls"] = "amos_cls"
    dataset_name: Literal["amos"] = "amos"
    use_fg_masks: bool = Field(
        default=True,
        description="When True, point fg_masks_root at <data_root>/fg_masks (AMOS organ masks).",
    )


@register_config
class COVIDCTClassificationDatasetConfig(CTBinaryClassificationDatasetConfig):
    """Config for COVID-CT. Split manifest: ``labels/covid.csv``."""

    name: Literal["covid_ct_cls"] = "covid_ct_cls"
    dataset_name: Literal["covid_ct"] = "covid_ct"
    target: str = Field(default="covid", description="Binary target column in covid.csv.")


@register_config
class LUNA25ClassificationDatasetConfig(CTBinaryClassificationDatasetConfig):
    """Config for LUNA25. Split manifest: ``labels/lung_nodule_malignancy.csv``."""

    name: Literal["luna25_cls"] = "luna25_cls"
    dataset_name: Literal["luna25"] = "luna25"
    target: str = Field(
        default="lung_nodule_malignancy",
        description="Binary target column in lung_nodule_malignancy.csv.",
    )


@register_config
class FDGAutoPETClassificationDatasetConfig(DatasetConfig):
    """Config for AutoPET FDG CLS.

    Split manifest: ``cls_labels.csv`` under ``data_root`` (``train`` /
    ``val_train`` / ``val_holdout``; config ``val``/``test`` alias those).
    Loads the NIfTI at each row's ``ct_path``.
    """

    name: Literal["fdg_autopet_cls"] = "fdg_autopet_cls"
    data_root: str = Field(..., description="FDG root with FDG-PET-CT-Lesions/ + cls_labels.csv.")
    split: Literal["train", "val", "test", "val_train", "val_holdout"] = Field(default="train")
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(default=(96, 96, 96))
    keep_native_depth: bool = Field(
        default=False,
        description="If True, preserve native axial slice count (TAP-CT).",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional (x, y, z) mm spacing then crop/pad to target_size (VoCo: 1.5³).",
    )
    orientation: str | None = Field(
        default=None,
        description=(
            "Anatomical axcodes to reorient every volume to before the (X,Y,Z)→(D,H,W) "
            "transpose, e.g. 'LPS' (TAP-CT / SimpleITK DICOMOrient) or 'RAS' (VoCo / MONAI). "
            "None keeps the on-disk index order (cohorts are stored in mixed orientations)."
        ),
    )
    crop_mode: Literal["center", "random", "pad"] = Field(
        default="center",
        description="Crop placement after spacing resample: center or random.",
    )
    target: str | None = Field(
        default=None,
        description=(
            "When set (e.g. ``MELANOMA``), emit a single binary task in the 17-wide "
            "``label_vec``/``label_mask`` layout (CVPR per-task style). When ``None``, "
            "return the full multilabel diagnosis vector."
        ),
    )
    label_names: list[str] | None = Field(default=None)
    labels_csv: str = Field(default="cls_labels.csv")
    modality: Literal["CTres", "CT"] = Field(default="CTres")
    oversample_minority_class: bool = Field(
        default=False,
        description="Balance positives/negatives via virtual indices (per-task binary mode).",
    )


@register_config
class RSNA2022MultiLabelDatasetConfig(DatasetConfig):
    """Config for RSNA2022 C-spine CLS.

    Split manifest: ``labels.csv`` (``train``/``val_train``/``val_holdout``).
    Volumes: ``images/<StudyInstanceUID>.nii.gz``.
    """

    name: Literal["rsna2022_multilabel"] = "rsna2022_multilabel"
    data_root: str = Field(..., description="Preprocessed RSNA2022 root with images/ + labels.csv.")
    split: Literal["train", "val", "test", "val_train", "val_holdout"] = Field(
        default="train",
        description="Split from preprocess_rsna_nifti labels.csv.",
    )
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(96, 96, 96),
        description="Resample target (D, H, W). With keep_native_depth, only H/W apply.",
    )
    keep_native_depth: bool = Field(
        default=False,
        description="If True, preserve native axial slice count (TAP-CT).",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional (x, y, z) mm spacing then crop/pad to target_size (VoCo: 1.5³).",
    )
    orientation: str | None = Field(
        default=None,
        description=(
            "Anatomical axcodes to reorient every volume to before the (X,Y,Z)→(D,H,W) "
            "transpose, e.g. 'LPS' (TAP-CT / SimpleITK DICOMOrient) or 'RAS' (VoCo / MONAI). "
            "None keeps the on-disk index order (cohorts are stored in mixed orientations)."
        ),
    )
    crop_mode: Literal["center", "random", "pad"] = Field(
        default="center",
        description="Crop placement after spacing resample: center or random.",
    )
    target: str | None = Field(
        default=None,
        description=(
            "When set (e.g. ``C7`` or ``patient_overall``), emit a single binary task in "
            "the 17-wide ``label_vec``/``label_mask`` layout (CVPR per-task style)."
        ),
    )
    label_names: list[str] | None = Field(
        default=None,
        description="Optional label column order; default patient_overall + C1–C7.",
    )
    id_col: str = Field(default="StudyInstanceUID", description="Study id column in labels.csv.")
    images_subdir: str = Field(default="images", description="NIfTI subdirectory.")
    labels_csv: str = Field(default="labels.csv", description="Labels CSV filename under data_root.")
    oversample_minority_class: bool = Field(
        default=False,
        description="Balance positives/negatives via virtual indices (per-task binary mode).",
    )


@register_config
class RSNA2023MultiLabelDatasetConfig(DatasetConfig):
    """Config for RSNA2023 trauma CLS.

    Split manifest: ``labels.csv`` (``train``/``val_train``/``val_holdout``).
    Volumes: ``niftis/<patient_id>/<series_id>/ct_scan.nii.gz``.
    """

    name: Literal["rsna2023_multilabel"] = "rsna2023_multilabel"
    data_root: str = Field(
        ...,
        description="RSNA2023 root with niftis/ + labels.csv (from preprocess_rsna2023_labels).",
    )
    split: Literal["train", "val", "test", "val_train", "val_holdout"] = Field(
        default="train",
        description="Split from labels.csv.",
    )
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(96, 96, 96),
        description="Resample target (D, H, W). With keep_native_depth, only H/W apply.",
    )
    keep_native_depth: bool = Field(
        default=False,
        description="If True, preserve native axial slice count (TAP-CT).",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description="Optional (x, y, z) mm spacing then crop/pad to target_size (VoCo: 1.5³).",
    )
    orientation: str | None = Field(
        default=None,
        description=(
            "Anatomical axcodes to reorient every volume to before the (X,Y,Z)→(D,H,W) "
            "transpose, e.g. 'LPS' (TAP-CT / SimpleITK DICOMOrient) or 'RAS' (VoCo / MONAI). "
            "None keeps the on-disk index order (cohorts are stored in mixed orientations)."
        ),
    )
    crop_mode: Literal["center", "random", "pad"] = Field(
        default="center",
        description="Crop placement after spacing resample: center or random.",
    )
    target: str | None = Field(
        default=None,
        description=(
            "When set (e.g. ``liver_injury`` or ``any_injury``), emit a single binary task in "
            "the 17-wide ``label_vec``/``label_mask`` layout (CVPR per-task style)."
        ),
    )
    label_names: list[str] | None = Field(
        default=None,
        description=(
            "Optional label column order; default any_injury + kidney/liver/spleen injury "
            "(bowel/extravasation omitted)."
        ),
    )
    niftis_subdir: str = Field(default="niftis", description="NIfTI tree subdirectory.")
    labels_csv: str = Field(default="labels.csv", description="Labels CSV filename under data_root.")
    oversample_minority_class: bool = Field(
        default=False,
        description="Balance positives/negatives via virtual indices (per-task binary mode).",
    )


@register_config
class RSNA2019ICHMultiLabelDatasetConfig(DatasetConfig):
    """Config for RSNA2019 ICH CLS.

    Split manifest: ``labels_csv`` under ``data_root`` — full
    ``patient_table.csv`` or ``patient_table_stratified_5k.csv`` (used in the paper)
    (``train``/``val``/``test``). Each row's ``file_path`` is the NIfTI.
    """

    name: Literal["rsna2019_ich"] = "rsna2019_ich"
    data_root: str = Field(
        ...,
        description="Dir with patient_table.csv / patient_table_stratified_5k.csv.",
    )
    split: Literal["train", "val", "test", "val_train", "val_holdout"] = Field(
        default="train",
        description="Split from patient_table.csv.",
    )
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(128, 256, 256),
        description=(
            "Output grid (D, H, W). Pillar0-HeadCT uses 128×256×256 after spacing resample + crop/pad."
        ),
    )
    keep_native_depth: bool = Field(
        default=False,
        description="If True (TAP-CT), preserve native axial slice count; mutually exclusive with target_spacing.",
    )
    target_spacing: tuple[float, float, float] | None = Field(
        default=None,
        description=(
            "Optional (x, y, z) mm spacing for Pillar-0 RAVE geometry. "
            "Head CT pretraining uses (0.5, 0.5, 1.25)."
        ),
    )
    orientation: str | None = Field(
        default=None,
        description=(
            "Anatomical axcodes to reorient every volume to before the (X,Y,Z)→(D,H,W) "
            "transpose, e.g. 'LPS' (TAP-CT / SimpleITK DICOMOrient) or 'RAS' (VoCo / MONAI). "
            "None keeps the on-disk index order (cohorts are stored in mixed orientations)."
        ),
    )
    crop_mode: Literal["center", "random", "pad"] = Field(
        default="center",
        description="Crop placement after spacing resample: center or random.",
    )
    target: str | None = Field(
        default=None,
        description=(
            "When set (e.g. ``any`` or ``epidural``), emit a single binary task in "
            "the 17-wide ``label_vec``/``label_mask`` layout (per-task style)."
        ),
    )
    label_names: list[str] | None = Field(
        default=None,
        description="Optional label column order; default is the 6 ICH subtypes including ``any``.",
    )
    labels_csv: str = Field(
        default="patient_table.csv",
        description="Labels CSV filename under data_root.",
    )
    require_file_exists: bool = Field(
        default=True,
        description="Skip rows whose NIfTI path is missing on disk.",
    )
    oversample_minority_class: bool = Field(
        default=False,
        description="Balance positives/negatives via virtual indices (per-task binary mode).",
    )


@register_config
class AMOSMultiLabelDatasetConfig(DatasetConfig):
    """Configuration for :class:`~ctfm.data.datasets.ct_classification.AMOSMultiLabelDataset`."""

    name: Literal["amos_multilabel"] = "amos_multilabel"
    data_root: str = Field(..., description="Root with ``images/`` and ``labels/`` per disease CSV.")
    split: Literal["train", "val", "test"] = Field(default="train", description="Which split to load.")
    target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(96, 96, 96),
        description="Trilinear resize target (D, H, W).",
    )
    use_fg_mask: bool = Field(
        default=False,
        description="Multiply volumes by ``fg_masks/<case>.nii.gz`` when present.",
    )
    disease_names: list[str] | None = Field(
        default=None,
        description="Optional explicit disease order / subset; default uses AMOS 15-class list.",
    )
    disease_filter: str | None = Field(
        default=None,
        description="If set, keep only cases with a defined label for this disease (per-disease runs).",
    )
    oversample_minority_class: bool = Field(
        default=False,
        description="When ``disease_filter`` is set on ``train``, oversample the minority class.",
    )


@register_config
class AMOSSegDatasetConfig(AMOSMultiLabelDatasetConfig):
    """Configuration for :class:`~ctfm.data.datasets.ct_classification.AMOSSegDataset`."""

    name: Literal["amos_seg"] = "amos_seg"
    seg_target_size: tuple[PositiveInt, PositiveInt, PositiveInt] = Field(
        default=(24, 24, 24),
        description="Trilinear size for ``seg_targets`` (D, H, W).",
    )


@register_config
class CTSegmentationDatasetConfig(DatasetConfig):
    """Manifest-driven 3-D CT segmentation (``ctfm.data.datasets.ct_segmentation``).

    ``manifest`` rows are ``case_id,image,label,split`` with paths relative to
    ``data_root``. Exactly one of ``target_spacing`` (x, y, z mm; SimpleITK
    resample) or ``inplane_size`` (TAP-CT: resize H/W, native depth) selects the
    working grid; labels are resampled nearest-neighbour on that same grid.
    ``patch_size`` turns on random foreground-weighted training crops; leave it
    unset for whole-volume evaluation (the model slides its own windows).
    """

    name: Literal["ct_segmentation"] = "ct_segmentation"
    data_root: str = Field(..., description="Dataset root the manifest paths are relative to.")
    manifest: str = Field(..., description="CSV with columns case_id,image,label,split.")
    split: Literal["train", "val", "test"] = Field(default="train")
    channels: list[str] = Field(..., min_length=1, description="Output channel names, in order.")
    class_values: dict[str, list[int]] = Field(
        ..., description="Per channel, the label-map integers that count as foreground (union)."
    )
    orientation: str | None = Field(default=None, description="Axcodes to reorient to, e.g. LPS / RAS.")
    target_spacing: tuple[float, float, float] | None = Field(
        default=None, description="(x, y, z) mm resample; mutually exclusive with inplane_size."
    )
    inplane_size: PositiveInt | None = Field(
        default=None, description="Resize H and W to this size, keep native depth (TAP-CT)."
    )
    patch_size: tuple[PositiveInt, PositiveInt, PositiveInt] | None = Field(
        default=None, description="(D, H, W) training crop; None = whole volume."
    )
    fg_prob: float = Field(default=0.67, ge=0.0, le=1.0, description="P(crop centred on a foreground voxel).")
    min_size: tuple[PositiveInt, PositiveInt, PositiveInt] | None = Field(
        default=None, description="Pad every axis to at least this size (eval volumes thinner than the ROI)."
    )
    cache_dir: str | None = Field(default=None, description="Where resampled cases are cached as .npz.")
    dataset_name: str = Field(default="ct_segmentation")
    max_cases: PositiveInt | None = Field(default=None, description="Keep only the first N manifest rows (smoke runs).")
    target_format: Literal["onehot", "labelmap"] = Field(
        default="onehot",
        description=(
            "onehot: seg_target (C, D, H, W) float32 for the loss (training crops). labelmap: seg_target "
            "(1, D, H, W) uint8 raw labels for whole-volume evaluation; pair with the model's class_values."
        ),
    )

    @override
    def extra_validate(self) -> None:
        if (self.target_spacing is None) == (self.inplane_size is None):
            raise ValueError("ct_segmentation: set exactly one of target_spacing or inplane_size")
        missing = [c for c in self.channels if c not in self.class_values]
        if missing:
            raise ValueError(f"ct_segmentation: class_values lacks {missing}")



# DlupDatasetConfig is only registered when the optional ``dlup`` package is
# installed; the registry would otherwise fail to resolve it to a concrete
# implementation class.

_DatasetConfigUnion = (
    CTBinaryClassificationDatasetConfig
    | AMOSClassificationDatasetConfig
    | COVIDCTClassificationDatasetConfig
    | LUNA25ClassificationDatasetConfig
    | RSNA2022MultiLabelDatasetConfig
    | RSNA2023MultiLabelDatasetConfig
    | RSNA2019ICHMultiLabelDatasetConfig
    | FDGAutoPETClassificationDatasetConfig
    | AMOSMultiLabelDatasetConfig
    | AMOSSegDatasetConfig
    | CTSegmentationDatasetConfig
)

DatasetConfigType = Annotated[_DatasetConfigUnion, Field(discriminator="name")]
