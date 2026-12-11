"""Unified 3D CT binary-classification datasets for the CVPR 2026 Task 2 challenge.

This module provides a single generic :class:`CTBinaryClassificationDataset`
together with three thin subclasses (:class:`AMOSClassificationDataset`,
:class:`COVIDCTClassificationDataset`, :class:`LUNA25ClassificationDataset`) so
that AMOS, COVID-CT and LUNA25 can all be trained jointly under a single
foundation model + per-task heads setup.

Design goals
------------
* Fully compatible with :class:`~ctfm.data.datasets.base.CTFMDataset`
  so regular ``transform`` pipelines (e.g. ``ValueClipper`` +
  ``MinMaxNormalizer``) actually run on each sample.
* The dataset itself does **no** intensity normalization by default; it loads
  the raw CT volume (float32 HU), does an optional foreground-mask multiply,
  trilinear-resamples to ``target_size``, and then returns. All HU clipping
  and MinMax scaling must be done via transforms in the YAML config (e.g.
  ``ValueClipper(-175.0, 250.0)`` on ``data`` and each ``data_p*`` pyramid
  tensor, then ``MinMaxNormalizer(per_slice=True)`` on the same keys). With
  ``pyramid_mode=True``, list every branch key so each scale is clipped and
  slice-wise min–max normalized before the model.
* Each sample is emitted in a form that is compatible with:
    - multi-head classifiers where every task is a separate head
      (``task_index`` + scalar ``label``), and
    - multi-label classifiers (``label_vec`` + ``label_mask``).
* Optional organ masks (AMOS) are returned as a stacked boolean tensor so
  later models can use them as anatomical priors.  COVID-CT and LUNA25
  gracefully emit an empty mask tensor.

Sample keys
-----------
Every ``__getitem__`` returns a dict with the following keys:

``data``           float32 tensor ``(1, D, H, W)`` – raw CT volume in HU,
                    resampled to ``target_size``.  Intensity scaling is the
                    caller's responsibility (YAML transforms).
``label``          int64 scalar tensor in ``{0, 1}``.  Label for the task
                    associated with this dataset instance.
``label_vec``      float32 tensor ``(num_tasks,)`` – one-hot-like label over
                    the global 17-task layout (0.0 / 1.0, unknown = 0.0).
``label_mask``     bool   tensor ``(num_tasks,)`` – ``True`` for entries
                    whose label is known (only the task index for this
                    dataset; all others are ``False``).
``task_index``     int64 scalar – global index of this dataset's task within
                    the canonical 17-task list.
``task_name``      str   – e.g. ``"amos:liver_lesion"``.
``dataset_name``   str   – ``"amos"`` / ``"covid_ct"`` / ``"luna25"``.
``case_id``        str   – filename of the NIfTI volume.
``spectre_combiner``  float32 ``(D,)`` — when ``use_spectre_teacher``; first D dims of SPECTRE ``y_hat``.
``spectre_valid``     bool scalar — whether a matching SPECTRE H5 was found.
``spectre_backbone``  float32 ``(D,)`` — when ``spectre_backbone_dim`` > 0; SPECTRE backbone-CLS target for ROI distillation.
``spectre_backbone_valid``  bool — True when a backbone vector was found **and** this row uses the ROI path (AMOS mask tasks only).
``fg_mask``        bool tensor ``(K, D, H, W)`` with **fixed** ``K`` (padded) so
                    multi-task batches collate; AMOS rows follow sorted
                    ``fg_masks/<organ>/`` dirs; COVID/LUNA are all-False.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import h5py
import numpy as np

# ---------------------------------------------------------------------------
# Balanced minority oversampling (virtual indices -> base row indices)
# ---------------------------------------------------------------------------


# Same indices as :data:`ctfm.models.networks.voco.voco_grid_probe.ROI_TASK_INDICES` —
# AMOS tasks with organ fg_mask; VoCo uses ROI ``roi_emb`` for these (analog to per-crop VLA on mask).
SPECTRE_ROI_BACKBONE_TASK_INDICES: frozenset[int] = frozenset({0, 3, 5, 6, 7, 8, 9, 10, 11, 13, 14})


def build_balanced_oversample_indices_from_labels(labels: Sequence[int]) -> list[int]:
    """Build virtual sample indices for balanced positive/negative exposure.

    Maps each virtual index ``j`` to a base dataset row ``i = out[j]`` by
    cycling positives and negatives in lockstep until the majority count is
    exhausted.  The minority class is therefore oversampled.

    Returns an identity mapping ``list(range(n))`` when both classes are absent,
    either class is empty, or class counts are already equal (no expansion).
    """
    n = len(labels)
    pos_i = [i for i, y in enumerate(labels) if int(y) == 1]
    neg_i = [i for i, y in enumerate(labels) if int(y) == 0]
    if not pos_i or not neg_i:
        return list(range(n))
    if len(pos_i) == len(neg_i):
        return list(range(n))
    m = max(len(pos_i), len(neg_i))
    out: list[int] = []
    for k in range(m):
        out.append(pos_i[k % len(pos_i)])
        out.append(neg_i[k % len(neg_i)])
    return out


def _virtual_slot_data_and_volume_indices(
    virtual_to_base: list[int],
    base_id_at: Callable[[int], str],
) -> tuple[list[tuple[str, int, int]], OrderedDict[str, tuple[int, int]]]:
    """Build ``_data`` / ``_volume_indices`` with unique keys for each virtual row."""
    data: list[tuple[str, int, int]] = []
    volume_indices: OrderedDict[str, tuple[int, int]] = OrderedDict()
    for vi, bi in enumerate(virtual_to_base):
        base_key = base_id_at(bi)
        slot_key = f"{base_key}::__vs{vi}"
        data.append((slot_key, 0, vi))
        volume_indices[slot_key] = (vi, vi + 1)
    return data, volume_indices


import torch
import torch.nn.functional as F

from ctfm.data.datasets.base import CTFMDataset
from ctfm.data.datasets.nifti_io import read_nifti_dhw, validate_axcodes, warn_sitk_fallback_once
from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.dim import DimSpec
from ctfm.type_aliases import PathLikeStr

logger = logging.getLogger(__name__)


def _detach_clone_tensors_for_collate(sample: dict[str, Any]) -> dict[str, Any]:
    """Detach and clone every tensor in ``sample`` for safe default batching.

    With ``num_workers > 0``, :func:`torch.utils.data.default_collate` uses a
    shared-memory fast path (``elem.new(storage).resize_(...)``).  Tensors
    whose storage is still tied to read-only NumPy buffers
    (``torch.from_numpy`` without a copy) or other non-resizable storages can
    then raise ``RuntimeError: Trying to resize storage that is not resizable``.

    Cloning once per sample is cheap relative to NIfTI I/O and yields normal
    CPU tensors that stack cleanly in worker processes.
    """
    for k, v in list(sample.items()):
        if isinstance(v, torch.Tensor):
            sample[k] = v.detach().contiguous().clone()
    return sample


# ----------------------------------------------------------------------
# Canonical 17-task layout — single source of truth (global index = tuple position)
# ----------------------------------------------------------------------
CANONICAL_TASKS: tuple[str, ...] = (
    "amos:adrenal_hyperplasia",
    "amos:ascites",
    "amos:atherosclerosis",
    "amos:cholecystitis",
    "amos:colorectal_cancer",
    "amos:fatty_liver",
    "amos:gallstone",
    "amos:hydronephrosis",
    "amos:kidney_stone",
    "amos:liver_calcifications",
    "amos:liver_cyst",
    "amos:liver_lesion",
    "amos:lymphadenopathy",
    "amos:renal_cyst",
    "amos:splenomegaly",
    "covid_ct:covid",
    "luna25:lung_nodule_malignancy",
)
"""Task ids ``dataset:target``. AMOS CSV filenames use the slug after ``amos:``."""

AMOS_DISEASE_NAMES: list[str] = [t.split(":", 1)[1] for t in CANONICAL_TASKS if t.startswith("amos:")]

NUM_TASKS: int = len(CANONICAL_TASKS)


def resolve_table_split(requested: str, available: set[str]) -> str:
    """Map a config split name onto the label stored in a CSV.

    Configs use ``train`` / ``val`` / ``test``. Some tables already store those
    names (RSNA2019, BreastDivider). Others store the two halves of a carved
    validation set as ``val_train`` / ``val_holdout`` (FDG, RSNA2022, RSNA2023).
    """
    if requested in available:
        return requested
    alias = {
        "val": "val_train",
        "test": "val_holdout",
        "val_train": "val",
        "val_holdout": "test",
    }.get(requested)
    if alias is not None and alias in available:
        return alias
    return requested

# Organ-mask tensor is padded to this many planes so ``default_collate`` can stack
# ``fg_mask`` across mixed AMOS + COVID-CT + LUNA25 batches (variable per-case K
# would break batching).  COVID/LUNA emit all-False masks of this shape.
_FG_MASK_FIXED_K: int = len(AMOS_DISEASE_NAMES)

PyramidStrategy = Literal["resize", "fov"]


def _check_missing_volumes(dataset: str, split: str, n_missing: int, n_total: int, example: str | None) -> None:
    """Fail loudly when manifest rows have no volume on disk.

    A moved/renamed data root used to be skipped silently, leaving a run with an
    empty or partial split. More than 5 % missing (or everything missing) raises;
    a handful of missing rows is logged as a warning with a count.
    """
    if n_total == 0 or n_missing == 0:
        return
    msg = (
        f"[{dataset}:{split}] {n_missing}/{n_total} manifest rows have no volume on disk "
        f"(e.g. {example}). Check data_root / moved datasets."
    )
    if n_missing == n_total or n_missing / n_total > 0.05:
        raise FileNotFoundError(msg)
    logger.warning(msg)


def _union_mask_bbox(mask: torch.Tensor) -> tuple[int, int, int, int, int, int] | None:
    """Return tight integer bbox around union of foreground voxels.

    ``mask`` is ``(K, D, H, W)`` boolean.
    """
    if mask.numel() == 0 or not mask.any():
        return None
    u = mask.any(dim=0)
    z = torch.where(u)
    d0, d1 = int(z[0].min()), int(z[0].max())
    h0, h1 = int(z[1].min()), int(z[1].max())
    w0, w1 = int(z[2].min()), int(z[2].max())
    return d0, d1, h0, h1, w0, w1


def _expand_bbox(
    d0: int,
    d1: int,
    h0: int,
    h1: int,
    w0: int,
    w1: int,
    shape_dhw: tuple[int, int, int],
    margin_frac: float,
) -> tuple[int, int, int, int, int, int]:
    D, H, W = shape_dhw
    md = max(1, int((d1 - d0 + 1) * margin_frac))
    mh = max(1, int((h1 - h0 + 1) * margin_frac))
    mw = max(1, int((w1 - w0 + 1) * margin_frac))
    d0, d1 = max(0, d0 - md), min(D - 1, d1 + md)
    h0, h1 = max(0, h0 - mh), min(H - 1, h1 + mh)
    w0, w1 = max(0, w0 - mw), min(W - 1, w1 + mw)
    return d0, d1, h0, h1, w0, w1


def _center_frac_bbox(D: int, H: int, W: int, frac: float) -> tuple[int, int, int, int, int, int]:
    """Symmetric center crop covering ``frac`` of each axis (clamped)."""
    fd = max(1, int(D * frac))
    fh = max(1, int(H * frac))
    fw = max(1, int(W * frac))
    d0 = max(0, (D - fd) // 2)
    h0 = max(0, (H - fh) // 2)
    w0 = max(0, (W - fw) // 2)
    d1 = min(D - 1, d0 + fd - 1)
    h1 = min(H - 1, h0 + fh - 1)
    w1 = min(W - 1, w0 + fw - 1)
    return d0, d1, h0, h1, w0, w1


def _crop_volume(vol: torch.Tensor, bbox: tuple[int, int, int, int, int, int]) -> torch.Tensor:
    d0, d1, h0, h1, w0, w1 = bbox
    return vol[:, d0 : d1 + 1, h0 : h1 + 1, w0 : w1 + 1].contiguous()


def build_pyramid_fov(
    volume: torch.Tensor,
    fg_mask: torch.Tensor,
    pyramid_sizes: Sequence[tuple[int, int, int]],
    *,
    fov_p1_frac: float = 0.72,
    fov_p2_frac: float = 0.42,
    margin_frac: float = 0.08,
) -> list[torch.Tensor]:
    """Build a 3-level FoV pyramid from one HU volume at ``target_size`` grid.

    * **p0** — whole volume resampled to ``pyramid_sizes[0]`` (global coarse).
    * **p1** — organ-context or medium center crop (mask union bbox when
      available, else fractional center crop), resampled to ``pyramid_sizes[1]``.
    * **p2** — tighter local crop, resampled to ``pyramid_sizes[2]``.

    ``volume`` / ``fg_mask`` share the same ``(D,H,W)`` voxel grid.
    """
    if len(pyramid_sizes) < 3:
        raise ValueError("FoV pyramid expects pyramid_sizes with at least 3 entries.")
    s0, s1, s2 = pyramid_sizes[0], pyramid_sizes[1], pyramid_sizes[2]
    _, D, H, W = volume.shape

    p0 = F.interpolate(volume.unsqueeze(0), size=s0, mode="trilinear", align_corners=False).squeeze(0)

    bbox1 = _union_mask_bbox(fg_mask)
    if bbox1 is not None:
        bbox1 = _expand_bbox(*bbox1, (D, H, W), margin_frac)
    else:
        bbox1 = _center_frac_bbox(D, H, W, fov_p1_frac)
    crop1 = _crop_volume(volume, bbox1)
    p1 = F.interpolate(crop1.unsqueeze(0), size=s1, mode="trilinear", align_corners=False).squeeze(0)

    bbox2 = _union_mask_bbox(fg_mask)
    if bbox2 is not None:
        bbox2 = _expand_bbox(*bbox2, (D, H, W), margin_frac * 0.4)
    else:
        bbox2 = _center_frac_bbox(D, H, W, fov_p2_frac)
    crop2 = _crop_volume(volume, bbox2)
    p2 = F.interpolate(crop2.unsqueeze(0), size=s2, mode="trilinear", align_corners=False).squeeze(0)

    return [p0, p1, p2]


def task_index_for(dataset: str, target: str) -> int:
    """Resolve a ``(dataset, target)`` pair to its global task index.

    Parameters
    ----------
    dataset:
        ``"amos"`` / ``"covid_ct"`` / ``"luna25"``.
    target:
        Disease / target name, e.g. ``"liver_lesion"`` or ``"covid"``.

    Returns
    -------
    int
        Index into :data:`CANONICAL_TASKS`.
    """
    key = f"{dataset}:{target}"
    if key not in CANONICAL_TASKS:
        raise ValueError(f"Unknown (dataset, target) pair '{key}'. " f"Expected one of: {CANONICAL_TASKS}")
    return CANONICAL_TASKS.index(key)


def _resize_volume_1dhw(
    volume: torch.Tensor,
    target_size: tuple[int, int, int],
    *,
    keep_native_depth: bool = False,
    mode: str = "trilinear",
) -> torch.Tensor:
    """Resize ``(1|C, D, H, W)`` to ``target_size``.

    When ``keep_native_depth`` is True (TAP-CT pipeline), only ``H``/``W`` are
    changed; axial slice count ``D`` is preserved.
    """
    if volume.ndim != 4:
        raise ValueError(f"Expected (C,D,H,W), got {tuple(volume.shape)}")
    _, d, h, w = volume.shape
    td, th, tw = (int(x) for x in target_size)
    if keep_native_depth:
        td = d
    if (d, h, w) == (td, th, tw):
        return volume
    align = False if mode == "trilinear" else None
    kwargs = {"mode": mode}
    if align is not None:
        kwargs["align_corners"] = align
    t = F.interpolate(volume.unsqueeze(0), size=(td, th, tw), **kwargs)
    return t.squeeze(0)


def load_resampled_nifti_volume(
    img_path: Path,
    target_size: tuple[int, int, int],
    *,
    error_prefix: str = "",
    keep_native_depth: bool = False,
    orientation: str | None = None,
) -> torch.Tensor:
    """Shared NIfTI → ``(1, D, H, W)`` path for CT classification datasets.

    ``keep_native_depth=True`` follows TAP-CT preprocessing: keep the native
    axial slice count and only resize in-plane to ``(H, W)``.
    ``orientation`` (e.g. ``"LPS"``) reorients the stored array to that frame
    before the ``(X, Y, Z) → (D, H, W)`` transpose; ``None`` keeps the on-disk
    index order.
    """
    if not img_path.is_file():
        raise FileNotFoundError(f"{error_prefix}volume not found: {img_path}.")
    volume, _ = read_nifti_dhw(img_path, orientation)
    tensor = torch.from_numpy(volume).unsqueeze(0)  # (1, D, H, W)
    return _resize_volume_1dhw(tensor, target_size, keep_native_depth=keep_native_depth)


def _crop_or_pad_dhw(
    vol: torch.Tensor,
    target_size_dhw: tuple[int, int, int],
    *,
    crop_mode: str = "center",
    starts: tuple[int, int, int] | None = None,
    pad_value: float | None = None,
) -> tuple[torch.Tensor, tuple[int, int, int]]:
    """Crop/pad ``(D,H,W)`` to ``target_size_dhw``. Returns ``(vol, (z0,y0,x0))``.

    ``crop_mode`` is center|random when ``starts`` is None; otherwise ``starts``
    are reused (so volume and fg masks share the same crop).
    """
    td, th, tw = (int(x) for x in target_size_dhw)
    d, h, w = vol.shape
    pad_val = float(vol.min().item()) if pad_value is None else float(pad_value)
    mode = str(crop_mode).lower().strip()
    if mode not in {"center", "random", "pad"}:
        raise ValueError(f"crop_mode must be 'center', 'random', or 'pad', got {crop_mode!r}")

    # ``pad``: never crop; only pad axes shorter than target (full-volume SW recipes).
    if mode == "pad":
        pad_d = max(0, td - d)
        pad_h = max(0, th - h)
        pad_w = max(0, tw - w)
        if pad_d or pad_h or pad_w:
            vol = F.pad(
                vol,
                (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2, pad_d // 2, pad_d - pad_d // 2),
                value=pad_val,
            )
        return vol, (0, 0, 0)

    def _axis(size: int, target: int, start: int | None) -> tuple[int, int]:
        if size >= target:
            if start is not None:
                s0 = int(max(0, min(start, size - target)))
            elif mode == "random" and size > target:
                s0 = int(torch.randint(0, size - target + 1, (1,)).item())
            else:
                s0 = (size - target) // 2
            return s0, s0 + target
        return 0, size

    z_start = None if starts is None else int(starts[0])
    y_start = None if starts is None else int(starts[1])
    x_start = None if starts is None else int(starts[2])
    z0, z1 = _axis(d, td, z_start)
    y0, y1 = _axis(h, th, y_start)
    x0, x1 = _axis(w, tw, x_start)
    vol = vol[z0:z1, y0:y1, x0:x1]
    d, h, w = vol.shape
    pad_d = max(0, td - d)
    pad_h = max(0, th - h)
    pad_w = max(0, tw - w)
    if pad_d or pad_h or pad_w:
        # F.pad order: (W_left, W_right, H_left, H_right, D_left, D_right)
        vol = F.pad(
            vol,
            (pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2, pad_d // 2, pad_d - pad_d // 2),
            value=pad_val,
        )
    return vol, (z0, y0, x0)


def _spacing_resample_nifti_array(
    img_path: Path,
    *,
    target_spacing_xyz: tuple[float, float, float],
    error_prefix: str = "",
    transpose_hwd_to_dhw: bool = False,
    interpolator: str = "linear",
    orientation: str | None = None,
    roi_size_dhw: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Resample a 3D NIfTI to ``target_spacing_xyz``; return ``(D,H,W)`` float32.

    ``orientation`` (axcodes such as ``"LPS"``) reorients before resampling, on
    both the SimpleITK and the nibabel path; ``None`` keeps the stored frame.
    ``roi_size_dhw`` (SimpleITK path only) resamples straight into a centred
    region of that size instead of the whole volume — the same result as
    resample-then-centre-crop/pad, without materialising the full-resolution
    volume (a whole-body scan at 0.5 mm is 1600×1600×1200 voxels ≈ 12 GB).
    Voxels outside the scan take the scan's minimum (air).
    """
    if not img_path.is_file():
        raise FileNotFoundError(f"{error_prefix}volume not found: {img_path}.")
    sx, sy, sz = (float(x) for x in target_spacing_xyz)
    if orientation is not None:
        orientation = "".join(validate_axcodes(orientation))

    try:
        import SimpleITK as sitk  # noqa: WPS433
    except ImportError:
        sitk = None

    img = None
    if sitk is not None:
        try:
            img = sitk.ReadImage(str(img_path))
        except RuntimeError as e:  # non-orthonormal direction cosines → nibabel below
            warn_sitk_fallback_once(img_path, e)
            img = None
    if img is not None:
        if orientation is not None:
            img = sitk.DICOMOrient(img, orientation)
        original_spacing = img.GetSpacing()  # (x, y, z)
        original_size = img.GetSize()  # (x, y, z)
        resampler = sitk.ResampleImageFilter()
        resampler.SetOutputSpacing([sx, sy, sz])
        resampler.SetOutputDirection(img.GetDirection())
        if roi_size_dhw is not None:
            # Output grid = the ROI, centred on the scan's physical centre.
            new_size = [int(roi_size_dhw[2]), int(roi_size_dhw[1]), int(roi_size_dhw[0])]  # (x, y, z)
            centre = np.asarray(
                img.TransformContinuousIndexToPhysicalPoint([(n - 1) / 2.0 for n in original_size])
            )
            direction = np.asarray(img.GetDirection(), dtype=np.float64).reshape(3, 3)
            half_extent = direction @ (np.array([sx, sy, sz]) * (np.array(new_size, dtype=np.float64) - 1) / 2.0)
            resampler.SetOutputOrigin(tuple(float(v) for v in (centre - half_extent)))
        else:
            new_size = [
                max(1, int(round(original_size[i] * original_spacing[i] / target_spacing_xyz[i])))
                for i in range(3)
            ]
            resampler.SetOutputOrigin(img.GetOrigin())
        resampler.SetSize(new_size)
        resampler.SetTransform(sitk.Transform())
        resampler.SetDefaultPixelValue(float(sitk.GetArrayViewFromImage(img).min()))
        if interpolator == "nearest":
            resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        else:
            resampler.SetInterpolator(sitk.sitkLinear)
        return sitk.GetArrayFromImage(resampler.Execute(img)).astype(np.float32)  # (D, H, W)

    try:
        import nibabel as nib  # noqa: WPS433
    except ImportError as e:  # pragma: no cover
        raise ImportError("SimpleITK or nibabel is required for spacing-aware load.") from e
    if transpose_hwd_to_dhw or orientation is not None:
        arr, zooms_dhw = read_nifti_dhw(img_path, orientation)
    else:
        nii = nib.load(str(img_path))
        arr = np.asanyarray(nii.dataobj, dtype=np.float32)
        if arr.ndim != 3:
            raise ValueError(f"{error_prefix}expected 3D volume at {img_path}, got {arr.shape}")
        zooms_dhw = tuple(float(z) for z in nii.header.get_zooms()[:3])
    d, h, w = arr.shape
    # zooms_dhw are (z, y, x) mm; target_spacing_xyz is (x, y, z).
    new_d = max(1, int(round(d * zooms_dhw[0] / sz)))
    new_h = max(1, int(round(h * zooms_dhw[1] / sy)))
    new_w = max(1, int(round(w * zooms_dhw[2] / sx)))
    t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).unsqueeze(0)
    mode = "nearest" if interpolator == "nearest" else "trilinear"
    kwargs = {} if mode == "nearest" else {"align_corners": False}
    t = F.interpolate(t, size=(new_d, new_h, new_w), mode=mode, **kwargs)
    return t.squeeze(0).squeeze(0).numpy()


def load_spacing_resampled_nifti_volume(
    img_path: Path,
    *,
    target_spacing_xyz: tuple[float, float, float],
    target_size_dhw: tuple[int, int, int],
    error_prefix: str = "",
    transpose_hwd_to_dhw: bool = False,
    crop_mode: str = "center",
    crop_starts: tuple[int, int, int] | None = None,
    interpolator: str = "linear",
    return_crop_starts: bool = False,
    orientation: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, tuple[int, int, int]]:
    """Spacing-aware NIfTI load → crop/pad to ``target_size_dhw`` as ``(1, D, H, W)``.

    Resample to ``target_spacing_xyz`` (x, y, z mm), then crop/pad. Prefer SimpleITK;
    fall back to nibabel zooms + trilinear when sitk is unavailable.
    ``crop_mode``: ``center`` (val/test) or ``random`` (train).
    Pass ``crop_starts`` to reuse a prior crop (volume ↔ fg_mask alignment).
    """
    arr = _spacing_resample_nifti_array(
        img_path,
        target_spacing_xyz=target_spacing_xyz,
        error_prefix=error_prefix,
        transpose_hwd_to_dhw=transpose_hwd_to_dhw,
        interpolator=interpolator,
        orientation=orientation,
        # Centre crops are resampled straight into the ROI (no full-resolution volume);
        # the crop/pad below is then a no-op. Random crops still need the whole volume.
        roi_size_dhw=tuple(int(x) for x in target_size_dhw) if crop_mode == "center" else None,
    )
    vol = torch.from_numpy(np.ascontiguousarray(arr)).float()  # (D, H, W)
    pad_value = 0.0 if interpolator == "nearest" else None
    vol, starts = _crop_or_pad_dhw(
        vol, target_size_dhw, crop_mode=crop_mode, starts=crop_starts, pad_value=pad_value
    )
    out = vol.unsqueeze(0)
    if return_crop_starts:
        return out, starts
    return out


# ----------------------------------------------------------------------
# Dataset implementation
# ----------------------------------------------------------------------
class CTBinaryClassificationDataset(CTFMDataset):
    """Binary CT classifier for the AMOS / COVID-CT / LUNA25 on-disk layout.

    On disk
    -------
    ::

        <data_root>/
          images/<case_id>.nii.gz     # 3D CT, float HU (nibabel array order)
          labels/<target>.csv         # one CSV per disease / task
          fg_masks/<target>/<case_id>.nii.gz   # optional, AMOS only

    If ``images/`` is missing, volumes are also sought directly under
    ``data_root/`` (AMOS sometimes stores them at the root).

    ``labels/<target>.csv`` columns (exact names)::

        case_id,<target>,split

    * ``case_id`` — filename ending in ``.nii.gz`` (matched under ``images/``).
    * ``<target>`` — binary label ``0`` / ``1``.
    * ``split`` — only ``train`` or ``val`` appear in the challenge CSVs.

    Split manifest
    --------------
    The per-target CSV **is** the split manifest (no separate list). Config
    ``split`` maps as:

    * ``train`` → rows with ``split==train``
    * ``val`` / ``val_train`` → even ranks of official ``val`` (sorted
      ``case_id`` within each label)
    * ``test`` / ``val_holdout`` → odd ranks of that same official ``val``

    Volume → tensor
    ---------------
    Loads NIfTI as float32 HU. No intensity window here; YAML transforms do
    that. Geometry (pick one):

    * default — trilinear resize to ``target_size`` ``(D,H,W)``
    * ``keep_native_depth=True`` — keep native ``D``, resize in-plane to
      ``(H,W)`` (TAP-CT)
    * ``target_spacing=(sx,sy,sz)`` — resample to that mm spacing, then
      crop/pad with ``crop_mode`` (``center`` / ``random`` / ``pad``)

    Returns ``data`` as float32 ``(1, D, H, W)``. See module docstring for
    the full sample dict (``label``, ``label_vec``, ``fg_mask``, …).

    Parameters
    ----------
    data_root:
        Root directory for this dataset.
    dataset_name:
        Short tag (``"amos"`` / ``"covid_ct"`` / ``"luna25"``) used to resolve
        the global task index.
    target:
        Target name (e.g. ``"liver_lesion"``, ``"covid"``); also the CSV stem.
    split:
        ``"train"`` / ``"val"`` / ``"test"`` / ``"val_train"`` / ``"val_holdout"``.
    target_size:
        ``(D, H, W)`` for trilinear resampling / crop-pad target.
    images_subdir:
        Subdirectory of ``data_root`` containing the NIfTI volumes.  If the
        subdirectory does not exist, a fallback to ``data_root`` itself is
        attempted (useful for AMOS where images sit at root level).
    labels_subdir:
        Subdirectory of ``data_root`` containing label CSVs.
    fg_masks_root:
        Optional root containing organ-mask subfolders (AMOS ``fg_masks/``).
        Each subfolder name is treated as an organ tag and all NIfTI masks
        inside are loaded for the matching ``case_id``.
    transform:
        CTFM transform pipeline to run in ``__getitem__``.
    text_description:
        Optional override.
    oversample_minority_class:
        When ``True`` on the ``train`` split only, rebuild the epoch stream so
        positives and negatives appear equally often by cycling the minority
        class (no-op when counts match or a class is missing).
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: PathLikeStr,
        dataset_name: Literal["amos", "covid_ct", "luna25"],
        target: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        images_subdir: str = "images",
        labels_subdir: str = "labels",
        fg_masks_root: str | None = None,
        pyramid_mode: bool = False,
        pyramid_sizes: list[tuple[int, int, int]] | None = None,
        pyramid_strategy: PyramidStrategy = "resize",
        fov_p1_frac: float = 0.72,
        fov_p2_frac: float = 0.42,
        fov_bbox_margin: float = 0.08,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        text_description: str | None = None,
        oversample_minority_class: bool = False,
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        fg_mask_channels: int | None = None,
        use_external_embeddings: bool = False,
        external_embeddings_root: str | None = None,
        external_embedding_key: str = "y_hat",
        use_spectre_teacher: bool = False,
        spectre_root: str | None = None,
        spectre_combiner_dim: int = 1080,
        spectre_backbone_dim: int = 0,
        pre_resize_size: tuple[int, int, int] | None = None,
        crop_to_fg_mask: bool = False,
        crop_margin_frac: float = 0.15,
        hu_fov_crop_range: tuple[float, float] | None = None,
        single_task_label_vec: bool = False,
        targets: list[str] | None = None,
        val_split_mode: Literal["per_task", "per_case"] = "per_task",
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.dataset_name = dataset_name
        self.target = target
        self.split = split
        self.target_size = tuple(target_size)
        self.keep_native_depth = bool(keep_native_depth)
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.orientation = "".join(validate_axcodes(orientation)) if orientation is not None else None
        self.crop_mode = str(crop_mode).lower().strip()
        if self.keep_native_depth and self.target_spacing is not None:
            raise ValueError("keep_native_depth and target_spacing are mutually exclusive.")
        self.single_task_label_vec = bool(single_task_label_vec)
        # Multi-label mode: one row per case carrying every listed target's label
        # (unknown → label_mask False). ``target`` then only names the primary task.
        self.targets = [str(t) for t in targets] if targets else None
        if self.targets:
            if self.single_task_label_vec:
                raise ValueError("targets (multi-label rows) and single_task_label_vec are mutually exclusive.")
            self.target = self.targets[0]
        if val_split_mode not in ("per_task", "per_case"):
            raise ValueError(f"val_split_mode must be 'per_task' or 'per_case', got {val_split_mode!r}")
        self.val_split_mode = val_split_mode
        self._val_case_rank: dict[str, int] | None = None
        self._entry_labels: dict[str, dict[int, int]] = {}
        self.images_subdir = images_subdir
        self.labels_subdir = labels_subdir
        self.fg_masks_root = Path(fg_masks_root) if fg_masks_root else None
        self.pyramid_mode = pyramid_mode
        self.pyramid_sizes = pyramid_sizes or [(96, 96, 96), (160, 160, 160), (224, 224, 224)]
        self.pyramid_strategy: PyramidStrategy = pyramid_strategy
        self.fov_p1_frac = float(fov_p1_frac)
        self.fov_p2_frac = float(fov_p2_frac)
        self.fov_bbox_margin = float(fov_bbox_margin)
        if self.pyramid_strategy == "fov" and not self.pyramid_mode:
            raise ValueError("pyramid_strategy='fov' requires pyramid_mode=True.")
        # ── v18 additions: organ-mask-aware FoV crop pipeline ──
        # When ``crop_to_fg_mask=True``:
        #   1. Volume + per-target mask are loaded at ``pre_resize_size`` (or the
        #      raw shape when None) instead of immediately resampled to ``target_size``.
        #   2. The union bbox of the (per-target) ``fg_mask`` is expanded by
        #      ``crop_margin_frac`` on every axis and used to crop the volume +
        #      every mask plane.
        #   3. The crop is then resampled to ``target_size`` via trilinear (volume)
        #      / nearest (mask) interpolation.
        # If a case has NO mask (e.g. AMOS with no per-target file, or COVID/LUNA
        # which never have masks), the volume is just resampled to ``target_size``
        # as in the standard path — this keeps the option safe to enable globally.
        # ── v19 addition: HU-based automatic FoV crop ──
        # ``hu_fov_crop_range=(lo, hi)`` enables mask-free FoV cropping for
        # datasets without pre-computed organ masks (e.g. LUNA25).  After loading
        # at ``pre_resize_size``, a pseudo-mask is derived from the raw HU range
        # [lo, hi] and the volume is cropped to its bounding box + crop_margin_frac
        # before resampling to target_size.  Typical use:
        #   lung_nodule_malignancy: hu_fov_crop_range=(-900, -200)
        #     → crops to the lung parenchyma bounding box, giving ~2-3x higher
        #       effective voxel resolution inside the lung compared to whole-CT resize.
        self.pre_resize_size: tuple[int, int, int] | None = (
            tuple(pre_resize_size) if pre_resize_size is not None else None  # type: ignore[arg-type]
        )
        self.crop_to_fg_mask = bool(crop_to_fg_mask)
        self.crop_margin_frac = float(crop_margin_frac)
        self.hu_fov_crop_range: tuple[float, float] | None = (
            (float(hu_fov_crop_range[0]), float(hu_fov_crop_range[1])) if hu_fov_crop_range is not None else None
        )
        if self.crop_to_fg_mask and self.pyramid_mode:
            raise ValueError("crop_to_fg_mask=True is incompatible with pyramid_mode=True.")

        self._root = Path(self.data_root)
        self._images_dir = self._root / images_subdir
        if not self._images_dir.is_dir():
            # AMOS fallback: images directly under data_root
            if any(self._root.glob("*.nii.gz")):
                logger.info(
                    "[%s:%s:%s] images_subdir=%r not found; falling back to data_root.",
                    self.dataset_name,
                    self.target,
                    self.split,
                    images_subdir,
                )
                self._images_dir = self._root

        # Fixed ``fg_mask`` shape (K, D, H, W) for DataLoader batching (see :meth:`_load_organ_masks`).
        # Always use K = len(AMOS_DISEASE_NAMES) for AMOS when masks are used, so batches can mix
        # AMOS with COVID/LUNA (which also use K=15 all-false masks). Per-target mask files are
        # placed at channel ``task_index`` (0…14), not K=1 (which breaks default_collate).
        self._fg_mask_fixed_k = _FG_MASK_FIXED_K
        if self.fg_masks_root is not None and self.fg_masks_root.is_dir():
            if self.dataset_name != "amos":
                n_sub = sum(1 for p in self.fg_masks_root.iterdir() if p.is_dir())
                self._fg_mask_fixed_k = max(self._fg_mask_fixed_k, n_sub)
        # ``fg_mask_channels=0`` emits an empty (0, D, H, W) mask: models that never read
        # ``fg_mask`` (TAP-CT at native depth: 15 planes = 75-335 MB per case) otherwise pay
        # for loading, IPC, pinning and augmenting it. Only 0 (off) or the default are supported.
        if fg_mask_channels is not None:
            if int(fg_mask_channels) not in (0, self._fg_mask_fixed_k):
                raise ValueError(
                    f"fg_mask_channels must be 0 or {self._fg_mask_fixed_k} for {self.dataset_name}, got {fg_mask_channels}"
                )
            self._fg_mask_fixed_k = int(fg_mask_channels)

        self.task_index = task_index_for(self.dataset_name, self.target)
        self.task_name = CANONICAL_TASKS[self.task_index]

        self._entries: list[tuple[str, int]] = []  # (case_id, label)
        self._load_entries()

        self.oversample_minority_class = bool(oversample_minority_class)
        self.use_external_embeddings = bool(use_external_embeddings)
        self.external_embedding_key = str(external_embedding_key)
        self._external_embeddings_root = Path(external_embeddings_root) if external_embeddings_root else None
        self._warned_shared_nomask_fallback = False
        if self.use_external_embeddings and self._external_embeddings_root is None:
            raise ValueError("use_external_embeddings=True requires external_embeddings_root to be set.")
        self.use_spectre_teacher = bool(use_spectre_teacher)
        self.spectre_combiner_dim = int(spectre_combiner_dim)
        self.spectre_backbone_dim = int(spectre_backbone_dim)
        if self.spectre_backbone_dim < 0:
            raise ValueError("spectre_backbone_dim must be >= 0.")
        self._spectre_root = Path(spectre_root) if spectre_root else None
        if self.use_spectre_teacher and self._spectre_root is None:
            raise ValueError("use_spectre_teacher=True requires spectre_root to be set.")
        self._virtual_to_base = self._compute_oversample_virtual_indices()
        if self._is_identity_virtual_index_map():
            self._data = [(case_id, 0, i) for i, (case_id, _) in enumerate(self._entries)]
            self._volume_indices = OrderedDict((case_id, (i, i + 1)) for i, (case_id, _) in enumerate(self._entries))
        else:
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                self._virtual_to_base,
                lambda bi: self._entries[bi][0],
            )

        # 3 spatial dims, channel-first, no temporal.
        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)

    def _compute_oversample_virtual_indices(self) -> list[int]:
        if not self.oversample_minority_class or self.split != "train":
            return list(range(len(self._entries)))
        if self.targets:
            # Rows carry several labels; balancing one of them would skew the rest.
            logger.warning("[%s:%s] oversample_minority_class ignored for multi-label rows.", self.dataset_name, self.split)
            return list(range(len(self._entries)))
        labels = [int(y) for _, y in self._entries]
        virtual = build_balanced_oversample_indices_from_labels(labels)
        if len(virtual) != len(self._entries):
            logger.info(
                "[%s:%s:%s] oversample_minority_class=True → virtual_len=%d (raw=%d).",
                self.dataset_name,
                self.target,
                self.split,
                len(virtual),
                len(self._entries),
            )
        return virtual

    def _is_identity_virtual_index_map(self) -> bool:
        if len(self._virtual_to_base) != len(self._entries):
            return False
        return all(self._virtual_to_base[i] == i for i in range(len(self._entries)))

    # ------------------------------------------------------------------
    # Entry loading
    # ------------------------------------------------------------------
    def _load_entries(self) -> None:
        self._load_entries_csv()

        n_pos = sum(1 for _, y in self._entries if y == 1)
        logger.info(
            "[%s:%s:%s] loaded %d entries (%d positive, %d negative).",
            self.dataset_name,
            self.target,
            self.split,
            len(self._entries),
            n_pos,
            len(self._entries) - n_pos,
        )

    def _load_entries_csv(self) -> None:
        try:
            import pandas as pd  # noqa: WPS433 (lazy import to keep global imports light)
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "pandas is required to load CT classification datasets. " "Install it with `pip install pandas`."
            ) from e

        targets = list(self.targets) if self.targets else [self.target]
        per_case: dict[str, dict[int, int]] = {}
        order: list[str] = []
        for tgt in targets:
            csv_path = self._root / self.labels_subdir / f"{tgt}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(
                    f"Expected label CSV not found: {csv_path}.  "
                    f"Looked under data_root={self._root} / labels_subdir="
                    f"{self.labels_subdir} / <target>.csv."
                )
            df = pd.read_csv(csv_path)
            required_cols = {"case_id", tgt, "split"}
            missing = required_cols - set(df.columns)
            if missing:
                raise ValueError(
                    f"{csv_path} is missing required columns: {sorted(missing)}. " f"Found: {list(df.columns)}"
                )
            df = self._select_split_rows(df, label_col=tgt)
            task_index = task_index_for(self.dataset_name, tgt)
            for _, row in df.iterrows():
                case_id = str(row["case_id"])
                if not case_id.endswith(".nii.gz"):
                    continue
                if case_id not in per_case:
                    per_case[case_id] = {}
                    order.append(case_id)
                per_case[case_id][task_index] = int(row[tgt])
        primary = task_index_for(self.dataset_name, targets[0])
        self._entry_labels = per_case
        # Scalar ``label`` follows the primary target; -1 = not labelled for it.
        self._entries = [(case_id, per_case[case_id].get(primary, -1)) for case_id in order]

    def _select_split_rows(self, df: "pd.DataFrame", label_col: str) -> "pd.DataFrame":  # noqa: F821
        """Rows of one target CSV for ``self.split``.

        ``train`` is taken as stored. ``val`` / ``test`` (aliases ``val_train`` /
        ``val_holdout``) carve the official ``val`` rows 50/50:

        * ``per_task`` — even / odd ranks of ``case_id`` within each label of this
          CSV (exactly balanced, but a case can land in val for one task and test
          for another).
        * ``per_case`` — even / odd ranks of ``case_id`` among the official-val
          cases of *every* CSV in the labels dir, so each case has one split
          shared by all tasks (needed for multi-label rows and a fair
          joint-vs-pertask comparison).
        """
        import pandas as pd  # noqa: WPS433

        if self.split not in ("val", "val_train", "test", "val_holdout"):
            return df[df["split"] == self.split].copy()
        df = df[df["split"] == "val"].copy()
        take_even = self.split in ("val", "val_train")
        if self.val_split_mode == "per_case":
            rank = self._official_val_case_rank()
            parity = 0 if take_even else 1
            keep = df["case_id"].astype(str).map(lambda c: rank.get(c, 0) % 2 == parity)
            return df[keep.to_numpy()].copy()
        parts: list[pd.DataFrame] = []
        for _, group in df.groupby(label_col, sort=False):
            g = group.sort_values("case_id", kind="mergesort").reset_index(drop=True)
            parts.append(g.iloc[::2].copy() if take_even else g.iloc[1::2].copy())
        return pd.concat(parts, ignore_index=True) if parts else df.iloc[0:0].copy()

    def _official_val_case_rank(self) -> dict[str, int]:
        """``case_id → rank`` over the sorted union of official-val cases of all label CSVs."""
        if self._val_case_rank is None:
            import pandas as pd  # noqa: WPS433

            ids: set[str] = set()
            for csv_path in sorted((self._root / self.labels_subdir).glob("*.csv")):
                df = pd.read_csv(csv_path, usecols=lambda c: c in ("case_id", "split"))
                if "split" in df.columns and "case_id" in df.columns:
                    ids.update(str(c) for c in df.loc[df["split"] == "val", "case_id"])
            self._val_case_rank = {c: i for i, c in enumerate(sorted(ids))}
        return self._val_case_rank

    # ------------------------------------------------------------------
    # Volume / mask loading
    # ------------------------------------------------------------------
    def _effective_load_size(self) -> tuple[int, int, int]:
        """Spatial size used by ``_load_volume`` / ``_load_organ_masks`` *before*
        any optional FoV crop.  When ``pre_resize_size`` is set we load at that
        (typically larger) resolution so the subsequent organ-mask crop
        recovers detail that would otherwise be lost to the 96^3 downsample.
        """
        return self.pre_resize_size if self.pre_resize_size is not None else self.target_size

    def _geom_size(self, current_d: int) -> tuple[int, int, int]:
        """Output ``(D, H, W)``; preserves ``current_d`` when ``keep_native_depth``."""
        if self.keep_native_depth:
            return (int(current_d), int(self.target_size[1]), int(self.target_size[2]))
        return (int(self.target_size[0]), int(self.target_size[1]), int(self.target_size[2]))

    def _load_volume(
        self, case_id: str, *, return_crop_starts: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[int, int, int] | None]:
        img_path = self._images_dir / case_id
        prefix = f"[{self.dataset_name}:{self.target}:{self.split}] case_id={case_id} "
        if self.target_spacing is not None and self.pre_resize_size is None:
            out = load_spacing_resampled_nifti_volume(
                img_path,
                target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                target_size_dhw=self.target_size,  # type: ignore[arg-type]
                error_prefix=prefix,
                transpose_hwd_to_dhw=True,
                orientation=self.orientation,
                crop_mode=self.crop_mode,
                return_crop_starts=True,
            )
            volume, starts = out  # type: ignore[misc]
            if return_crop_starts:
                return volume, starts
            return volume
        # With keep_native_depth, still load through the shared helper so in-plane
        # size matches target H/W while D stays native (unless pre_resize_size set).
        load_size = self._effective_load_size()
        volume = load_resampled_nifti_volume(
            img_path,
            load_size,
            error_prefix=prefix,
            keep_native_depth=self.keep_native_depth and self.pre_resize_size is None,
            orientation=self.orientation,
        )
        if return_crop_starts:
            return volume, None
        return volume

    def _resample_volume(self, volume: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        return _resize_volume_1dhw(volume, size, keep_native_depth=False, mode="trilinear")

    def _resample_mask(self, mask: torch.Tensor, size: tuple[int, int, int]) -> torch.Tensor:
        out = _resize_volume_1dhw(mask.float(), size, keep_native_depth=False, mode="nearest")
        return (out > 0.5).to(torch.bool)

    def _maybe_fov_crop(
        self,
        volume: torch.Tensor,
        organ_masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Crop + resample ``volume``/``organ_masks`` to ``self.target_size``.

        Three operating modes (checked in priority order):

        1. **Organ-mask crop** (``crop_to_fg_mask=True``): crop to the bounding
           box of the per-target organ mask (expanded by ``crop_margin_frac``).
           Falls through to mode 3 when the mask is empty.

        2. **HU-range crop** (``hu_fov_crop_range=(lo, hi)``): when no organ
           mask is available (or ``crop_to_fg_mask=False``), derive a
           pseudo-mask from raw HU voxels in [lo, hi] and crop to its bbox.
           Typical use: ``(-900, -200)`` for LUNA25 to crop to the lung
           parenchyma region before resizing to ``target_size``.

        3. **Plain resize**: resample the full loaded volume to ``target_size``.
        """
        D, H, W = volume.shape[1:]

        # ── Mode 1: organ-mask crop ───────────────────────────────────────────
        if self.crop_to_fg_mask:
            mask_for_bbox: torch.Tensor
            if self.dataset_name == "amos" and self.task_index < organ_masks.shape[0]:
                mask_for_bbox = organ_masks[self.task_index : self.task_index + 1]
            else:
                mask_for_bbox = organ_masks

            bbox = _union_mask_bbox(mask_for_bbox)
            if bbox is not None:
                bbox = _expand_bbox(*bbox, (D, H, W), self.crop_margin_frac)
                volume = _crop_volume(volume, bbox)
                if organ_masks.numel() > 0:
                    organ_masks = _crop_volume(organ_masks, bbox)
                out_size = self._geom_size(volume.shape[1])
                volume = self._resample_volume(volume, out_size)
                organ_masks = self._resample_mask(organ_masks, out_size)
                return volume, organ_masks
            # Mask empty → fall through to HU crop or plain resize below.

        # ── Mode 2: HU-range pseudo-mask crop ────────────────────────────────
        if self.hu_fov_crop_range is not None:
            hu_lo, hu_hi = self.hu_fov_crop_range
            # volume[0] is the raw HU channel (before ScaleIntensityRange).
            pseudo_mask = ((volume[0] >= hu_lo) & (volume[0] <= hu_hi)).unsqueeze(0)  # shape (1, D, H, W)
            bbox = _union_mask_bbox(pseudo_mask)
            if bbox is not None:
                bbox = _expand_bbox(*bbox, (D, H, W), self.crop_margin_frac)
                volume = _crop_volume(volume, bbox)
                if organ_masks.numel() > 0:
                    organ_masks = _crop_volume(organ_masks, bbox)
                out_size = self._geom_size(volume.shape[1])
                volume = self._resample_volume(volume, out_size)
                organ_masks = self._resample_mask(organ_masks, out_size)
                return volume, organ_masks

        # Spacing-aware loads already produced the final geometry (crop or pad at
        # ``target_spacing``). With ``crop_mode="pad"`` the volume is deliberately
        # larger than ``target_size`` (full-volume sliding window), so never
        # squash it back to ``target_size`` here.
        if self.target_spacing is not None and self.pre_resize_size is None:
            return volume, organ_masks

        # ── Mode 3: plain resize ─────────────────────────────────────────────
        out_size = self._geom_size(volume.shape[1])
        if tuple(volume.shape[1:]) != out_size:
            volume = self._resample_volume(volume, out_size)
            organ_masks = self._resample_mask(organ_masks, out_size)
        return volume, organ_masks

    def _load_organ_masks(
        self,
        case_id: str,
        *,
        crop_starts: tuple[int, int, int] | None = None,
        out_shape: tuple[int, int, int] | None = None,
    ) -> torch.Tensor:
        """Load organ masks for ``case_id`` into a **fixed**-K boolean tensor.

        ``out_shape`` is the loaded volume's ``(D, H, W)``; masks are produced at
        that geometry (it differs from ``target_size`` for ``crop_mode="pad"`` and
        for ``keep_native_depth``).

        ``K`` is constant for this dataset (``self._fg_mask_fixed_k``): rows are
        sorted organ folders under ``fg_masks_root``; missing files stay zero.
        COVID-CT / LUNA25 (no ``fg_masks_root``) return an all-False tensor of
        the same shape so multi-task ``ConcatDataset`` batches can collate.
        When ``target_spacing`` is set, masks use the same spacing resample + crop
        as the volume (``crop_starts``).
        """
        use_spacing = self.target_spacing is not None and self.pre_resize_size is None
        load_size = self.target_size if use_spacing else self._effective_load_size()
        if out_shape is not None:
            load_size = tuple(int(x) for x in out_shape)
        D, H, W = load_size
        K = self._fg_mask_fixed_k
        if K == 0:
            return torch.zeros((0, D, H, W), dtype=torch.bool)
        out = torch.zeros((K, D, H, W), dtype=torch.bool)
        if self.fg_masks_root is None or not self.fg_masks_root.is_dir():
            return out

        def _place(mask: torch.Tensor) -> None:
            if self.dataset_name == "amos" and self.task_index < _FG_MASK_FIXED_K:
                out[self.task_index] = mask
            else:
                out[0] = mask

        # Per-target AMOS layout: fg_masks/<target>/<case_id>.nii.gz  → one plane at task_index (0…14)
        direct_mask_path = self.fg_masks_root / case_id
        if direct_mask_path.is_file():
            if use_spacing:
                m = load_spacing_resampled_nifti_volume(
                    direct_mask_path,
                    target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                    target_size_dhw=self.target_size,  # type: ignore[arg-type]
                    error_prefix=f"[{self.dataset_name}:{self.target}:{self.split}] mask ",
                    transpose_hwd_to_dhw=True,
                    orientation=self.orientation,
                    crop_mode=self.crop_mode,
                    crop_starts=crop_starts,
                    interpolator="nearest",
                )
                _place((m[0] > 0.5).to(torch.bool))
            else:
                try:
                    import nibabel as nib  # noqa: WPS433
                except ImportError:
                    return out
                arr, _ = read_nifti_dhw(direct_mask_path, self.orientation)
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                t = F.interpolate(t, size=load_size, mode="nearest")
                _place((t > 0.5).squeeze(0).squeeze(0).to(torch.bool))
            return out

        try:
            import nibabel as nib  # noqa: WPS433
        except ImportError:
            return out

        # Legacy multi-organ layout: fg_masks/<organ>/<case_id>.nii.gz
        for i, organ_dir in enumerate(sorted(p for p in self.fg_masks_root.iterdir() if p.is_dir())):
            if i >= K:
                break
            mask_path = organ_dir / case_id
            if not mask_path.is_file():
                continue
            if use_spacing:
                m = load_spacing_resampled_nifti_volume(
                    mask_path,
                    target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                    target_size_dhw=self.target_size,  # type: ignore[arg-type]
                    error_prefix=f"[{self.dataset_name}:{self.target}:{self.split}] mask ",
                    transpose_hwd_to_dhw=True,
                    orientation=self.orientation,
                    crop_mode=self.crop_mode,
                    crop_starts=crop_starts,
                    interpolator="nearest",
                )
                out[i] = (m[0] > 0.5).to(torch.bool)
            else:
                arr, _ = read_nifti_dhw(mask_path, self.orientation)
                t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)
                t = F.interpolate(t, size=load_size, mode="nearest")
                out[i] = (t > 0.5).squeeze(0).squeeze(0).to(torch.bool)
        return out

    def _load_external_embedding(self, case_id: str) -> torch.Tensor:
        if not self.use_external_embeddings or self._external_embeddings_root is None:
            return torch.zeros((1,), dtype=torch.float32)
        case_stem = case_id.replace(".nii.gz", "")
        h5_path = self._external_embeddings_root / self.dataset_name / self.target / f"{case_stem}.h5"
        # AMOS per-task masked extraction can miss cases without a task mask.
        # Fall back to shared no-mask embeddings when available.
        if (not h5_path.is_file()) and self.dataset_name == "amos":
            shared_h5 = self._external_embeddings_root / "amos" / "_shared_nomask" / f"{case_stem}.h5"
            if shared_h5.is_file():
                if not self._warned_shared_nomask_fallback:
                    logger.warning(
                        "[%s:%s:%s] Missing per-task embedding(s); falling back to amos/_shared_nomask when needed.",
                        self.dataset_name,
                        self.target,
                        self.split,
                    )
                    self._warned_shared_nomask_fallback = True
                h5_path = shared_h5
        if not h5_path.is_file():
            raise FileNotFoundError(
                f"External embedding not found for case_id={case_id}: {h5_path}. "
                "Expected <root>/<dataset>/<target>/<case_stem>.h5"
            )
        with h5py.File(h5_path, "r") as hf:
            if self.external_embedding_key not in hf:
                raise KeyError(
                    f"Embedding key '{self.external_embedding_key}' not in {h5_path}. "
                    f"Available keys: {list(hf.keys())}"
                )
            arr = np.asarray(hf[self.external_embedding_key][:], dtype=np.float32)
        return torch.from_numpy(arr.reshape(-1))

    def _load_spectre_combiner(self, case_id: str) -> tuple[torch.Tensor, bool]:
        """Load SPECTRE combiner-CLS target (``y_hat`` prefix) for distillation; pancancer style.

        Expected layout: ``<spectre_root>/<target>/<case_stem>.h5`` (e.g. ``.../ascites/amos_5070.h5``),
        with dataset key ``y_hat`` and at least ``spectre_combiner_dim`` values (uses first *dim* only).
        """
        if not self.use_spectre_teacher or self._spectre_root is None:
            d = self.spectre_combiner_dim
            return torch.zeros(d, dtype=torch.float32), False
        case_stem = case_id.replace(".nii.gz", "")
        h5_path = self._spectre_root / self.target / f"{case_stem}.h5"
        if not h5_path.is_file() and self.dataset_name == "amos":
            g = self._spectre_root / "_global" / f"{case_stem}.h5"
            if g.is_file():
                h5_path = g
        if not h5_path.is_file():
            return (
                torch.zeros(self.spectre_combiner_dim, dtype=torch.float32),
                False,
            )
        with h5py.File(h5_path, "r") as hf:
            if "y_hat" not in hf:
                return (
                    torch.zeros(self.spectre_combiner_dim, dtype=torch.float32),
                    False,
                )
            y = np.asarray(hf["y_hat"][: self.spectre_combiner_dim], dtype=np.float32)
            if y.size < self.spectre_combiner_dim:
                return (
                    torch.zeros(self.spectre_combiner_dim, dtype=torch.float32),
                    False,
                )
        return (
            torch.from_numpy(y.copy()),
            True,
        )

    def _load_spectre_backbone(self, case_id: str) -> tuple[torch.Tensor, bool]:
        """Load SPECTRE backbone target for branch-2 distillation.

        Preferred source is explicit H5 key ``backbone_cls``:
        * 1D ``(D,)`` vector, or
        * 2D ``(N, D)`` per-crop vectors (mean-aggregated here to ``(D,)``).

        Compatibility fallback: when ``backbone_cls`` is missing but ``y_hat``
        exists with enough dimensions, use slice ``y_hat[1080:1080 + D]``.
        This matches the historical export layout where combiner occupies the
        first 1080 dims and backbone-style representation is stored in the next
        1080 dims.
        """
        d = self.spectre_backbone_dim
        if d <= 0 or not self.use_spectre_teacher or self._spectre_root is None:
            return torch.zeros(max(d, 0), dtype=torch.float32), False
        z = torch.zeros(d, dtype=torch.float32)
        case_stem = case_id.replace(".nii.gz", "")
        h5_path = self._spectre_root / self.target / f"{case_stem}.h5"
        if not h5_path.is_file() and self.dataset_name == "amos":
            g = self._spectre_root / "_global" / f"{case_stem}.h5"
            if g.is_file():
                h5_path = g
        if not h5_path.is_file():
            return z, False
        with h5py.File(h5_path, "r") as hf:
            if "backbone_cls" in hf:
                arr = np.asarray(hf["backbone_cls"][:], dtype=np.float32)
                if arr.ndim == 1 and arr.size >= d:
                    return torch.from_numpy(arr[:d].copy()), True
                if arr.ndim == 2 and arr.shape[1] >= d and arr.shape[0] > 0:
                    return torch.from_numpy(arr[:, :d].mean(axis=0).astype(np.float32, copy=True)), True
            if "y_hat" in hf:
                # Legacy fallback: use the "backbone segment" packed after combiner dims.
                y = np.asarray(hf["y_hat"][:], dtype=np.float32).reshape(-1)
                start = 1080
                end = start + d
                if y.size >= end:
                    return torch.from_numpy(y[start:end].copy()), True
        return z, False

    # ------------------------------------------------------------------
    # torch.utils.data.Dataset API
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._virtual_to_base)

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_i = self._virtual_to_base[index]
        case_id, label = self._entries[base_i]
        volume, crop_starts = self._load_volume(case_id, return_crop_starts=True)  # type: ignore[misc]
        organ_masks = self._load_organ_masks(
            case_id, crop_starts=crop_starts, out_shape=tuple(volume.shape[1:])  # type: ignore[arg-type]
        )
        if organ_masks.numel() > 0 and organ_masks.shape[-3:] != volume.shape[-3:]:
            organ_masks = self._resample_mask(organ_masks, tuple(volume.shape[1:]))
        # v18: optionally crop both to the per-target organ-mask bbox
        # (expanded by crop_margin_frac) and resample to target_size. This is
        # the fix for small focal tasks that lose all signal under the default
        # whole-body 96^3 resample (kidney_stone, gallstone, liver_*, etc.).
        # Safe no-op when ``crop_to_fg_mask=False`` and ``pre_resize_size=None``.
        volume, organ_masks = self._maybe_fov_crop(volume, organ_masks)

        if self.single_task_label_vec:
            label_vec = torch.zeros(1, dtype=torch.float32)
            label_mask = torch.zeros(1, dtype=torch.bool)
            if label in (0, 1):
                label_vec[0] = float(label)
                label_mask[0] = True
        else:
            # Canonical 17-wide layout; multi-label rows fill every labelled task.
            label_vec = torch.zeros(NUM_TASKS, dtype=torch.float32)
            label_mask = torch.zeros(NUM_TASKS, dtype=torch.bool)
            for task_index, y in self._entry_labels.get(case_id, {self.task_index: label}).items():
                if y in (0, 1):
                    label_vec[task_index] = float(y)
                    label_mask[task_index] = True

        sample: dict[str, Any] = {
            "data": volume,
            "label": torch.tensor(int(label) if label in (0, 1) else 0, dtype=torch.int64),
            "label_vec": label_vec,
            "label_mask": label_mask,
            "task_index": torch.tensor(self.task_index, dtype=torch.int64),
            # Multi-label rows carry the dataset-level name; records resolve per column.
            "task_name": self.dataset_name if self.targets else self.task_name,
            "dataset_name": self.dataset_name,
            "case_id": case_id,
            "fg_mask": organ_masks,
        }
        if self.use_external_embeddings:
            sample["ctnexus_embedding"] = self._load_external_embedding(case_id)

        if self.use_spectre_teacher:
            comb, ok = self._load_spectre_combiner(case_id)
            sample["spectre_combiner"] = comb
            sample["spectre_valid"] = torch.tensor(bool(ok), dtype=torch.bool)
        if self.spectre_backbone_dim > 0:
            bb, bb_file_ok = self._load_spectre_backbone(case_id)
            # Backbone distillation matches the ROI path (``roi_emb``); only for AMOS mask-based tasks.
            use_roi_teacher = self.dataset_name == "amos" and int(self.task_index) in SPECTRE_ROI_BACKBONE_TASK_INDICES
            sample["spectre_backbone"] = bb
            sample["spectre_backbone_valid"] = torch.tensor(
                bool(bb_file_ok and use_roi_teacher and self.use_spectre_teacher),
                dtype=torch.bool,
            )

        if self.pyramid_mode:
            if self.pyramid_strategy == "fov":
                pyramid = build_pyramid_fov(
                    volume,
                    organ_masks,
                    self.pyramid_sizes,
                    fov_p1_frac=self.fov_p1_frac,
                    fov_p2_frac=self.fov_p2_frac,
                    margin_frac=self.fov_bbox_margin,
                )
            else:
                pyramid = [self._resample_volume(volume, tuple(sz)) for sz in self.pyramid_sizes]
            for i, p in enumerate(pyramid):
                sample[f"data_p{i}"] = p
            sample["data"] = pyramid[-1]

        if self.transform is not None:
            sample = self.transform(sample)

        return _detach_clone_tensors_for_collate(sample)


# ----------------------------------------------------------------------
# Thin per-dataset subclasses
# ----------------------------------------------------------------------
class AMOSClassificationDataset(CTBinaryClassificationDataset):
    """One AMOS disease binary (``amos_cls``).

    Expects::

        <data_root>/images/<case_id>.nii.gz
        <data_root>/labels/<target>.csv          # case_id,<target>,split
        <data_root>/fg_masks/<target>/<case_id>.nii.gz   # if use_fg_masks

    Split manifest: ``labels/<target>.csv`` (challenge release; values
    ``train``/``val`` only). Config ``val``/``test`` carve that official
    ``val`` 50/50 — see :class:`CTBinaryClassificationDataset`.

    ``case_id`` is the NIfTI filename (must end with ``.nii.gz``). ``<target>``
    is one of the AMOS disease names (e.g. ``liver_lesion``, ``fatty_liver``).
    Labels are ``0``/``1``.

    Emits float32 ``data`` ``(1,D,H,W)`` in HU (geometry via base class).
    With ``use_fg_masks=True`` and ``fg_masks/<target>/`` present, that organ
    mask is placed at channel ``task_index`` of ``fg_mask`` ``(15,D,H,W)``.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: PathLikeStr,
        target: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        pyramid_mode: bool = False,
        pyramid_sizes: list[tuple[int, int, int]] | None = None,
        pyramid_strategy: PyramidStrategy = "resize",
        fov_p1_frac: float = 0.72,
        fov_p2_frac: float = 0.42,
        fov_bbox_margin: float = 0.08,
        use_fg_masks: bool = True,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        text_description: str | None = None,
        oversample_minority_class: bool = False,
        use_external_embeddings: bool = False,
        external_embeddings_root: str | None = None,
        external_embedding_key: str = "y_hat",
        use_spectre_teacher: bool = False,
        spectre_root: str | None = None,
        spectre_combiner_dim: int = 1080,
        spectre_backbone_dim: int = 0,
        pre_resize_size: tuple[int, int, int] | None = None,
        crop_to_fg_mask: bool = False,
        crop_margin_frac: float = 0.15,
        hu_fov_crop_range: tuple[float, float] | None = None,
        single_task_label_vec: bool = False,
        targets: list[str] | None = None,
        val_split_mode: Literal["per_task", "per_case"] = "per_task",
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        fg_mask_channels: int | None = None,
        **_kwargs: Any,  # absorb extra config fields (dataset_name, images_subdir, …)
    ) -> None:
        fg_masks_root = None
        if use_fg_masks:
            # Single-task behavior: only use this target's mask folder when it exists.
            task_mask_dir = Path(data_root) / "fg_masks" / target
            if task_mask_dir.is_dir():
                fg_masks_root = str(task_mask_dir)
        super().__init__(
            data_root=data_root,
            dataset_name="amos",
            target=target,
            split=split,
            target_size=target_size,
            images_subdir="images",
            labels_subdir="labels",
            fg_masks_root=fg_masks_root,
            pyramid_mode=pyramid_mode,
            pyramid_sizes=pyramid_sizes,
            pyramid_strategy=pyramid_strategy,
            fov_p1_frac=fov_p1_frac,
            fov_p2_frac=fov_p2_frac,
            fov_bbox_margin=fov_bbox_margin,
            transform=transform,
            text_description=text_description,
            oversample_minority_class=oversample_minority_class,
            keep_native_depth=keep_native_depth,
            target_spacing=target_spacing,
            orientation=orientation,
            crop_mode=crop_mode,
            fg_mask_channels=fg_mask_channels,
            use_external_embeddings=use_external_embeddings,
            external_embeddings_root=external_embeddings_root,
            external_embedding_key=external_embedding_key,
            use_spectre_teacher=use_spectre_teacher,
            spectre_root=spectre_root,
            spectre_combiner_dim=spectre_combiner_dim,
            spectre_backbone_dim=spectre_backbone_dim,
            pre_resize_size=pre_resize_size,
            crop_to_fg_mask=crop_to_fg_mask,
            crop_margin_frac=crop_margin_frac,
            hu_fov_crop_range=hu_fov_crop_range,
            single_task_label_vec=single_task_label_vec,
            targets=targets,
            val_split_mode=val_split_mode,
        )


class COVIDCTClassificationDataset(CTBinaryClassificationDataset):
    """COVID-CT binary (``covid_ct_cls``), single task ``covid``.

    Expects::

        <data_root>/images/<case_id>.nii.gz
        <data_root>/labels/covid.csv             # case_id,covid,split

    Split manifest: ``labels/covid.csv`` (``train``/``val``). Config
    ``val``/``test`` carve official ``val`` 50/50 — see base class.

    ``case_id`` ends with ``.nii.gz``; ``covid`` is ``0``/``1``. No organ
    masks (``fg_mask`` is all-False). Same volume tensor contract as
    :class:`CTBinaryClassificationDataset`.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: PathLikeStr,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target: str = "covid",
        target_size: tuple[int, int, int] = (96, 96, 96),
        pyramid_mode: bool = False,
        pyramid_sizes: list[tuple[int, int, int]] | None = None,
        pyramid_strategy: PyramidStrategy = "resize",
        fov_p1_frac: float = 0.72,
        fov_p2_frac: float = 0.42,
        fov_bbox_margin: float = 0.08,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        text_description: str | None = None,
        oversample_minority_class: bool = False,
        use_external_embeddings: bool = False,
        external_embeddings_root: str | None = None,
        external_embedding_key: str = "y_hat",
        use_spectre_teacher: bool = False,
        spectre_root: str | None = None,
        spectre_combiner_dim: int = 1080,
        spectre_backbone_dim: int = 0,
        pre_resize_size: tuple[int, int, int] | None = None,
        crop_to_fg_mask: bool = False,
        crop_margin_frac: float = 0.15,
        hu_fov_crop_range: tuple[float, float] | None = None,
        single_task_label_vec: bool = False,
        targets: list[str] | None = None,
        val_split_mode: Literal["per_task", "per_case"] = "per_task",
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        fg_mask_channels: int | None = None,
        **_kwargs: Any,  # absorb extra config fields (dataset_name, images_subdir, …)
    ) -> None:
        super().__init__(
            data_root=data_root,
            dataset_name="covid_ct",
            target=target,
            split=split,
            target_size=target_size,
            images_subdir="images",
            labels_subdir="labels",
            fg_masks_root=None,
            pyramid_mode=pyramid_mode,
            pyramid_sizes=pyramid_sizes,
            pyramid_strategy=pyramid_strategy,
            fov_p1_frac=fov_p1_frac,
            fov_p2_frac=fov_p2_frac,
            fov_bbox_margin=fov_bbox_margin,
            transform=transform,
            text_description=text_description,
            oversample_minority_class=oversample_minority_class,
            keep_native_depth=keep_native_depth,
            target_spacing=target_spacing,
            orientation=orientation,
            crop_mode=crop_mode,
            fg_mask_channels=fg_mask_channels,
            use_external_embeddings=use_external_embeddings,
            external_embeddings_root=external_embeddings_root,
            external_embedding_key=external_embedding_key,
            use_spectre_teacher=use_spectre_teacher,
            spectre_root=spectre_root,
            spectre_combiner_dim=spectre_combiner_dim,
            spectre_backbone_dim=spectre_backbone_dim,
            pre_resize_size=pre_resize_size,
            crop_to_fg_mask=crop_to_fg_mask,
            crop_margin_frac=crop_margin_frac,
            hu_fov_crop_range=hu_fov_crop_range,
            single_task_label_vec=single_task_label_vec,
            targets=targets,
            val_split_mode=val_split_mode,
        )


class LUNA25ClassificationDataset(CTBinaryClassificationDataset):
    """LUNA25 binary (``luna25_cls``), task ``lung_nodule_malignancy``.

    Expects::

        <data_root>/images/<case_id>.nii.gz
        <data_root>/labels/lung_nodule_malignancy.csv
            # case_id,lung_nodule_malignancy,split

    Split manifest: ``labels/lung_nodule_malignancy.csv`` (``train``/``val``).
    Config ``val``/``test`` carve official ``val`` 50/50 — see base class.

    ``case_id`` ends with ``.nii.gz``; label column ``0``/``1``. No organ
    masks. Optional ``hu_fov_crop_range`` (e.g. ``(-900, -200)``) crops to
    lung-like HU before resize — see base class.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: PathLikeStr,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target: str = "lung_nodule_malignancy",
        target_size: tuple[int, int, int] = (96, 96, 96),
        pyramid_mode: bool = False,
        pyramid_sizes: list[tuple[int, int, int]] | None = None,
        pyramid_strategy: PyramidStrategy = "resize",
        fov_p1_frac: float = 0.72,
        fov_p2_frac: float = 0.42,
        fov_bbox_margin: float = 0.08,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        text_description: str | None = None,
        oversample_minority_class: bool = False,
        use_external_embeddings: bool = False,
        external_embeddings_root: str | None = None,
        external_embedding_key: str = "y_hat",
        use_spectre_teacher: bool = False,
        spectre_root: str | None = None,
        spectre_combiner_dim: int = 1080,
        spectre_backbone_dim: int = 0,
        pre_resize_size: tuple[int, int, int] | None = None,
        crop_to_fg_mask: bool = False,
        crop_margin_frac: float = 0.15,
        hu_fov_crop_range: tuple[float, float] | None = None,
        single_task_label_vec: bool = False,
        targets: list[str] | None = None,
        val_split_mode: Literal["per_task", "per_case"] = "per_task",
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        fg_mask_channels: int | None = None,
        **_kwargs: Any,  # absorb extra config fields (dataset_name, images_subdir, …)
    ) -> None:
        super().__init__(
            data_root=data_root,
            dataset_name="luna25",
            target=target,
            split=split,
            target_size=target_size,
            images_subdir="images",
            labels_subdir="labels",
            fg_masks_root=None,
            pyramid_mode=pyramid_mode,
            pyramid_sizes=pyramid_sizes,
            pyramid_strategy=pyramid_strategy,
            fov_p1_frac=fov_p1_frac,
            fov_p2_frac=fov_p2_frac,
            fov_bbox_margin=fov_bbox_margin,
            transform=transform,
            text_description=text_description,
            oversample_minority_class=oversample_minority_class,
            keep_native_depth=keep_native_depth,
            target_spacing=target_spacing,
            orientation=orientation,
            crop_mode=crop_mode,
            fg_mask_channels=fg_mask_channels,
            use_external_embeddings=use_external_embeddings,
            external_embeddings_root=external_embeddings_root,
            external_embedding_key=external_embedding_key,
            use_spectre_teacher=use_spectre_teacher,
            spectre_root=spectre_root,
            spectre_combiner_dim=spectre_combiner_dim,
            spectre_backbone_dim=spectre_backbone_dim,
            pre_resize_size=pre_resize_size,
            crop_to_fg_mask=crop_to_fg_mask,
            single_task_label_vec=single_task_label_vec,
            targets=targets,
            val_split_mode=val_split_mode,
            crop_margin_frac=crop_margin_frac,
            hu_fov_crop_range=hu_fov_crop_range,
        )


class AMOSMultiLabelDataset(CTFMDataset):
    """AMOS multi-label data merged from ``labels/<disease>.csv`` (challenge layout).

    Volume loading matches :class:`CTBinaryClassificationDataset`: raw HU,
    optional foreground body mask multiply, then trilinear resize.
    Any clipping/normalization/augmentation must be configured via transforms.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        use_fg_mask: bool = False,
        disease_names: list[str] | None = None,
        disease_filter: str | None = None,
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        oversample_minority_class: bool = False,
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.split = split
        self.target_size = target_size
        self.use_fg_mask = use_fg_mask
        self.disease_names: list[str] = disease_names if disease_names is not None else AMOS_DISEASE_NAMES
        self.disease_filter = disease_filter
        self.oversample_minority_class = bool(oversample_minority_class)

        root = Path(data_root)
        self._labels_dir = root / "labels"
        self._images_dir = root / "images"
        self._fg_masks_dir = root / "fg_masks"

        self._case_ids: list[str] = []
        self._label_table: dict[str, np.ndarray] = {}
        self._build_label_table()

        if self.disease_filter is not None and self.split != "test":
            if self.disease_filter not in self.disease_names:
                raise ValueError(f"disease_filter={self.disease_filter!r} not in disease_names={self.disease_names}.")
            fi = self.disease_names.index(self.disease_filter)
            n_before = len(self._case_ids)
            self._case_ids = [
                cid for cid in self._case_ids if cid in self._label_table and not np.isnan(self._label_table[cid][fi])
            ]
            logger.info(
                "AMOSMultiLabelDataset [%s]: disease_filter=%r → %d/%d cases.",
                self.split,
                self.disease_filter,
                len(self._case_ids),
                n_before,
            )

        self._virtual_to_base = self._compute_amos_oversample_virtual_indices()
        if self._is_identity_amos_virtual_index_map():
            self._data = [(cid, 0, i) for i, cid in enumerate(self._case_ids)]
            self._volume_indices = OrderedDict([("all_cases", (0, len(self._case_ids)))])
        else:
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                self._virtual_to_base,
                lambda bi: self._case_ids[bi],
            )

        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)

    def _build_label_table(self) -> None:
        try:
            import pandas as pd  # noqa: WPS433
        except ImportError as e:  # pragma: no cover
            raise ImportError("pandas is required for AMOS multi-label CSV loading.") from e

        n = len(self.disease_names)
        combined: dict[str, np.ndarray] = {}
        case_split: dict[str, str] = {}

        for idx, disease in enumerate(self.disease_names):
            csv_path = self._labels_dir / f"{disease}.csv"
            if not csv_path.exists():
                logger.warning("Missing CSV for disease %s: %s", disease, csv_path)
                continue
            df = pd.read_csv(csv_path)
            for _, row in df.iterrows():
                case_id = str(row["case_id"])
                lv = float(row[disease])
                sp = str(row["split"])
                if case_id not in combined:
                    combined[case_id] = np.full(n, np.nan, dtype=np.float32)
                combined[case_id][idx] = lv
                if case_id not in case_split or sp == "train":
                    case_split[case_id] = sp

        if self.split == "test":
            self._case_ids = sorted(p.name for p in self._images_dir.glob("*.nii.gz"))
            for cid in self._case_ids:
                if cid not in combined:
                    combined[cid] = np.full(n, np.nan, dtype=np.float32)
        else:
            self._case_ids = sorted(cid for cid, sp in case_split.items() if sp == self.split)

        self._label_table = {cid: combined[cid] for cid in self._case_ids if cid in combined}
        logger.info("AMOSMultiLabelDataset [%s]: %d cases.", self.split, len(self._case_ids))

    def _compute_amos_oversample_virtual_indices(self) -> list[int]:
        if (
            not self.oversample_minority_class
            or self.split != "train"
            or self.disease_filter is None
            or not self._case_ids
        ):
            return list(range(len(self._case_ids)))
        fi = self.disease_names.index(self.disease_filter)
        labels = [int(self._label_table[cid][fi]) for cid in self._case_ids]
        virtual = build_balanced_oversample_indices_from_labels(labels)
        if len(virtual) != len(self._case_ids):
            logger.info(
                "AMOSMultiLabelDataset [%s] disease_filter=%r: oversample_minority_class=True "
                "→ virtual_len=%d (raw=%d).",
                self.split,
                self.disease_filter,
                len(virtual),
                len(self._case_ids),
            )
        return virtual

    def _is_identity_amos_virtual_index_map(self) -> bool:
        if len(self._virtual_to_base) != len(self._case_ids):
            return False
        return all(self._virtual_to_base[i] == i for i in range(len(self._case_ids)))

    def _load_volume(self, case_id: str) -> torch.Tensor:
        try:
            import nibabel as nib  # noqa: WPS433
        except ImportError as e:  # pragma: no cover
            raise ImportError("nibabel is required.") from e

        img_path = self._images_dir / case_id
        if not img_path.is_file():
            raise FileNotFoundError(f"Volume not found: {img_path}")
        vol = nib.load(str(img_path)).get_fdata(dtype=np.float32)
        if self.use_fg_mask:
            mp = self._fg_masks_dir / case_id
            if mp.exists():
                fg = nib.load(str(mp)).get_fdata(dtype=np.float32)
                vol = vol * (fg > 0.5)
        t = torch.from_numpy(vol).unsqueeze(0).unsqueeze(0)
        t = F.interpolate(t, size=self.target_size, mode="trilinear", align_corners=False)
        return t.squeeze(0)

    def __len__(self) -> int:
        return len(self._virtual_to_base)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        bi = self._virtual_to_base[idx]
        case_id = self._case_ids[bi]
        volume = self._load_volume(case_id)

        raw = self._label_table.get(case_id, np.full(len(self.disease_names), np.nan, dtype=np.float32))
        label_mask = torch.from_numpy(~np.isnan(raw))
        labels_clean = np.where(np.isnan(raw), 0.0, raw).astype(np.float32)
        label_t = torch.from_numpy(labels_clean)

        sample: dict[str, Any] = {
            "data": volume,
            "label": label_t,
            "label_mask": label_mask,
            "case_id": case_id,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return _detach_clone_tensors_for_collate(sample)

    @property
    def num_classes(self) -> int:
        return len(self.disease_names)

    @property
    def case_ids(self) -> list[str]:
        return list(self._case_ids)


class AMOSSegDataset(AMOSMultiLabelDataset):
    """AMOS multi-label + per-disease auxiliary segmentation (downsampled masks)."""

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        use_fg_mask: bool = False,
        disease_names: list[str] | None = None,
        disease_filter: str | None = None,
        seg_target_size: tuple[int, int, int] = (24, 24, 24),
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
        oversample_minority_class: bool = False,
    ) -> None:
        super().__init__(
            data_root=data_root,
            split=split,
            target_size=target_size,
            use_fg_mask=use_fg_mask,
            disease_names=disease_names,
            disease_filter=disease_filter,
            text_description=text_description,
            transform=transform,
            oversample_minority_class=oversample_minority_class,
        )
        self.seg_target_size = seg_target_size
        self._fg_masks_base = Path(data_root) / "fg_masks"
        self._seg_index: dict[str, set[str]] = {}
        for disease in self.disease_names:
            sub = self._fg_masks_base / disease
            self._seg_index[disease] = set() if not sub.is_dir() else {p.name for p in sub.glob("*.nii.gz")}

    def _load_seg_mask(self, disease: str, case_id: str) -> torch.Tensor | None:
        try:
            import nibabel as nib  # noqa: WPS433
        except ImportError:
            return None
        mp = self._fg_masks_base / disease / case_id
        if not mp.exists():
            return None
        try:
            arr = nib.load(str(mp)).get_fdata(dtype=np.float32)
        except Exception as exc:
            logger.warning("Seg mask load failed %s: %s", mp, exc)
            return None
        t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float()
        t = F.interpolate(t, size=self.seg_target_size, mode="trilinear", align_corners=False)
        return (t > 0.5).float().squeeze(0)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = super().__getitem__(idx)
        case_id = sample["case_id"]
        n = len(self.disease_names)
        ds, hs, ws = self.seg_target_size
        seg_targets = torch.zeros(n, ds, hs, ws, dtype=torch.float32)
        seg_m = torch.zeros(n, dtype=torch.bool)
        for di, disease in enumerate(self.disease_names):
            if case_id not in self._seg_index.get(disease, set()):
                continue
            mt = self._load_seg_mask(disease, case_id)
            if mt is not None:
                seg_targets[di] = mt[0]
                seg_m[di] = True
        sample["seg_targets"] = seg_targets
        sample["seg_mask"] = seg_m
        return _detach_clone_tensors_for_collate(sample)


# ----------------------------------------------------------------------
# External multilabel CLS (RSNA fracture / trauma)
# ----------------------------------------------------------------------

RSNA2022_LABEL_NAMES: list[str] = [
    "patient_overall",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "C7",
]


class RSNA2022MultiLabelDataset(CTFMDataset):
    """RSNA 2022 cervical-spine fracture CLS (``rsna2022_multilabel``).

    On disk (from ``preprocess_rsna_nifti``)::

        <data_root>/images/<StudyInstanceUID>.nii.gz
        <data_root>/labels.csv

    Split manifest: ``labels.csv`` (override with ``labels_csv``). Stored
    ``split`` values are ``train`` / ``val_train`` / ``val_holdout``. Config
    ``val``→``val_train``, ``test``→``val_holdout`` via
    :func:`resolve_table_split`.

    Columns::

        StudyInstanceUID, patient_overall, C1, C2, C3, C4, C5, C6, C7, split

    IDs are study UIDs (no ``.nii.gz`` suffix). Labels are binary.

    Volumes: float32, ``(H,W,D)→(D,H,W)``, then resize / spacing path.
    Returns ``data`` ``(1,D,H,W)`` HU. ``target`` set → length-1 label vec;
    else full ``label_names``.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        target: str | None = None,
        label_names: list[str] | None = None,
        id_col: str = "StudyInstanceUID",
        images_subdir: str = "images",
        labels_csv: str = "labels.csv",
        oversample_minority_class: bool = False,
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.split = split
        self.target_size = tuple(target_size)
        self.keep_native_depth = bool(keep_native_depth)
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.orientation = "".join(validate_axcodes(orientation)) if orientation is not None else None
        self.crop_mode = str(crop_mode).lower().strip()
        if self.keep_native_depth and self.target_spacing is not None:
            raise ValueError("keep_native_depth and target_spacing are mutually exclusive.")
        self.label_names = list(label_names) if label_names is not None else list(RSNA2022_LABEL_NAMES)
        self.target = target
        self.id_col = id_col
        self.oversample_minority_class = bool(oversample_minority_class)
        if self.target is not None and self.target not in self.label_names:
            raise ValueError(f"RSNA target={self.target!r} not in label_names={self.label_names}")
        self.task_index = 0
        self.task_name = self.target if self.target is not None else "rsna2022_cspine"
        self.dataset_name = "rsna2022"
        root = Path(data_root)
        self._images_dir = root / images_subdir
        labels_path = root / labels_csv
        if not labels_path.is_file():
            raise FileNotFoundError(f"RSNA labels CSV not found: {labels_path}")

        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise ImportError("pandas is required for RSNA2022MultiLabelDataset.") from e

        df = pd.read_csv(labels_path)
        if "split" not in df.columns:
            raise ValueError(f"{labels_path} missing 'split' column (run preprocess_rsna_nifti).")
        available = set(df["split"].astype(str))
        want = resolve_table_split(split, available)
        df = df[df["split"].astype(str) == want].copy()
        self._case_ids: list[str] = []
        self._label_table: dict[str, np.ndarray] = {}
        n_missing, first_missing = 0, None
        for _, row in df.iterrows():
            cid = str(row[self.id_col])
            nii = self._images_dir / f"{cid}.nii.gz"
            if not nii.is_file():
                n_missing += 1
                first_missing = first_missing or str(nii)
                continue
            vec = np.asarray([float(row[c]) for c in self.label_names], dtype=np.float32)
            self._case_ids.append(cid)
            self._label_table[cid] = vec
        _check_missing_volumes(self.dataset_name, self.split, n_missing, len(df), first_missing)

        if self.target is not None and self.oversample_minority_class and self.split == "train":
            ti = self.label_names.index(self.target)
            base_labels = [int(self._label_table[cid][ti] > 0.5) for cid in self._case_ids]
            virtual = build_balanced_oversample_indices_from_labels(base_labels)
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                virtual, lambda i: self._case_ids[i]
            )
            self._row_index = virtual
        else:
            self._row_index = list(range(len(self._case_ids)))
            self._data = [(cid, 0, i) for i, cid in enumerate(self._case_ids)]
            self._volume_indices = OrderedDict((cid, (i, i + 1)) for i, cid in enumerate(self._case_ids))

        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)
        logger.info(
            "RSNA2022MultiLabelDataset [%s target=%s]: %d cases (%d slots), %d labels.",
            split,
            self.target,
            len(self._case_ids),
            len(self._row_index),
            len(self.label_names),
        )

    def _load_volume(self, case_id: str) -> torch.Tensor:
        path = self._images_dir / f"{case_id}.nii.gz"
        if self.target_spacing is not None:
            return load_spacing_resampled_nifti_volume(
                path,
                target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                target_size_dhw=self.target_size,  # type: ignore[arg-type]
                error_prefix=f"[rsna2022:{self.split}] case_id={case_id} ",
                transpose_hwd_to_dhw=True,
                orientation=self.orientation,
                crop_mode=self.crop_mode,
            )
        try:
            import nibabel as nib
        except ImportError as e:  # pragma: no cover
            raise ImportError("nibabel is required.") from e
        vol, _ = read_nifti_dhw(path, self.orientation)  # (D, H, W)
        t = torch.from_numpy(vol).unsqueeze(0)
        return _resize_volume_1dhw(t, self.target_size, keep_native_depth=self.keep_native_depth)

    def __len__(self) -> int:
        return len(self._row_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        case_id = self._case_ids[self._row_index[idx]]
        volume = self._load_volume(case_id)
        full = self._label_table[case_id]
        if self.target is not None:
            ti = self.label_names.index(self.target)
            y = int(full[ti] > 0.5)
            label_vec = torch.tensor([float(y)], dtype=torch.float32)
            label_mask = torch.ones(1, dtype=torch.bool)
            label_scalar = torch.tensor(y, dtype=torch.int64)
            task_name = self.target
        else:
            label_vec = torch.from_numpy(full.copy())
            label_mask = torch.ones(len(self.label_names), dtype=torch.bool)
            label_scalar = label_vec
            task_name = "rsna2022_cspine"
        sample: dict[str, Any] = {
            "data": volume,
            # No organ masks for this cohort: emit an empty (0, D, H, W) tensor instead
            # of 15 all-False planes (which cost ~15x the volume in host RAM per sample).
            "fg_mask": torch.zeros((0, *volume.shape[-3:]), dtype=torch.bool),
            "label": label_scalar,
            "label_vec": label_vec,
            "label_mask": label_mask,
            "task_index": torch.tensor(self.task_index, dtype=torch.int64),
            "case_id": case_id,
            "dataset_name": self.dataset_name,
            "task_name": task_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return _detach_clone_tensors_for_collate(sample)

    @property
    def num_classes(self) -> int:
        return 1 if self.target is not None else len(self.label_names)


# Organ injury binaries used for CLS. Bowel / extravasation are omitted: the
# challenge notes these are unreliable without longitudinal follow-up, so we
# do not train or evaluate volume-level classifiers for them (paper §C.4).
RSNA2023_LABEL_NAMES: list[str] = [
    "any_injury",
    "kidney_injury",
    "liver_injury",
    "spleen_injury",
]


class RSNA2023MultiLabelDataset(CTFMDataset):
    """RSNA 2023 abdominal trauma CLS (``rsna2023_multilabel``).

    On disk (from ``preprocess_rsna2023_labels``)::

        <data_root>/niftis/<patient_id>/<series_id>/ct_scan.nii.gz
        <data_root>/labels.csv

    Split manifest: ``labels.csv`` (override with ``labels_csv``). Stored
    ``split`` values are ``train`` / ``val_train`` / ``val_holdout``. Config
    ``val``→``val_train``, ``test``→``val_holdout`` via
    :func:`resolve_table_split`. CSV may also contain unused columns
    (``bowel_injury``, ``extravasation_injury``, …); only ``label_names``
    are read.

    Columns used::

        patient_id, series_id, any_injury, kidney_injury, liver_injury,
        spleen_injury, split

    Case key is ``"{patient_id}/{series_id}"``. Bowel / extravasation are
    omitted from training labels (unreliable without follow-up).

    Volume: float32 HU, ``(H,W,D)→(D,H,W)``, then resize / spacing path.
    Returns ``data`` ``(1,D,H,W)``. ``target`` set → length-1 label vec;
    else full ``label_names``.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        target: str | None = None,
        label_names: list[str] | None = None,
        niftis_subdir: str = "niftis",
        labels_csv: str = "labels.csv",
        oversample_minority_class: bool = False,
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.split = split
        self.target_size = tuple(target_size)
        self.keep_native_depth = bool(keep_native_depth)
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.orientation = "".join(validate_axcodes(orientation)) if orientation is not None else None
        self.crop_mode = str(crop_mode).lower().strip()
        if self.keep_native_depth and self.target_spacing is not None:
            raise ValueError("keep_native_depth and target_spacing are mutually exclusive.")
        self.label_names = list(label_names) if label_names is not None else list(RSNA2023_LABEL_NAMES)
        self.target = target
        self.oversample_minority_class = bool(oversample_minority_class)
        if self.target is not None and self.target not in self.label_names:
            raise ValueError(f"RSNA2023 target={self.target!r} not in label_names={self.label_names}")
        self.task_index = 0
        self.task_name = self.target if self.target is not None else "rsna2023_trauma"
        self.dataset_name = "rsna2023"
        root = Path(data_root)
        self._niftis_dir = root / niftis_subdir
        labels_path = root / labels_csv
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"RSNA2023 labels CSV not found: {labels_path} "
                "(run: python -m ctfm.benchmarks.preprocess_rsna2023_labels --data-root ...)"
            )

        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise ImportError("pandas is required for RSNA2023MultiLabelDataset.") from e

        df = pd.read_csv(labels_path)
        if "split" not in df.columns:
            raise ValueError(f"{labels_path} missing 'split' column.")
        for col in ("patient_id", "series_id"):
            if col not in df.columns:
                raise ValueError(f"{labels_path} missing '{col}' column.")
        available = set(df["split"].astype(str))
        want = resolve_table_split(split, available)
        df = df[df["split"].astype(str) == want].copy()
        self._case_ids: list[str] = []
        self._nii_paths: dict[str, Path] = {}
        self._label_table: dict[str, np.ndarray] = {}
        n_missing, first_missing = 0, None
        for _, row in df.iterrows():
            pid = str(row["patient_id"])
            sid = str(row["series_id"])
            case_id = f"{pid}/{sid}"
            nii = self._niftis_dir / pid / sid / "ct_scan.nii.gz"
            if not nii.is_file():
                n_missing += 1
                first_missing = first_missing or str(nii)
                continue
            vec = np.asarray([float(row[c]) for c in self.label_names], dtype=np.float32)
            self._case_ids.append(case_id)
            self._nii_paths[case_id] = nii
            self._label_table[case_id] = vec
        _check_missing_volumes(self.dataset_name, self.split, n_missing, len(df), first_missing)

        if self.target is not None and self.oversample_minority_class and self.split == "train":
            ti = self.label_names.index(self.target)
            base_labels = [int(self._label_table[cid][ti] > 0.5) for cid in self._case_ids]
            virtual = build_balanced_oversample_indices_from_labels(base_labels)
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                virtual, lambda i: self._case_ids[i]
            )
            self._row_index = virtual
        else:
            self._row_index = list(range(len(self._case_ids)))
            self._data = [(cid, 0, i) for i, cid in enumerate(self._case_ids)]
            self._volume_indices = OrderedDict((cid, (i, i + 1)) for i, cid in enumerate(self._case_ids))

        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)
        logger.info(
            "RSNA2023MultiLabelDataset [%s target=%s]: %d cases (%d slots), %d labels.",
            split,
            self.target,
            len(self._case_ids),
            len(self._row_index),
            len(self.label_names),
        )

    def _load_volume(self, case_id: str) -> torch.Tensor:
        try:
            import nibabel as nib
        except ImportError as e:  # pragma: no cover
            raise ImportError("nibabel is required.") from e
        path = self._nii_paths[case_id]
        if self.target_spacing is not None:
            return load_spacing_resampled_nifti_volume(
                path,
                target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                target_size_dhw=self.target_size,  # type: ignore[arg-type]
                error_prefix=f"[rsna2023:{self.split}] case_id={case_id} ",
                transpose_hwd_to_dhw=True,
                orientation=self.orientation,
                crop_mode=self.crop_mode,
            )
        vol, _ = read_nifti_dhw(path, self.orientation)  # (D, H, W)
        t = torch.from_numpy(vol).unsqueeze(0)
        return _resize_volume_1dhw(t, self.target_size, keep_native_depth=self.keep_native_depth)

    def __len__(self) -> int:
        return len(self._row_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        case_id = self._case_ids[self._row_index[idx]]
        volume = self._load_volume(case_id)
        full = self._label_table[case_id]
        if self.target is not None:
            ti = self.label_names.index(self.target)
            y = int(full[ti] > 0.5)
            label_vec = torch.tensor([float(y)], dtype=torch.float32)
            label_mask = torch.ones(1, dtype=torch.bool)
            label_scalar = torch.tensor(y, dtype=torch.int64)
            task_name = self.target
        else:
            label_vec = torch.from_numpy(full.copy())
            label_mask = torch.ones(len(self.label_names), dtype=torch.bool)
            label_scalar = label_vec
            task_name = "rsna2023_trauma"
        sample: dict[str, Any] = {
            "data": volume,
            # No organ masks for this cohort: emit an empty (0, D, H, W) tensor instead
            # of 15 all-False planes (which cost ~15x the volume in host RAM per sample).
            "fg_mask": torch.zeros((0, *volume.shape[-3:]), dtype=torch.bool),
            "label": label_scalar,
            "label_vec": label_vec,
            "label_mask": label_mask,
            "task_index": torch.tensor(self.task_index, dtype=torch.int64),
            "case_id": case_id,
            "dataset_name": self.dataset_name,
            "task_name": task_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return _detach_clone_tensors_for_collate(sample)

    @property
    def num_classes(self) -> int:
        return 1 if self.target is not None else len(self.label_names)


FDG_AUTOPET_LABEL_NAMES: list[str] = ["NEGATIVE", "MELANOMA", "LUNG_CANCER", "LYMPHOMA"]


class FDGAutoPETClassificationDataset(CTFMDataset):
    """AutoPET FDG diagnosis CLS (``fdg_autopet_cls``).

    On disk::

        <data_root>/cls_labels.csv
        # ct_path column → absolute path to 3D CT NIfTI (usually CTres.nii.gz)

    Split manifest: ``cls_labels.csv`` (override with ``labels_csv``). Stored
    ``split`` values are ``train`` / ``val_train`` / ``val_holdout``. Config
    ``val``→``val_train``, ``test``→``val_holdout`` via
    :func:`resolve_table_split`.

    Columns::

        case_id, study_dir, ct_path, diagnosis,
        NEGATIVE, MELANOMA, LUNG_CANCER, LYMPHOMA, split

    ``ct_path`` is what gets loaded (``modality`` is bookkeeping only).
    Diagnosis columns are binary.

    Volume: float32, ``(X,Y,Z)→(D,H,W)``, then resize / spacing path.
    Returns ``data`` ``(1,D,H,W)`` HU. ``target`` (e.g. ``LUNG_CANCER``) →
    length-1 label; else full 4-way vec.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (96, 96, 96),
        target: str | None = None,
        label_names: list[str] | None = None,
        labels_csv: str = "cls_labels.csv",
        modality: Literal["CTres", "CT"] = "CTres",
        oversample_minority_class: bool = False,
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.split = split
        self.target_size = tuple(target_size)
        self.keep_native_depth = bool(keep_native_depth)
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.orientation = "".join(validate_axcodes(orientation)) if orientation is not None else None
        self.crop_mode = str(crop_mode).lower().strip()
        if self.keep_native_depth and self.target_spacing is not None:
            raise ValueError("keep_native_depth and target_spacing are mutually exclusive.")
        self.label_names = list(label_names) if label_names is not None else list(FDG_AUTOPET_LABEL_NAMES)
        self.target = target
        self.modality = modality
        self.oversample_minority_class = bool(oversample_minority_class)
        if self.target is not None and self.target not in self.label_names:
            raise ValueError(f"FDG target={self.target!r} not in label_names={self.label_names}")
        # Per-task jobs always write the active binary into slot 0 of the 17-wide vector.
        self.task_index = 0
        self.task_name = self.target if self.target is not None else "fdg_diagnosis"
        self.dataset_name = "fdg_autopet"
        root = Path(data_root)
        labels_path = root / labels_csv
        if not labels_path.is_file():
            raise FileNotFoundError(f"FDG labels not found: {labels_path}")
        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise ImportError("pandas is required.") from e
        df = pd.read_csv(labels_path)
        available = set(df["split"].astype(str))
        want = resolve_table_split(split, available)
        df = df[df["split"].astype(str) == want].copy()
        self._rows: list[dict[str, Any]] = []
        n_missing, first_missing = 0, None
        for _, row in df.iterrows():
            ct = Path(str(row["ct_path"]))
            if not ct.is_file():
                n_missing += 1
                first_missing = first_missing or str(ct)
                continue
            vec = np.asarray([float(row[c]) for c in self.label_names], dtype=np.float32)
            self._rows.append({"case_id": str(row["case_id"]), "ct_path": ct, "label": vec})
        _check_missing_volumes("fdg_autopet", self.split, n_missing, len(df), first_missing)

        if self.target is not None and self.oversample_minority_class and self.split == "train":
            ti = self.label_names.index(self.target)
            base_labels = [int(r["label"][ti] > 0.5) for r in self._rows]
            virtual = build_balanced_oversample_indices_from_labels(base_labels)
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                virtual, lambda i: str(self._rows[i]["case_id"])
            )
            self._row_index = virtual  # map dataset idx -> row
        else:
            self._row_index = list(range(len(self._rows)))
            self._data = [(r["case_id"], 0, i) for i, r in enumerate(self._rows)]
            self._volume_indices = OrderedDict(
                (f"{r['case_id']}#{i}", (i, i + 1)) for i, r in enumerate(self._rows)
            )

        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)
        logger.info(
            "FDGAutoPETClassificationDataset [%s target=%s]: %d rows (%d dataset slots).",
            split,
            self.target,
            len(self._rows),
            len(self._row_index),
        )

    def _load_volume(self, path: Path) -> torch.Tensor:
        if self.target_spacing is not None:
            return load_spacing_resampled_nifti_volume(
                path,
                target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                target_size_dhw=self.target_size,  # type: ignore[arg-type]
                error_prefix=f"[fdg:{self.split}] ",
                transpose_hwd_to_dhw=True,
                orientation=self.orientation,
                crop_mode=self.crop_mode,
            )
        try:
            import nibabel as nib
        except ImportError as e:  # pragma: no cover
            raise ImportError("nibabel is required.") from e
        vol, _ = read_nifti_dhw(path, self.orientation)  # (D, H, W)
        t = torch.from_numpy(vol).unsqueeze(0)
        return _resize_volume_1dhw(t, self.target_size, keep_native_depth=self.keep_native_depth)

    def __len__(self) -> int:
        return len(self._row_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self._rows[self._row_index[idx]]
        volume = self._load_volume(row["ct_path"])
        full = row["label"]
        if self.target is not None:
            ti = self.label_names.index(self.target)
            y = int(full[ti] > 0.5)
            label_vec = torch.tensor([float(y)], dtype=torch.float32)
            label_mask = torch.ones(1, dtype=torch.bool)
            label_scalar = torch.tensor(y, dtype=torch.int64)
            task_name = self.target
        else:
            label_vec = torch.from_numpy(full.copy())
            label_mask = torch.ones(len(self.label_names), dtype=torch.bool)
            label_scalar = label_vec
            task_name = "fdg_diagnosis"
        sample: dict[str, Any] = {
            "data": volume,
            # No organ masks for this cohort: emit an empty (0, D, H, W) tensor instead
            # of 15 all-False planes (which cost ~15x the volume in host RAM per sample).
            "fg_mask": torch.zeros((0, *volume.shape[-3:]), dtype=torch.bool),
            "label": label_scalar,
            "label_vec": label_vec,
            "label_mask": label_mask,
            "task_index": torch.tensor(self.task_index, dtype=torch.int64),
            "case_id": row["case_id"],
            "dataset_name": self.dataset_name,
            "task_name": task_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return _detach_clone_tensors_for_collate(sample)

    @property
    def num_classes(self) -> int:
        return 1 if self.target is not None else len(self.label_names)


RSNA2019_ICH_LABEL_NAMES: list[str] = [
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]


class RSNA2019ICHMultiLabelDataset(CTFMDataset):
    """RSNA 2019 ICH CLS (``rsna2019_ich``).

    Split manifests under ``data_root`` (set via ``labels_csv``):

    * ``patient_table.csv`` — full table, one row per series with its
      ``file_path``, labels and ``split`` (``train``/``val``/``test``)
    * ``patient_table_stratified_5k.csv`` — used in the paper; 5000 stratified
      train rows, **full** val/test kept. Built by
      ``experiments/data_prep/build_ich_stratified_table.py`` from
      ``patient_table.csv``.

    Config ``split`` matches the CSV values directly (no aliasing).

    Required columns::

        case_id, file_path, split,
        any, epidural, intraparenchymal, intraventricular,
        subarachnoid, subdural

    ``file_path`` (alias ``nifti_path``) → absolute 3D head-CT NIfTI.
    Optional: ``patient_id``, ``study_uid``, ``series_uid``, ``n_slices``.
    Labels are binary. Missing files skipped when ``require_file_exists``.

    Volume: float32, ``(H,W,D)→(D,H,W)``. Pillar-0: spacing
    ``(0.5, 0.5, 1.25)`` mm → crop/pad ``(128, 256, 256)``. TAP-CT:
    ``keep_native_depth``, in-plane ``224×224``. Returns ``data``
    ``(1,D,H,W)``. ``target`` set → length-1 label; else all 6 ICH labels.
    """

    validate_on_init: bool = False

    def __init__(
        self,
        data_root: str,
        split: Literal["train", "val", "test", "val_train", "val_holdout"] = "train",
        target_size: tuple[int, int, int] = (128, 256, 256),
        target: str | None = None,
        label_names: list[str] | None = None,
        labels_csv: str = "patient_table.csv",
        require_file_exists: bool = True,
        oversample_minority_class: bool = False,
        keep_native_depth: bool = False,
        target_spacing: tuple[float, float, float] | None = None,
        orientation: str | None = None,
        crop_mode: str = "center",
        text_description: str | None = None,
        transform: CTFMTransform | list[CTFMTransform] | None = None,
    ) -> None:
        super().__init__(
            data_root=data_root,
            requires_data_root=True,
            text_description=text_description,
            transform=transform,
        )
        self.split = split
        self.target_size = tuple(target_size)
        self.keep_native_depth = bool(keep_native_depth)
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.orientation = "".join(validate_axcodes(orientation)) if orientation is not None else None
        self.crop_mode = str(crop_mode).lower().strip()
        if self.keep_native_depth and self.target_spacing is not None:
            raise ValueError("RSNA2019 ICH: keep_native_depth and target_spacing are mutually exclusive.")
        self.label_names = list(label_names) if label_names is not None else list(RSNA2019_ICH_LABEL_NAMES)
        self.target = target
        self.require_file_exists = bool(require_file_exists)
        self.oversample_minority_class = bool(oversample_minority_class)
        if self.target is not None and self.target not in self.label_names:
            raise ValueError(f"RSNA2019 ICH target={self.target!r} not in label_names={self.label_names}")
        self.task_index = 0
        self.task_name = self.target if self.target is not None else "rsna2019_ich"
        self.dataset_name = "rsna2019_ich"

        try:
            import pandas as pd
        except ImportError as e:  # pragma: no cover
            raise ImportError("pandas is required for RSNA2019ICHMultiLabelDataset.") from e

        labels_path = Path(data_root) / labels_csv
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"RSNA2019 ICH labels CSV not found: {labels_path} "
                "(run pillar0/rsna2019_ich/scripts/build_cls_tables.py)"
            )
        df = pd.read_csv(labels_path)
        if "split" not in df.columns:
            raise ValueError(f"{labels_path} missing 'split' column.")
        available = set(df["split"].astype(str))
        want = resolve_table_split(split, available)
        df = df[df["split"].astype(str) == want].copy()

        path_col = "file_path" if "file_path" in df.columns else ("nifti_path" if "nifti_path" in df.columns else None)
        if path_col is None:
            raise ValueError(f"{labels_path} missing file_path/nifti_path column.")
        for c in self.label_names:
            if c not in df.columns:
                raise ValueError(f"{labels_path} missing label column '{c}'.")

        self._case_ids: list[str] = []
        self._nii_paths: dict[str, Path] = {}
        self._label_table: dict[str, np.ndarray] = {}
        n_missing, first_missing = 0, None
        for _, row in df.iterrows():
            case_id = str(row["case_id"]) if "case_id" in df.columns else (
                f"{row.get('study_uid', '')}/{row.get('series_uid', row.get('series_id', ''))}"
            )
            nii = Path(str(row[path_col]))
            if self.require_file_exists and not nii.is_file():
                n_missing += 1
                first_missing = first_missing or str(nii)
                continue
            vec = np.asarray([float(row[c]) for c in self.label_names], dtype=np.float32)
            self._case_ids.append(case_id)
            self._nii_paths[case_id] = nii
            self._label_table[case_id] = vec
        _check_missing_volumes(self.dataset_name, self.split, n_missing, len(df), first_missing)

        if self.target is not None and self.oversample_minority_class and self.split == "train":
            ti = self.label_names.index(self.target)
            base_labels = [int(self._label_table[cid][ti] > 0.5) for cid in self._case_ids]
            virtual = build_balanced_oversample_indices_from_labels(base_labels)
            self._data, self._volume_indices = _virtual_slot_data_and_volume_indices(
                virtual, lambda i: self._case_ids[i]
            )
            self._row_index = virtual
        else:
            self._row_index = list(range(len(self._case_ids)))
            self._data = [(cid, 0, i) for i, cid in enumerate(self._case_ids)]
            self._volume_indices = OrderedDict((cid, (i, i + 1)) for i, cid in enumerate(self._case_ids))

        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform:
            self.attach_dim_to_transforms(dim=self.dim)
        logger.info(
            "RSNA2019ICHMultiLabelDataset [%s target=%s]: %d cases (%d slots), %d labels, size=%s.",
            split,
            self.target,
            len(self._case_ids),
            len(self._row_index),
            len(self.label_names),
            self.target_size,
        )

    def _load_volume(self, case_id: str) -> torch.Tensor:
        path = self._nii_paths[case_id]
        # Pillar0-HeadCT: spacing-aware resample + crop/pad (RAVE brain CT).
        if self.target_spacing is not None:
            return load_spacing_resampled_nifti_volume(
                path,
                target_spacing_xyz=self.target_spacing,  # type: ignore[arg-type]
                target_size_dhw=self.target_size,  # type: ignore[arg-type]
                error_prefix=f"[rsna2019_ich:{self.split}] case_id={case_id} ",
                transpose_hwd_to_dhw=True,
                orientation=self.orientation,
                crop_mode=self.crop_mode,
            )
        try:
            import nibabel as nib
        except ImportError as e:  # pragma: no cover
            raise ImportError("nibabel is required.") from e
        vol, _ = read_nifti_dhw(path, self.orientation)  # (D, H, W)
        t = torch.from_numpy(vol).unsqueeze(0)
        return _resize_volume_1dhw(t, self.target_size, keep_native_depth=self.keep_native_depth)

    def __len__(self) -> int:
        return len(self._row_index)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        case_id = self._case_ids[self._row_index[idx]]
        volume = self._load_volume(case_id)
        full = self._label_table[case_id]
        if self.target is not None:
            ti = self.label_names.index(self.target)
            y = int(full[ti] > 0.5)
            label_vec = torch.tensor([float(y)], dtype=torch.float32)
            label_mask = torch.ones(1, dtype=torch.bool)
            label_scalar = torch.tensor(y, dtype=torch.int64)
            task_name = self.target
        else:
            label_vec = torch.from_numpy(full.copy())
            label_mask = torch.ones(len(self.label_names), dtype=torch.bool)
            label_scalar = label_vec
            task_name = "rsna2019_ich"
        sample: dict[str, Any] = {
            "data": volume,
            # No organ masks for this cohort: emit an empty (0, D, H, W) tensor instead
            # of 15 all-False planes (which cost ~15x the volume in host RAM per sample).
            "fg_mask": torch.zeros((0, *volume.shape[-3:]), dtype=torch.bool),
            "label": label_scalar,
            "label_vec": label_vec,
            "label_mask": label_mask,
            "task_index": torch.tensor(self.task_index, dtype=torch.int64),
            "case_id": case_id,
            "dataset_name": self.dataset_name,
            "task_name": task_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return _detach_clone_tensors_for_collate(sample)

    @property
    def num_classes(self) -> int:
        return 1 if self.target is not None else len(self.label_names)


__all__ = [
    "AMOS_DISEASE_NAMES",
    "AMOSClassificationDataset",
    "AMOSMultiLabelDataset",
    "AMOSSegDataset",
    "CANONICAL_TASKS",
    "COVIDCTClassificationDataset",
    "CTBinaryClassificationDataset",
    "FDG_AUTOPET_LABEL_NAMES",
    "FDGAutoPETClassificationDataset",
    "LUNA25ClassificationDataset",
    "NUM_TASKS",
    "PyramidStrategy",
    "RSNA2019_ICH_LABEL_NAMES",
    "RSNA2019ICHMultiLabelDataset",
    "RSNA2022_LABEL_NAMES",
    "RSNA2022MultiLabelDataset",
    "RSNA2023_LABEL_NAMES",
    "RSNA2023MultiLabelDataset",
    "SPECTRE_ROI_BACKBONE_TASK_INDICES",
    "build_pyramid_fov",
    "task_index_for",
]
