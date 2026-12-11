"""Manifest-driven 3-D CT segmentation dataset for the foundation-model probe suite.

One row per case (``case_id,image,label,split``; paths relative to ``data_root``).
Volumes are reoriented to ``orientation`` and brought onto the backbone's working
grid either by physical resampling (``target_spacing``, x/y/z mm) or by the TAP-CT
pipeline (``inplane_size``: resize H/W, keep native depth). Images use (tri)linear
and labels nearest-neighbour interpolation on the very same grid, so a voxel of
``seg_target`` always covers the same anatomy as the voxel of ``data``.

Training (``patch_size`` set) draws one random crop per ``__getitem__``: with
probability ``fg_prob`` the crop is centred on a random foreground voxel (union of
all channels), otherwise uniformly. Evaluation (``patch_size=None``) returns the
whole volume; the model slides its own windows over it.

Sample contract (what the model, loss and metric bind to)::

    data        (1, D, H, W) float32  intensities as stored (HU)
    seg_target  (C, D, H, W) float32  one binary channel per entry of ``channels``
    seg_mask    (C,)         bool     channel has a label for this case (always True here)
    case_id     str
    dataset_name str

``cache_dir`` stores the resampled ``(image int16, label uint8)`` per case so the
expensive SimpleITK resample runs once per geometry.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from ctfm.data.datasets.base import CTFMDataset
from ctfm.data.datasets.ct_classification import _resize_volume_1dhw, _spacing_resample_nifti_array
from ctfm.data.datasets.nifti_io import read_nifti_dhw
from ctfm.data.transforms.base import CTFMTransform
from ctfm.data.transforms.dim import DimSpec

logger = logging.getLogger(__name__)

_SPLITS = ("train", "val", "test")


def _read_manifest(path: Path, split: str) -> list[tuple[str, str, str]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    required = {"case_id", "image", "label", "split"}
    if not rows or not required <= set(rows[0]):
        raise ValueError(f"{path}: expected columns {sorted(required)}")
    out = [(r["case_id"], r["image"], r["label"]) for r in rows if r["split"] == split]
    ids = [r[0] for r in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate case_id in split {split!r}")
    return out


def _cache_tmp_path(path: Path) -> Path:
    """Per-writer temp name. Never derived from NumPy's RNG: forked DataLoader workers and
    identically seeded jobs reproduce the same random stream, so two writers of one case
    collided on the same temp file and the second ``replace`` raised FileNotFoundError."""
    return path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npz")


class CTSegmentationDataset(CTFMDataset):
    """See module docstring."""

    def __init__(
        self,
        data_root: str,
        manifest: str,
        split: str,
        channels: list[str],
        class_values: dict[str, list[int]],
        orientation: str | None = None,
        target_spacing: tuple[float, float, float] | None = None,
        inplane_size: int | None = None,
        patch_size: tuple[int, int, int] | None = None,
        fg_prob: float = 0.67,
        min_size: tuple[int, int, int] | None = None,
        cache_dir: str | None = None,
        dataset_name: str = "ct_segmentation",
        max_cases: int | None = None,
        target_format: str = "onehot",
        text_description: str | None = None,
        transform: Callable | CTFMTransform | list[CTFMTransform] | None = None,
    ) -> None:
        super().__init__(data_root=data_root, requires_data_root=True, text_description=text_description, transform=transform)
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}, got {split!r}")
        if (target_spacing is None) == (inplane_size is None):
            raise ValueError("Set exactly one of target_spacing (x, y, z mm) or inplane_size (TAP-CT pipeline).")
        if not channels:
            raise ValueError("channels must be a non-empty list")
        missing = [c for c in channels if c not in class_values]
        if missing:
            raise ValueError(f"class_values lacks entries for channels {missing}")
        if not 0.0 <= float(fg_prob) <= 1.0:
            raise ValueError(f"fg_prob must be in [0, 1], got {fg_prob}")
        if target_format not in ("onehot", "labelmap"):
            raise ValueError(f"target_format must be 'onehot' or 'labelmap', got {target_format!r}")
        self.target_format = target_format

        self.root = Path(data_root)
        self.manifest_path = Path(manifest)
        self.split = split
        self.channels = list(channels)
        self.class_values = {c: [int(v) for v in class_values[c]] for c in self.channels}
        self.orientation = orientation
        self.target_spacing = tuple(float(x) for x in target_spacing) if target_spacing is not None else None
        self.inplane_size = int(inplane_size) if inplane_size is not None else None
        self.patch_size = tuple(int(x) for x in patch_size) if patch_size is not None else None
        self.fg_prob = float(fg_prob)
        self.min_size = tuple(int(x) for x in min_size) if min_size is not None else None
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.dataset_name = str(dataset_name)

        # (C, D, H, W) samples: the spatial transforms need this to find the axes.
        self.dim = DimSpec(spatial_ndims=3, has_channels=True, has_temporal=False)
        if self.transform is not None:
            self.attach_dim_to_transforms(dim=self.dim)

        # Foreground for crop sampling = union of the label values this run segments (a per-task
        # cyst run must centre on cysts, not on every labelled voxel of the map).
        self._fg_values = np.array(sorted({v for c in self.channels for v in self.class_values[c]}), dtype=np.int64)
        self._entries = _read_manifest(self.manifest_path, split)
        if max_cases is not None:
            if int(max_cases) < 1:
                raise ValueError("max_cases must be >= 1")
            self._entries = self._entries[: int(max_cases)]  # smoke / debugging only
        if not self._entries:
            raise ValueError(f"{self.manifest_path}: no rows with split={split!r}")
        self._case_ids = [cid for cid, _, _ in self._entries]
        self._data = [(cid, 0, i) for i, cid in enumerate(self._case_ids)]
        # One "file" per case so the inferencer averages metrics per case.
        self._volume_indices = OrderedDict((cid, (i, i + 1)) for i, cid in enumerate(self._case_ids))

    # ------------------------------------------------------------------ geometry
    @property
    def geometry_key(self) -> str:
        """Short tag of (orientation, grid) used to namespace the cache."""
        orient = self.orientation or "native"
        if self.target_spacing is not None:
            grid = "sp" + "x".join(f"{s:g}" for s in self.target_spacing)
        else:
            grid = f"inplane{self.inplane_size}"
        return f"{orient}_{grid}"

    def _load_raw(self, image_rel: str, label_rel: str) -> tuple[np.ndarray, np.ndarray]:
        """Image ``(D, H, W)`` float32 and label ``(D, H, W)`` uint8 on the working grid."""
        img_path = self.root / image_rel
        lab_path = self.root / label_rel
        for p in (img_path, lab_path):
            if not p.is_file():
                raise FileNotFoundError(f"{self.dataset_name}: missing {p}")
        if self.target_spacing is not None:
            image = _spacing_resample_nifti_array(
                img_path, target_spacing_xyz=self.target_spacing, interpolator="linear", orientation=self.orientation
            )
            label = _spacing_resample_nifti_array(
                lab_path, target_spacing_xyz=self.target_spacing, interpolator="nearest", orientation=self.orientation
            )
        else:
            assert self.inplane_size is not None
            img_arr, _ = read_nifti_dhw(img_path, self.orientation)
            lab_arr, _ = read_nifti_dhw(lab_path, self.orientation)
            size = (img_arr.shape[0], self.inplane_size, self.inplane_size)
            image = _resize_volume_1dhw(torch.from_numpy(img_arr).unsqueeze(0), size, keep_native_depth=True)[0].numpy()
            label = (
                _resize_volume_1dhw(torch.from_numpy(lab_arr).unsqueeze(0), size, keep_native_depth=True, mode="nearest")[0]
                .numpy()
            )
        if image.shape != label.shape:
            raise ValueError(
                f"{self.dataset_name} {image_rel}: image grid {image.shape} != label grid {label.shape}; "
                "image and label headers disagree"
            )
        # CT intensities are integer HU; rounding makes cached and uncached loads identical.
        image = np.clip(np.rint(image), -32768, 32767)
        return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(np.rint(label), dtype=np.uint8)

    def _cache_path(self, case_id: str) -> Path:
        assert self.cache_dir is not None
        manifest_tag = hashlib.sha1(str(self.manifest_path.resolve()).encode()).hexdigest()[:8]
        return self.cache_dir / self.dataset_name / f"{self.geometry_key}_{manifest_tag}" / f"{case_id}.npz"

    def _load_case(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        case_id, image_rel, label_rel = self._entries[index]
        if self.cache_dir is None:
            return self._load_raw(image_rel, label_rel)
        path = self._cache_path(case_id)
        if path.is_file():
            try:
                with np.load(path) as z:
                    # The cache key is the manifest path, so a manifest rewritten to point at another label file keeps
                    # the key; entries record their label file and are rebuilt when it changed (entries without the
                    # record predate it and are trusted).
                    if "label_src" not in z.files or str(z["label_src"]) == label_rel:
                        return z["image"].astype(np.float32), z["label"]
            except OSError:
                # Jobs sharing the cache over NFS: an entry replaced by another writer while this worker reads it
                # raises "Stale file handle"; rebuild it from the source files instead of failing the run.
                pass
        image, label = self._load_raw(image_rel, label_rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = _cache_tmp_path(path)
        # int16 HU keeps the cache small; the image is already integer-rounded.
        np.savez(tmp, image=image.astype(np.int16), label=label, label_src=np.array(label_rel))
        try:
            tmp.replace(path)
        except FileNotFoundError:
            # Another writer (worker / job sharing the cache) finished first; its file is identical.
            pass
        return image, label

    # ------------------------------------------------------------------ fast training crops
    # A training crop needs only its own voxels plus the choice of a foreground centre. Reading and scanning the whole
    # volume per crop (the generic path below) is what dominates on large datasets whose cache does not fit in memory
    # (TotalSegmentator: 1721 training CTs). The fast path keeps, next to the .npz entry, memory-mappable copies of the
    # image and label and a per-slice histogram of label values, and draws the same centre the generic path would:
    # np.argwhere lists foreground voxels in C order, so the k-th one lies in the slice where the cumulative per-slice
    # count passes k and is the (k - count before)-th foreground voxel of that slice in C order. Random calls and their
    # order are unchanged, so the crops are identical; only the I/O and the scan shrink.
    def _fast_paths(self, case_id: str) -> tuple[Path, Path, Path]:
        base = self._cache_path(case_id).with_suffix("")
        return base.with_suffix(".img.npy"), base.with_suffix(".lab.npy"), base.with_suffix(".hist.npy")

    def _ensure_fast(self, index: int) -> bool:
        """Write the memory-mappable copies of a cached case once (from its .npz); False if unavailable."""
        if self.cache_dir is None:
            return False
        case_id, _, label_rel = self._entries[index]
        img_p, lab_p, hist_p = self._fast_paths(case_id)
        if img_p.is_file() and lab_p.is_file() and hist_p.is_file():
            return True
        npz = self._cache_path(case_id)
        if not npz.is_file():
            return False
        try:
            with np.load(npz) as z:
                if "label_src" in z.files and str(z["label_src"]) != label_rel:
                    return False
                image, label = z["image"], z["label"]
        except OSError:
            return False
        hist = np.stack([np.bincount(label[d].ravel(), minlength=256) for d in range(label.shape[0])]).astype(np.int64)
        for arr, path in ((image, img_p), (label, lab_p), (hist, hist_p)):
            # never NumPy's RNG here (see _cache_tmp_path): it would also shift the draws of anything seeded from it
            tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.npy")
            np.save(tmp, arr)
            try:
                tmp.replace(path)
            except FileNotFoundError:
                pass
        return True

    def _fast_random_crop(self, index: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The crop ``_random_crop(*_load_case(index))`` returns, read through memory maps; None -> use the generic
        path (no cache, label file changed, or a volume smaller than the patch, which the generic path pads)."""
        if not self._ensure_fast(index):
            return None
        case_id = self._entries[index][0]
        img_p, lab_p, hist_p = self._fast_paths(case_id)
        try:
            image = np.load(img_p, mmap_mode="r")
            label = np.load(lab_p, mmap_mode="r")
            hist = np.load(hist_p)
        except (OSError, ValueError):
            return None
        shape = image.shape
        ps = self.patch_size
        if any(n < p for n, p in zip(shape, ps)):
            return None
        per_slice = hist[:, self._fg_values].sum(axis=1) if self.fg_prob > 0.0 else np.zeros(shape[0], dtype=np.int64)
        n_fg = int(per_slice.sum())
        if n_fg > 0 and float(torch.rand(1).item()) < self.fg_prob:
            k = int(torch.randint(0, n_fg, (1,)).item())
            cum = np.cumsum(per_slice)
            d = int(np.searchsorted(cum, k, side="right"))
            k_in = k - (int(cum[d - 1]) if d > 0 else 0)
            flat = np.flatnonzero(np.isin(np.asarray(label[d]), self._fg_values))[k_in]
            centre = (d, *np.unravel_index(flat, shape[1:]))
            starts = [int(np.clip(c - p // 2, 0, n - p)) for c, p, n in zip(centre, ps, shape)]
        else:
            starts = [int(torch.randint(0, n - p + 1, (1,)).item()) for p, n in zip(ps, shape)]
        sl = tuple(slice(s, s + p) for s, p in zip(starts, ps))
        return np.asarray(image[sl], dtype=np.float32), np.asarray(label[sl])

    # ------------------------------------------------------------------ crops
    @staticmethod
    def _pad_to(image: np.ndarray, label: np.ndarray, size: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        pads = [(0, max(0, s - n)) for n, s in zip(image.shape, size)]
        if not any(p[1] for p in pads):
            return image, label
        fill = float(image.min())
        return np.pad(image, pads, constant_values=fill), np.pad(label, pads, constant_values=0)

    def _random_crop(self, image: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert self.patch_size is not None
        image, label = self._pad_to(image, label, self.patch_size)
        shape = image.shape
        ps = self.patch_size
        fg = np.argwhere(np.isin(label, self._fg_values)) if self.fg_prob > 0.0 else np.empty((0, 3), dtype=np.int64)
        if fg.shape[0] > 0 and float(torch.rand(1).item()) < self.fg_prob:
            centre = fg[int(torch.randint(0, fg.shape[0], (1,)).item())]
            starts = [int(np.clip(c - p // 2, 0, n - p)) for c, p, n in zip(centre, ps, shape)]
        else:
            starts = [int(torch.randint(0, n - p + 1, (1,)).item()) for p, n in zip(ps, shape)]
        sl = tuple(slice(s, s + p) for s, p in zip(starts, ps))
        return image[sl], label[sl]

    # ------------------------------------------------------------------ api
    def _targets(self, label: np.ndarray) -> torch.Tensor:
        """``onehot``: ``(C, D, H, W)`` float32, one channel per entry of ``channels`` (loss input).
        ``labelmap``: ``(1, D, H, W)`` uint8 raw label values; the model expands classes one at a
        time (a 15-class one-hot of a 1 mm abdomen is ~15 GB, which does not fit a 40 GB GPU)."""
        if self.target_format == "labelmap":
            return torch.from_numpy(np.ascontiguousarray(label, dtype=np.uint8)).unsqueeze(0)
        chans = [np.isin(label, self.class_values[c]) for c in self.channels]
        return torch.from_numpy(np.stack(chans, axis=0).astype(np.float32))

    def __getitem__(self, index: int) -> dict[str, Any]:
        crop = self._fast_random_crop(index) if self.patch_size is not None else None
        if crop is not None:
            image, label = crop
        else:
            image, label = self._load_case(index)
            if self.patch_size is not None:
                image, label = self._random_crop(image, label)
        if self.min_size is not None:
            image, label = self._pad_to(image, label, self.min_size)
        sample: dict[str, Any] = {
            "data": torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0),
            "seg_target": self._targets(label),
            "seg_mask": torch.ones(len(self.channels), dtype=torch.bool),
            "case_id": self._case_ids[index],
            "dataset_name": self.dataset_name,
        }
        if self.transform is not None:
            sample = self.transform(sample)
        return {k: (v.detach().clone() if isinstance(v, torch.Tensor) else v) for k, v in sample.items()}

    def __len__(self) -> int:
        return len(self._entries)


__all__ = ["CTSegmentationDataset"]
