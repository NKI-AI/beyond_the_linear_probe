"""Shared NIfTI → ``(D, H, W)`` reading with explicit anatomical orientation.

Every CT/MR classification loader in this package goes through
:func:`read_nifti_dhw`. On-disk index order differs between cohorts (AMOS is
``LAS``, COVID-CT / LUNA25 are ``LPS``, a few scans are non-axial), while the
foundation models were pretrained in one fixed frame (TAP-CT: ``LPS``; VoCo:
``RAS``). Reorienting here, before the ``(X, Y, Z) → (D, H, W)`` transpose,
makes the training layout independent of how a file happened to be written.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_VALID_AXCODE_SETS = ({"L", "R"}, {"A", "P"}, {"S", "I"})


def validate_axcodes(orientation: str) -> tuple[str, str, str]:
    """Check ``orientation`` is a 3-letter axcode string such as ``"LPS"``."""
    codes = tuple(str(orientation).upper())
    if len(codes) != 3:
        raise ValueError(f"orientation must be 3 axis codes (e.g. 'LPS'), got {orientation!r}")
    seen = [next((i for i, s in enumerate(_VALID_AXCODE_SETS) if c in s), None) for c in codes]
    if None in seen or len(set(seen)) != 3:
        raise ValueError(f"orientation must name each of L/R, A/P, S/I once, got {orientation!r}")
    return codes  # type: ignore[return-value]


def read_nifti_dhw(
    path: str | Path,
    orientation: str | None,
    *,
    dtype: type = np.float32,
) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Load a 3-D NIfTI as ``(D, H, W)`` plus its ``(D, H, W)`` voxel sizes in mm.

    Parameters
    ----------
    path:
        NIfTI file.
    orientation:
        Target axcodes for the on-disk ``(X, Y, Z)`` array before the transpose,
        e.g. ``"LPS"`` (what ``sitk.DICOMOrient(img, "LPS")`` + ``GetArrayFromImage``
        yields) or ``"RAS"``. ``None`` keeps the stored index order, i.e. the
        historical behaviour of a bare ``transpose(2, 1, 0)``.

    Returns
    -------
    (volume, zooms)
        ``volume`` is ``(D, H, W) = (Z, Y, X)`` in the requested frame;
        ``zooms`` are the matching voxel sizes.
    """
    import nibabel as nib  # noqa: WPS433 (lazy: keeps package import light)
    from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj, dtype=dtype)
    if arr.ndim != 3:
        raise ValueError(f"expected a 3D volume at {path}, got shape {arr.shape}")
    zooms_xyz = np.asarray(img.header.get_zooms()[:3], dtype=np.float64)

    if orientation is not None:
        target = validate_axcodes(orientation)
        transform = ornt_transform(io_orientation(img.affine), axcodes2ornt(target))
        arr = apply_orientation(arr, transform)
        # transform[i, 0] is where source axis i ends up, so the output axis j
        # comes from source axis argsort(transform[:, 0])[j] (as apply_orientation does).
        zooms_xyz = zooms_xyz[np.argsort(transform[:, 0].astype(int))]

    arr = np.ascontiguousarray(np.transpose(arr, (2, 1, 0)))
    zooms_dhw = (float(zooms_xyz[2]), float(zooms_xyz[1]), float(zooms_xyz[0]))
    return arr, zooms_dhw


_SITK_FALLBACK_WARNED = False


def warn_sitk_fallback_once(path: str | Path, error: Exception) -> None:
    """Log once per process that SimpleITK could not read a NIfTI and nibabel is used.

    ITK rejects NIfTIs whose direction cosines are not orthonormal (gantry-tilted
    head CT converted from DICOM: ~58% of the RSNA2019 ICH set). nibabel reads
    them; for orthonormal files the two load paths are equivalent.
    """
    global _SITK_FALLBACK_WARNED
    if not _SITK_FALLBACK_WARNED:
        import logging

        logging.getLogger(__name__).warning(
            "SimpleITK could not read %s (%s); using the nibabel path for such files from now on.",
            path,
            str(error).strip().splitlines()[-1][:160],
        )
        _SITK_FALLBACK_WARNED = True


__all__ = ["read_nifti_dhw", "validate_axcodes", "warn_sitk_fallback_once"]
