"""TotalSegmentator label definitions shared by ``totalseg_labelmaps.py`` (writes the label maps) and
``generate.py`` (writes the configs). No third-party imports, so both can use it.

* ``SOURCES_117``: the 117 TotalSegmentator v2 structures; in ``labels_117.nii.gz`` structure ``n`` has value
  ``VALUE_117[n]`` = 1 + its index in alphabetical order (0 = background).
* ``TAPCT_49``: the 49 classes of the TAP-CT paper (Veenboer et al., Appendix C, Table 8): background plus 48
  structures, left/right pairs, the 24 ribs and the 25 vertebrae each merged into one class. In ``labels_49.nii.gz``
  class ``k`` (in Table 8 order) has value ``k``; ``TAPCT_49`` maps each of the 48 structures to its sources.
* ``MERGE_15``: the 48 TAP-CT structures merged within anatomical systems into the 15 structures the experiments
  use (major organs stay separate; vessels, bones, muscles, glands and the GI tract are pooled). In
  ``labels_15.nii.gz`` structure ``k`` (in ``MERGE_15`` order) has value ``k``; 0 is background, as everywhere.
"""

from __future__ import annotations

_LR = ("left", "right")

SOURCES_117: list[str] = sorted(
    ["adrenal_gland_left", "adrenal_gland_right", "aorta", "atrial_appendage_left", "autochthon_left", "autochthon_right",
     "brachiocephalic_trunk", "brachiocephalic_vein_left", "brachiocephalic_vein_right", "brain", "clavicula_left",
     "clavicula_right", "colon", "common_carotid_artery_left", "common_carotid_artery_right", "costal_cartilages",
     "duodenum", "esophagus", "femur_left", "femur_right", "gallbladder", "gluteus_maximus_left", "gluteus_maximus_right",
     "gluteus_medius_left", "gluteus_medius_right", "gluteus_minimus_left", "gluteus_minimus_right", "heart", "hip_left",
     "hip_right", "humerus_left", "humerus_right", "iliac_artery_left", "iliac_artery_right", "iliac_vena_left",
     "iliac_vena_right", "iliopsoas_left", "iliopsoas_right", "inferior_vena_cava", "kidney_cyst_left",
     "kidney_cyst_right", "kidney_left", "kidney_right", "liver", "lung_lower_lobe_left", "lung_lower_lobe_right",
     "lung_middle_lobe_right", "lung_upper_lobe_left", "lung_upper_lobe_right", "pancreas", "portal_vein_and_splenic_vein",
     "prostate", "pulmonary_vein", "sacrum", "scapula_left", "scapula_right", "skull", "small_bowel", "spinal_cord",
     "spleen", "sternum", "stomach", "subclavian_artery_left", "subclavian_artery_right", "superior_vena_cava",
     "thyroid_gland", "trachea", "urinary_bladder"]
    + [f"rib_{side}_{i}" for side in _LR for i in range(1, 13)]
    + [f"vertebrae_{r}{i}" for r, n in (("C", 7), ("T", 12), ("L", 6)) for i in range(1, n + 1)]
)
VALUE_117: dict[str, int] = {n: i + 1 for i, n in enumerate(SOURCES_117)}

# Table 8 order (background = 0 is implicit)
TAPCT_49: dict[str, list[str]] = {
    "iliac_artery": [f"iliac_artery_{s}" for s in _LR],
    "lungs": [n for n in SOURCES_117 if n.startswith("lung_")],
    "iliac_vein": [f"iliac_vena_{s}" for s in _LR],
    "kidneys": [f"kidney_{s}" for s in _LR],
    "humerus": [f"humerus_{s}" for s in _LR],
    "ribs": [n for n in SOURCES_117 if n.startswith("rib_")],
    "scapula": [f"scapula_{s}" for s in _LR],
    "vertebrae": [n for n in SOURCES_117 if n.startswith("vertebrae_")],
    "clavicula": [f"clavicula_{s}" for s in _LR],
    "spleen": ["spleen"],
    "femur": [f"femur_{s}" for s in _LR],
    "gallbladder": ["gallbladder"],
    "hips": [f"hip_{s}" for s in _LR],
    "liver": ["liver"],
    "spinal_cord": ["spinal_cord"],
    "stomach": ["stomach"],
    "gluteus_maximus": [f"gluteus_maximus_{s}" for s in _LR],
    "pancreas": ["pancreas"],
    "gluteus_medius": [f"gluteus_medius_{s}" for s in _LR],
    "adrenal_glands": [f"adrenal_gland_{s}" for s in _LR],
    "gluteus_minimus": [f"gluteus_minimus_{s}" for s in _LR],
    "esophagus": ["esophagus"],
    "autochthon": [f"autochthon_{s}" for s in _LR],
    "trachea": ["trachea"],
    "iliopsoas": [f"iliopsoas_{s}" for s in _LR],
    "thyroid_gland": ["thyroid_gland"],
    "brain": ["brain"],
    "small_bowel": ["small_bowel"],
    "skull": ["skull"],
    "duodenum": ["duodenum"],
    "sternum": ["sternum"],
    "colon": ["colon"],
    "costal_cartilages": ["costal_cartilages"],
    "urinary_bladder": ["urinary_bladder"],
    "heart": ["heart"],
    "prostate": ["prostate"],
    "aorta": ["aorta"],
    "kidney_cysts": [f"kidney_cyst_{s}" for s in _LR],
    "pulmonary_vein": ["pulmonary_vein"],
    "sacrum": ["sacrum"],
    "brachiocephalic_trunk": ["brachiocephalic_trunk"],
    "superior_vena_cava": ["superior_vena_cava"],
    "subclavian_artery": [f"subclavian_artery_{s}" for s in _LR],
    "inferior_vena_cava": ["inferior_vena_cava"],
    "common_carotid_artery": [f"common_carotid_artery_{s}" for s in _LR],
    "portal_vein_and_splenic_vein": ["portal_vein_and_splenic_vein"],
    "brachiocephalic_vein": [f"brachiocephalic_vein_{s}" for s in _LR],
    "atrial_appendage": ["atrial_appendage_left"],
}
VALUE_49: dict[str, int] = {k: i + 1 for i, k in enumerate(TAPCT_49)}

assert len(SOURCES_117) == len(set(SOURCES_117)) == 117
assert len(TAPCT_49) == 48, "TAP-CT: 48 structures + background = 49 classes"
assert sorted(n for v in TAPCT_49.values() for n in v) == SOURCES_117, "each of the 117 structures maps to one class"


MERGE_15: dict[str, list[str]] = {
    "lungs_airway": ["lungs", "trachea"],
    "heart": ["heart", "atrial_appendage"],
    "arteries": ["aorta", "brachiocephalic_trunk", "subclavian_artery", "common_carotid_artery", "iliac_artery"],
    "veins": ["superior_vena_cava", "inferior_vena_cava", "brachiocephalic_vein", "iliac_vein",
              "portal_vein_and_splenic_vein", "pulmonary_vein"],
    "liver": ["liver", "gallbladder"],
    "spleen": ["spleen"],
    "pancreas": ["pancreas"],
    "kidneys": ["kidneys", "kidney_cysts"],
    "gi_tract": ["esophagus", "stomach", "duodenum", "small_bowel", "colon"],
    "bladder_prostate": ["urinary_bladder", "prostate"],
    "glands": ["thyroid_gland", "adrenal_glands"],
    "brain_spinal_cord": ["brain", "spinal_cord"],
    "spine": ["vertebrae", "sacrum"],
    "other_bones": ["ribs", "sternum", "costal_cartilages", "clavicula", "scapula", "humerus", "hips", "femur", "skull"],
    "muscles": ["gluteus_maximus", "gluteus_medius", "gluteus_minimus", "iliopsoas", "autochthon"],
}
VALUE_15: dict[str, int] = {k: i + 1 for i, k in enumerate(MERGE_15)}
assert len(MERGE_15) == 15
assert sorted(n for v in MERGE_15.values() for n in v) == sorted(TAPCT_49), "each TAP-CT structure maps to one of the 15"


def lut_49_to_15() -> list[int]:
    """lut[v49] = v15 for every value 0..48 of labels_49 (0 stays 0)."""
    lut = [0] * 49
    for cls, members in MERGE_15.items():
        for m in members:
            lut[VALUE_49[m]] = VALUE_15[cls]
    return lut


def lut_117_to_49() -> list[int]:
    """lut[v117] = v49 for every value 0..117 of labels_117 (0 stays 0)."""
    lut = [0] * 118
    for cls, sources in TAPCT_49.items():
        for n in sources:
            lut[VALUE_117[n]] = VALUE_49[cls]
    return lut
