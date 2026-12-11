"""Types for model configurations for CTFM framework.

This is to avoid circular imports.
"""

from ctfm.models.networks.jolia.jolia_cls_config import JoliaClsConfig
from ctfm.models.networks.pillar0.pillar0_cls_config import Pillar0ClsConfig
from ctfm.models.networks.seg_probe.seg_probe_config import SegProbeConfig
from ctfm.models.networks.spectre.spectre_cls_config import SpectreClsConfig
from ctfm.models.networks.tapct.tapct_cls_config import TapCTClsConfig

ModelConfigType = TapCTClsConfig | SpectreClsConfig | JoliaClsConfig | Pillar0ClsConfig | SegProbeConfig
"""Union of all model configurations, needed for model discrimination in the default config."""
