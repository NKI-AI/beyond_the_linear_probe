# Copyright 2025 AI for Oncology Research Group. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Networks used in the paper."""

from ctfm.models.networks.jolia.jolia_cls import JoliaClsModel
from ctfm.models.networks.pillar0.pillar0_cls import Pillar0ClsModel
from ctfm.models.networks.seg_probe.seg_probe import SegProbeModel
from ctfm.models.networks.spectre.spectre_cls import SpectreClsModel
from ctfm.models.networks.tapct.tapct_cls import TapCTClsModel

__all__ = ["JoliaClsModel", "Pillar0ClsModel", "SegProbeModel", "SpectreClsModel", "TapCTClsModel"]
