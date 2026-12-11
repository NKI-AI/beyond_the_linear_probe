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

from typing import Literal

from pydantic import Field

from ctfm.config.base import BaseConfig
from ctfm.config.registry import register_config
from ctfm.data.policies import FollowSpec, KeySpec

__all__ = ["CollateFnConfig", "CollateFnConfigType", "ListCollateFnConfig"]


@register_config
class CollateFnConfig(BaseConfig):
    """The base collate function configuration."""

    name: Literal["base_collate"] = "base_collate"
    """The name of the collate function configuration."""
    key_specs: dict[str, KeySpec] | None = None
    """The key specifications for the collate function."""
    follows: dict[str, FollowSpec] | None = None
    """The follows specifications for the collate function."""
    default_spec: KeySpec | None = None
    """The default specification for the collate function."""


@register_config
class ListCollateFnConfig(BaseConfig):
    """The list collate function configuration."""

    name: Literal["list_collate"] = "list_collate"
    """The name of the list collate function configuration."""
    key_specs: dict[str, KeySpec] | None = None
    """The key specifications for the list collate function."""
    follows: dict[str, FollowSpec] | None = None
    """The follows specifications for the list collate function."""
    default_spec: KeySpec | None = None
    """The default specification for the list collate function."""


CollateFnConfigType = CollateFnConfig | ListCollateFnConfig
"""The type of the collate function configuration."""
