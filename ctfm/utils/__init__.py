"""Utility functions for CTFM framework."""

from ctfm.utils.config import resolve_setting
from ctfm.utils.env import (
    ascii_logo,
    collect_env_info,
    format_memory_size,
    get_available_devices,
    get_device_memory_info,
    resolve_cache_dir,
)
from ctfm.utils.git import git_hash
from ctfm.utils.importer import str_to_class
from ctfm.utils.logging_setup import setup_logging
from ctfm.utils.random import derive_seed_from_string, py_temp_seed, torch_temp_seed
from ctfm.utils.tensor_utils import (
    detach_dict,
    dict_to_device,
    merge_list_of_dicts,
    pad_and_stack,
    reduce_list_of_dicts,
    to_float,
)
from ctfm.utils.torch_memory import empty_device_cache, is_oom_error
from ctfm.utils.tuple import as_tuple, broadcast_tuple
from ctfm.utils.warn import warn_once

__all__ = [
    "as_tuple",
    "ascii_logo",
    "broadcast_tuple",
    "collect_env_info",
    "derive_seed_from_string",
    "detach_dict",
    "dict_to_device",
    "empty_device_cache",
    "format_memory_size",
    "get_available_devices",
    "get_device_memory_info",
    "git_hash",
    "is_oom_error",
    "merge_list_of_dicts",
    "pad_and_stack",
    "reduce_list_of_dicts",
    "resolve_cache_dir",
    "resolve_setting",
    "setup_logging",
    "str_to_class",
    "to_float",
    "py_temp_seed",
    "torch_temp_seed",
    "warn_once",
]
