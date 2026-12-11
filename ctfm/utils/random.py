"""Random generator utilities for the CTFM framework."""

import contextlib
import hashlib
import random
from collections.abc import Iterator

import torch

__all__ = ["derive_seed_from_string", "py_temp_seed", "torch_temp_seed"]


@contextlib.contextmanager
def py_temp_seed(seed: int) -> Iterator[None]:
    """Temporarily set a seed for the Python random module, then restore its state.

    Args:
        seed: The seed value to use temporarily.

    Yields:
        None
    """
    state = random.getstate()
    random.seed(seed)
    try:
        yield
    finally:
        random.setstate(state)


@contextlib.contextmanager
def torch_temp_seed(generator: torch.Generator, seed: int):
    """Temporarily set a seed for a PyTorch generator, then restore its state.

    Args:
        generator: The PyTorch generator to temporarily seed.
        seed: The seed value to use temporarily.

    Yields:
        None

    Example:
        >>> gen = torch.Generator()
        >>> with torch_temp_seed(gen, 42):
        ...     x = torch.rand(3, generator=gen)
        >>> # Generator state is restored after the context
    """
    state = generator.get_state()
    generator.manual_seed(seed)
    try:
        yield
    finally:
        generator.set_state(state)


def derive_seed_from_string(s: str) -> int:
    """Derive a deterministic integer seed from a string (e.g., filename).

    Uses SHA256 hashing to convert the string to a consistent integer seed.

    Args:
        s: The string to hash (typically a filename).

    Returns:
        An integer seed derived from the string.

    Example:
        >>> seed = derive_seed_from_string("patient_001.nii.gz")
        >>> # Same string always produces the same seed
    """
    # Hash the string and convert to integer
    hash_obj = hashlib.sha256(s.encode("utf-8"))
    # Use first 8 bytes of hash to get a 64-bit integer
    seed = int.from_bytes(hash_obj.digest()[:8], byteorder="big")
    # PyTorch generator seeds must fit in uint64
    return seed & ((1 << 64) - 1)
