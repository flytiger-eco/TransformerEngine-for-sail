# SPDX-License-Identifier: Apache-2.0
"""Lazy loading and vendor selection for DeepGEMM.

Two distributions are supported behind the same interface:

* ``upstream``: deepseek-ai/DeepGEMM (NVIDIA SM10x; BF16 + MXFP8 dense)
* ``sail``: DeepGEMM-for-sail (PPU BF16 NT and optional V900 MXFP8 NT)

``NVTE_DEEPGEMM_VENDOR`` defaults to ``sail``. Set it to ``upstream``
before the first backend lookup to use the NVIDIA adapter.
"""

import threading

import torch

from . import env
from .backends import select

_lock = threading.Lock()
_backend = None
_checked = False


def _load():
    vendor = env.vendor()
    if vendor == "upstream":
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
            return None
    elif vendor != "sail":
        return None

    try:
        import deep_gemm  # pylint: disable=import-outside-toplevel
    except Exception:  # pragma: no cover - optional dependency
        return None

    try:
        # DeepGEMM silently routes some dense GEMMs to cuBLASLt otherwise.
        if hasattr(deep_gemm, "use_deterministic_algorithms"):
            deep_gemm.use_deterministic_algorithms(True)
    except Exception:  # pragma: no cover
        return None
    return select(vendor, deep_gemm)


def backend():
    """Return the selected DeepGEMM backend adapter, or ``None``."""
    global _backend, _checked
    if _backend is not None:
        return _backend
    if _checked:
        return None
    with _lock:
        if _backend is not None:
            return _backend
        if _checked:
            return None
        _checked = True
        _backend = _load()
        return _backend


def vendor():
    """Return ``"upstream"``/``"sail"`` once loaded, otherwise ``None``."""
    bk = backend()
    return None if bk is None else bk.name


def is_available() -> bool:
    return backend() is not None
