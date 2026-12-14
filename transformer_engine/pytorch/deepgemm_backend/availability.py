# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Lazy loading and capability checks for DeepGEMM.

Supports both the upstream NVIDIA library (dense NT/NN/TN, MXFP8) and the
for-sail PPU fork (dense NT only, BF16). The fork is recognized by its
``acblaslt_gemm_nt`` binding. Set ``NVTE_DEEPGEMM_VENDOR`` to ``nvidia`` or
``ppu`` to skip auto-detection.
"""

import threading

import torch

from . import env

_lock = threading.Lock()
_backend = None
_vendor = None
_checked = False


def _resolve(module):
    """Return the vendor string for an imported module, or None if unusable."""
    is_ppu = hasattr(module, "acblaslt_gemm_nt")
    vendor = env.vendor()
    if vendor == "auto":
        vendor = "ppu" if is_ppu else "nvidia"
    if vendor == "ppu":
        return "ppu" if is_ppu else None
    if vendor == "nvidia":
        if is_ppu or not torch.cuda.is_available():
            return None
        major, _ = torch.cuda.get_device_capability()
        return "nvidia" if major == 10 else None
    return None


def backend():
    """Return the imported ``deep_gemm`` module, or ``None`` if unavailable."""
    global _backend, _vendor, _checked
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
        try:
            import deep_gemm  # pylint: disable=import-outside-toplevel
        except Exception:  # pragma: no cover - optional dependency
            return None
        vendor = _resolve(deep_gemm)
        if vendor is None:
            return None
        try:
            # DeepGEMM silently routes some dense GEMMs to cuBLASLt otherwise.
            if hasattr(deep_gemm, "use_deterministic_algorithms"):
                deep_gemm.use_deterministic_algorithms(True)
        except Exception:  # pragma: no cover
            return None
        _backend = deep_gemm
        _vendor = vendor
        return _backend


def vendor():
    """Return ``"nvidia"``/``"ppu"`` once loaded, otherwise ``None``."""
    return _vendor


def is_available() -> bool:
    return backend() is not None
