# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Environment switches for the DeepGEMM backend.

All switches default to off except the per-dtype gates, which only take effect
when ``NVTE_DEEPGEMM_BACKEND`` is enabled.
"""

import os

_TRUE = ("1", "true", "True", "yes", "on")


def _flag(name: str, default: str = "0") -> bool:
    return os.getenv(name, default) in _TRUE


def enabled() -> bool:
    return _flag("NVTE_DEEPGEMM_BACKEND")


def bf16_enabled() -> bool:
    return _flag("NVTE_DEEPGEMM_BF16", "1")


def mxfp8_enabled() -> bool:
    return _flag("NVTE_DEEPGEMM_MXFP8", "1")


def grouped_enabled() -> bool:
    return _flag("NVTE_DEEPGEMM_GROUPED", "1")


def grouped_force_path() -> bool:
    """Let TE take the grouped-tensor path when DeepGEMM can serve every call."""
    return _flag("NVTE_DEEPGEMM_GROUPED_FORCE_PATH")


def debug() -> bool:
    return _flag("NVTE_DEEPGEMM_DEBUG")


def stats_enabled() -> bool:
    return _flag("NVTE_DEEPGEMM_STATS")


def strict() -> bool:
    """Raise on any call the backend cannot serve instead of falling back."""
    return _flag("NVTE_DEEPGEMM_STRICT")


def missing_report_path() -> str:
    return os.getenv("NVTE_DEEPGEMM_MISSING_REPORT", "")


def vendor() -> str:
    return os.getenv("NVTE_DEEPGEMM_VENDOR", "auto").lower()


def prepacked_scales() -> str:
    """Whether MXFP8 scales are pre-packed for DeepGEMM (``auto`` detects the PPU build)."""
    return os.getenv("NVTE_DEEPGEMM_PREPACKED_SCALES", "auto").strip().lower()


def fast_group_quant() -> bool:
    """Quantize 128-aligned MXFP8 grouped activations via dense MXFP8Quantizer."""
    return _flag("NVTE_DEEPGEMM_FAST_GROUP_QUANT")


def scale_cache() -> bool:
    """Cache stacked MXFP8 grouped weight scales across microbatches until re-quantized."""
    return _flag("NVTE_DEEPGEMM_SCALE_CACHE")


def grouped_tn_mc2() -> bool:
    """Force DG_PPU_FORCE_MULTICAST=2 for PPU MXFP8 grouped TN (forward) GEMMs."""
    return _flag("NVTE_DEEPGEMM_GROUPED_TN_MC2")
