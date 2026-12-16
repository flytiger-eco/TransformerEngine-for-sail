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
