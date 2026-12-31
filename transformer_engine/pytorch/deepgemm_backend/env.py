# SPDX-License-Identifier: Apache-2.0
"""Environment switches for the DeepGEMM backend.

DeepGEMM is opt-in. Its dtype and grouped gates default to enabled, with
automatic SS selection for supported V900 MXFP8 calls.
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


class InvalidVendorError(ValueError):
    """A configuration error that must propagate through optional GEMM dispatch."""


def vendor() -> str:
    """Use Sail by default and reject unknown adapter names before dispatch."""
    value = os.getenv("NVTE_DEEPGEMM_VENDOR", "sail")
    if value not in ("sail", "upstream"):
        raise InvalidVendorError(
            f"NVTE_DEEPGEMM_VENDOR must be 'sail' or 'upstream', got {value!r}"
        )
    return value


def prepacked_scales() -> str:
    """Whether MXFP8 scales are pre-packed (``auto`` uses the selected adapter's default)."""
    return os.getenv("NVTE_DEEPGEMM_PREPACKED_SCALES", "auto").strip().lower()


def transpose_ss(*, explicit: bool = False) -> bool:
    """Prefer SS by default. Only an explicit request requires SS support."""
    if not enabled() or not mxfp8_enabled():
        return False
    mode = os.getenv("NVTE_DEEPGEMM_TRANSPOSE_SS", "auto")
    return mode in _TRUE or (mode == "auto" and not explicit)
