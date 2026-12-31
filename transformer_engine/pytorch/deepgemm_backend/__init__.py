# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Optional DeepGEMM backend for TransformerEngine dense GEMMs.

Enabled per-process via ``NVTE_DEEPGEMM_BACKEND=1``. Unsupported calls normally
fall back to native TE. V900 MXFP8 uses SS by default where supported.
Strict mode and calls with private transposed buffers reject unsafe fallback.
"""

from .dispatch import try_gemm
from .grouped import try_grouped_gemm

__all__ = ["try_gemm", "try_grouped_gemm"]
