# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""Upstream NVIDIA DeepGEMM (deepseek-ai/DeepGEMM)."""

from . import DeepGEMMBackend


class UpstreamBackend(DeepGEMMBackend):
    name = "upstream"

    def supports(self, *, op: str, dtype: str, grad: bool) -> bool:
        if dtype == "mxfp8":
            return op == "nt"
        if dtype == "bf16":
            return op in ("nt", "tn")
        return False

    def gemm(self, *, op: str, dtype: str, a, b, out, accumulate: bool) -> None:
        if dtype == "bf16":
            fn = self.module.bf16_gemm_nt if op == "nt" else self.module.bf16_gemm_tn
            fn(a, b, out, c=out if accumulate else None)
            return
        if dtype == "mxfp8":
            (a_data, a_scale), (b_data, b_scale) = a, b
            self.module.fp8_gemm_nt(
                (a_data, a_scale),
                (b_data, b_scale),
                out,
                c=out if accumulate else None,
                recipe=(1, 1, 32),
            )
            return
        raise ValueError(f"Upstream DeepGEMM does not support dtype {dtype!r}")
