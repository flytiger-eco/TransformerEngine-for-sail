# Copyright (c) 2026, Alibaba Group.
# SPDX-License-Identifier: Apache-2.0
"""DeepGEMM-for-sail. Older builds expose only the BF16 NT fast path."""

import torch

from . import DeepGEMMBackend
from .. import env


class SailBackend(DeepGEMMBackend):
    name = "sail"

    def supports(self, *, op: str, dtype: str, grad: bool) -> bool:
        if dtype == "mxfp8":
            return (
                op == "nt"
                and env.transpose_ss()
                and self.prepacked_te_scales()
                and callable(getattr(self.module, "ppu0017_fp8_gemm_nt", None))
            )
        return op == "nt" and dtype == "bf16" and not grad

    def _supports_prepacked_te_scales(self) -> bool:
        return True

    def gemm(self, *, op: str, dtype: str, a, b, out, accumulate: bool) -> None:
        if not self.supports(op=op, dtype=dtype, grad=False):
            raise ValueError(f"Sail DeepGEMM does not support op={op!r}, dtype={dtype!r}")
        if dtype == "mxfp8":
            self._check_operands(a, b, out)
            self.module.ppu0017_fp8_gemm_nt(
                a, b, out, c=out if accumulate else None, recipe=(1, 1, 32)
            )
            return
        if not a.is_contiguous() or not b.is_contiguous():
            raise ValueError("Sail DeepGEMM requires contiguous NT operands")
        self.module.bf16_gemm_nt(a, b, out, c=out if accumulate else None)

    @staticmethod
    def _check_operands(a, b, out):
        for data, scale in (a, b):
            if not (
                data.dtype == torch.float8_e4m3fn
                and data.is_contiguous()
                and scale.dtype == torch.int32
                and scale.is_contiguous()
                and data.ndim in (2, 3)
                and data.size(-1) % 32 == 0
                and scale.shape == (
                    *data.shape[:-2],
                    (data.size(-2) + 127) // 128 * 128,
                    (data.size(-1) + 127) // 128,
                )
                and data.device == scale.device == out.device
            ):
                raise ValueError("V900 SS requires K-major E4M3 data and packed UE8M0 scales")

    def supports_grouped(self, *, layout: str, dtype: str) -> bool:
        fn = (
            "k_grouped_fp8_gemm_nt_contiguous"
            if layout == "NT"
            else "m_grouped_fp8_fp4_gemm_nt_contiguous"
        )
        return (
            layout in ("TN", "NN", "NT")
            and dtype == "mxfp8"
            and self.supports(op="nt", dtype=dtype, grad=False)
            and callable(getattr(self.module, fn, None))
        )

    def grouped_gemm(
        self, *, layout: str, dtype: str, a, b, out, grouped_layout, accumulate: bool
    ) -> None:
        if not self.supports_grouped(layout=layout, dtype=dtype):
            raise ValueError(f"Unsupported V900 grouped GEMM {layout=} {dtype=}")
        self._check_operands(a, b, out)
        # K32 kernels require expert IDs for M grouping and actual lengths
        # (host and device) for K grouping. Neither accepts prefix sums.
        rows, counts = grouped_layout
        if not rows or any(r < 0 or r % 128 for r in rows) or sum(rows) <= 0:
            raise ValueError("Expected nonempty, 128-aligned expert splits")
        if layout == "NT":
            if out.dtype != torch.float32:
                raise ValueError("K-grouped MXFP8 NT requires an FP32 gradient buffer")
            self.module.k_grouped_fp8_gemm_nt_contiguous(
                a,
                b,
                out,
                rows,
                counts.to(torch.int32),
                out if accumulate else None,
                recipe=(1, 1, 32),
                use_psum_layout=False,
            )
        else:
            indices = torch.repeat_interleave(
                torch.arange(len(rows), dtype=torch.int32, device=out.device),
                counts,
                output_size=sum(rows),
            )
            self.module.m_grouped_fp8_fp4_gemm_nt_contiguous(
                a,
                b,
                out,
                indices,
                recipe=(1, 1, 32),
                use_psum_layout=False,
            )
