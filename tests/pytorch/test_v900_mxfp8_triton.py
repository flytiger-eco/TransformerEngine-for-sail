"""Compare both V900 dense backends with independently decoded MXFP8 operands."""

from collections import Counter

import pytest
import torch

from transformer_engine.pytorch import DType, MXFP8Quantizer
from transformer_engine.pytorch.cpp_extensions import v900_mxfp8
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
from transformer_engine.pytorch.utils import is_ppu_device


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_ppu_device()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires V900",
)


@pytest.fixture(autouse=True, params=["triton", "rtc"])
def _enable_v900(monkeypatch, request):
    monkeypatch.setenv("NVTE_V900_TRITON_MXFP8", "1")
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM", "1")
    monkeypatch.setenv("NVTE_USE_CUTLASS_GROUPED_GEMM_RTC", "1")
    monkeypatch.setenv("NVTE_FORCE_RTC_NO_FALLBACK", "1")
    # Make any accidental dispatch to the other implementation fail the test.
    if request.param == "rtc":
        monkeypatch.delenv("NVTE_V900_MXFP8_DENSE_RTC", raising=False)
        monkeypatch.setattr(v900_mxfp8, "_dot", None)
    else:
        monkeypatch.setenv("NVTE_V900_MXFP8_DENSE_RTC", "0")
        monkeypatch.setattr(v900_mxfp8, "_rtc_gemm", None)
    monkeypatch.setattr(v900_mxfp8, "calls", Counter())
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(401)
        yield request.param


def decode(q, col):
    data = q._columnwise_data if col else q._rowwise_data
    scale = q._columnwise_scale_inv if col else q._rowwise_scale_inv
    values = data.view(torch.float8_e4m3fn).float()
    s = (2.0 ** (scale.float() - 127)).repeat_interleave(32, dim=int(not col))
    return values * s[: values.size(0), : values.size(1)]


def relative(name, got, ref):
    assert got.shape == ref.shape, (name, got.shape, ref.shape)
    err = (got.detach().float().cpu() - ref.float()).norm() / ref.float().norm()
    assert err < 2e-4, (name, err)


def random_bf16(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def decoded(x, col=False):
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    return decode(q(x.detach().contiguous()), col).cpu()


def test_rtc_dispatch_guards(monkeypatch, _enable_v900):
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    x, sx = v900_mxfp8._operand(q(random_bf16(64, 128)), False)
    out = random_bf16(64 * 64 + 1)
    args = (x, x, sx, sx, out[:-1].view(64, 64))
    assert v900_mxfp8._use_rtc(*args) == (_enable_v900 == "rtc")
    monkeypatch.setenv("NVTE_V900_MXFP8_DENSE_RTC", "1")
    assert v900_mxfp8._use_rtc(*args)
    assert not v900_mxfp8._use_rtc(x, x, sx, sx, out[1:].view(64, 64))
    for flag in (
        "NVTE_USE_CUTLASS_GROUPED_GEMM",
        "NVTE_USE_CUTLASS_GROUPED_GEMM_RTC",
        "NVTE_FORCE_RTC_NO_FALLBACK",
        "NVTE_V900_MXFP8_DENSE_RTC",
    ):
        with monkeypatch.context() as patch:
            patch.setenv(flag, "0")
            assert not v900_mxfp8._use_rtc(*args)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert not v900_mxfp8._use_rtc(*args)


def test_dense_forward_dgrad_wgrad():
    for m, n, k in ((8192, 128, 256), (288, 96, 160), (128, 64, 128)):
        x, w, dy = [
            torch.randn(*s, device="cuda", dtype=torch.bfloat16) for s in ((m, k), (n, k), (m, n))
        ]
        q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
        refx, refw, refdy = map(q, (x, w, dy))
        refs = {
            "TN": decode(refx, False) @ decode(refw, False).T,
            "NN": decode(refdy, False) @ decode(refw, True),
            "NT": decode(refdy, True).T @ decode(refx, True),
        }
        for swizzle in (False, True):
            q.optimize_for_gemm = swizzle
            a, b, g = map(q, (x, w, dy))
            for layout, left, right in (("TN", b, a), ("NN", b, g), ("NT", a, g)):
                out = torch.full_like(refs[layout], 0.25)
                got = general_gemm(
                    left,
                    right,
                    layout=layout,
                    out_dtype=torch.float32,
                    out=out,
                    accumulate=True,
                    grad=layout != "TN",
                )[0]
                ref = refs[layout] + 0.25
                err = (got - ref).norm() / ref.norm()
                assert got.data_ptr() == out.data_ptr()
                assert err < 2e-4, (m, n, k, swizzle, layout, err)
    assert v900_mxfp8.calls == {"TN": 6, "NN": 6, "NT": 6}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_batched_input_scaled_accumulation(dtype):
    x = random_bf16(2, 64, 128)
    w = random_bf16(96, 128)
    q = MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    a, b = q(w), q(x)
    out = torch.full((128, 96), 0.25, dtype=dtype, device="cuda")
    y = general_gemm(a, b, out=out, out_dtype=dtype, alpha=0.5, beta=-2, accumulate=True)[0]
    ref = (decoded(x.flatten(0, 1)) @ decoded(w).T) * 0.5 - 0.5
    assert y.data_ptr() == out.data_ptr()
    relative("scaled", y, ref.to(dtype))


def test_grouped_projection_gradients():
    # Verify grouping and flattened weight gradients with non-square matrices.
    x = random_bf16(64, 4, 4, 128).requires_grad_()
    w = random_bf16(4 * 64, 128).requires_grad_()
    dy = random_bf16(64, 4, 4, 64)
    y = v900_mxfp8.grouped_projection(x, w)
    dx, dw = torch.autograd.grad(y, (x, w), dy)
    ref_y, ref_dx, ref_dw = [], [], []
    for a, b, g in zip(
        x.flatten(0, 1).unbind(1), w.chunk(4), dy.flatten(0, 1).unbind(1), strict=True
    ):
        ref_y.append((decoded(a) @ decoded(b).T).bfloat16())
        ref_dx.append((decoded(g) @ decoded(b, True)).bfloat16())
        ref_dw.append((decoded(g, True).T @ decoded(a, True)).bfloat16())
    relative("proj.y", y, torch.stack(ref_y, 1).reshape(y.shape))
    relative("proj.dx", dx, torch.stack(ref_dx, 1).reshape(x.shape))
    relative("proj.dw", dw, torch.cat(ref_dw))


def test_indexer_tail_and_batch_isolation():
    # Odd query and key lengths force tail handling. Each batch owns a separate key set.
    query = random_bf16(65, 4, 8, 128)
    key = random_bf16(37, 4, 128)
    coeff = random_bf16(65, 4, 8).float()
    scores = v900_mxfp8.indexer_scores(query, key, coeff)
    refs = []
    for batch in range(4):
        q_ref = decoded(torch.nn.functional.pad(query[:, batch].reshape(-1, 128), (0, 0, 0, 24)))
        k_ref = decoded(torch.nn.functional.pad(key[:, batch], (0, 0, 0, 27)))
        dots = (q_ref[:520] @ k_ref[:37].T).reshape(65, 8, 37).relu()
        refs.append((dots * coeff[:, batch, :, None].cpu()).sum(dim=1))
    relative("indexer.scores", scores, torch.stack(refs))
