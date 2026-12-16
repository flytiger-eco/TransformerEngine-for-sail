"""Compare the V900 Triton path with independently decoded MXFP8 operands."""

from collections import Counter

import pytest
import torch

import transformer_engine_torch as tex
from transformer_engine.pytorch.cpp_extensions import v900_mxfp8
from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
from transformer_engine.pytorch.tensor.mxfp8_tensor import MXFP8Quantizer
from transformer_engine.pytorch.utils import is_ppu_device


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not is_ppu_device()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires V900",
)


@pytest.fixture(autouse=True)
def _enable_v900(monkeypatch):
    monkeypatch.setenv("NVTE_V900_TRITON_MXFP8", "1")
    monkeypatch.setattr(v900_mxfp8, "calls", Counter())
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(401)
        yield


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
    q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    return decode(q(x.detach().contiguous()), col).cpu()


def test_dense_forward_dgrad_wgrad():
    for m, n, k in ((8192, 128, 256), (288, 96, 160), (128, 64, 128)):
        x, w, dy = [
            torch.randn(*s, device="cuda", dtype=torch.bfloat16) for s in ((m, k), (n, k), (m, n))
        ]
        q = MXFP8Quantizer(tex.DType.kFloat8E4M3, rowwise=True, columnwise=True)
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
