# SPDX-License-Identifier: Apache-2.0
"""Exercise V900 MXFP8 SS through real TE modules and their autograd functions."""

import os

import pytest
import torch


@pytest.fixture
def v900():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires V900")

    import transformer_engine.pytorch as te
    from transformer_engine.pytorch.utils import is_ppu_device

    if not is_ppu_device():
        pytest.skip("requires V900")
    from transformer_engine.pytorch.deepgemm_backend import availability

    # Exercise the default route without forcing SS, strict or grouped dispatch.
    old = {k: v for k, v in os.environ.items() if k.startswith("NVTE_DEEPGEMM_")}
    try:
        for key in old:
            os.environ.pop(key)
        os.environ["NVTE_DEEPGEMM_BACKEND"] = "1"
        assert availability.vendor() == "sail", "V900 SS tests require DeepGEMM-for-sail"
        yield te
    finally:
        os.environ.pop("NVTE_DEEPGEMM_BACKEND", None)
        os.environ.pop("NVTE_DEEPGEMM_TRANSPOSE_SS", None)
        os.environ.update(old)


def test_default_and_opt_out(v900):
    """Check the automatic grouped path without GROUPED_FORCE_PATH."""
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.deepgemm_backend import grouped, transpose

    recipe = MXFP8BlockScaling()
    assert transpose.enabled()
    assert grouped.grouped_path_supported(recipe, torch.bfloat16)
    os.environ["NVTE_DEEPGEMM_TRANSPOSE_SS"] = "0"
    assert not transpose.enabled()
    assert not grouped.grouped_path_supported(recipe, torch.bfloat16)


def test_private_buffers_require_e4m3_backward(v900):
    """HYBRID training has an E4M3 forward and an E5M2 backward."""
    from transformer_engine.pytorch.module.base import can_transpose_mxfp8

    e4m3 = v900.MXFP8Quantizer(v900.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    e5m2 = v900.MXFP8Quantizer(v900.DType.kFloat8E5M2, rowwise=True, columnwise=True)
    assert can_transpose_mxfp8(e4m3, False, False)
    assert not can_transpose_mxfp8(e5m2, False, False)
    assert not can_transpose_mxfp8(e4m3, True, False)
    assert not can_transpose_mxfp8(e4m3, False, True)


@torch.no_grad()
def _decode(te, x):
    """Use TE's ordinary compact scales, independent of the SS packing code."""
    q = te.MXFP8Quantizer(te.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    q.optimize_for_gemm = False
    t = q(x.contiguous())
    assert not t._with_gemm_swizzled_scales
    m, n = x.shape
    sr = t._rowwise_scale_inv[:m, : n // 32].cpu().repeat_interleave(32, 1)
    sc = t._columnwise_scale_inv[: m // 32, :n].cpu().repeat_interleave(32, 0)
    row = t._rowwise_data.cpu().view(torch.float8_e4m3fn).float() * torch.exp2(sr.float() - 127)
    col = t._columnwise_data.cpu().view(torch.float8_e4m3fn).float() * torch.exp2(sc.float() - 127)
    return row, col


def _check(got, ref):
    assert got.shape == ref.shape and got.dtype == ref.dtype
    error = (got.detach().float().cpu() - ref.float()).norm() / ref.float().norm()
    assert error < (1e-3 if ref.dtype == torch.float32 else 6e-3), error


@pytest.mark.parametrize("primary", [False, True], ids=["cached-bf16", "mxfp8-param"])
@pytest.mark.parametrize(
    "rows,width,save_input",
    [
        ([256], 256, False),
        ([256], 320, True),
        ([256], 96, False),
        ([128, 384, 256], 256, False),
        ([128] * 33, 128, False),
    ],
    ids=["dense", "dense-saved-input-tail", "dense-small-tail", "grouped", "grouped-multi-batch"],
)
def test_ss_training(v900, primary, rows, width, save_input):
    """Check overwrite, accumulation and refresh against three independent CPU GEMMs."""
    from transformer_engine.common.recipe import Format, MXFP8BlockScaling
    from transformer_engine.pytorch.deepgemm_backend import dispatch

    te = v900
    rng = torch.Generator(device="cuda").manual_seed(221)

    def sample(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.bfloat16, device="cuda")

    recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
    grouped = len(rows) > 1
    k = 512
    opts = dict(params_dtype=torch.bfloat16, bias=False, fuse_wgrad_accumulation=True)
    with te.quantized_model_init(enabled=primary, recipe=recipe):
        if grouped:
            layer = te.GroupedLinear(len(rows), k, width, **opts)
            params = [getattr(layer, f"weight{i}") for i in range(len(rows))]
            hits = {f"grouped_mxfp8_{layout}": 1 for layout in ("tn", "nn", "nt")}
        else:
            layer = te.Linear(k, width, save_original_input=save_input, **opts)
            params = [layer.weight]
            hits = {"mxfp8": 3}

    # Cover both disjoint FP32 destinations and one packed gradient allocation.
    buf = torch.empty(len(rows), width, k, dtype=torch.float32, device="cuda")
    for param, grad in zip(params, buf):
        param.main_grad = grad if primary else torch.empty_like(grad)
    splits = (torch.tensor(rows, device="cuda" if primary else "cpu"),) if grouped else ()
    cached = None

    for first in (True, False, True):
        if first:
            weights = []
            expected_dw = torch.zeros(buf.shape, dtype=torch.float32, device="cpu")
            with torch.no_grad():
                for param in params:
                    w = sample(width, k)
                    if primary:
                        param.quantize_(w)
                    else:
                        param.copy_(w)
                    param.main_grad.fill_(float("nan"))
                    weights.append(_decode(te, w))

        x, dy = sample(sum(rows), k), sample(sum(rows), width)
        ys, dxs = [], []
        for i, (xi, gi) in enumerate(zip(x.split(rows), dy.split(rows))):
            xr, xc = _decode(te, xi)
            gr, gc = _decode(te, gi)
            wr, wc = weights[i]
            ys.append(xr @ wr.T)
            dxs.append(gr @ wc)
            expected_dw[i].add_(gc.T @ xc)

        before = {key: dispatch.STATS.get(key, 0) for key in hits}
        x.requires_grad_()
        with te.autocast(enabled=True, recipe=recipe):
            y = layer(x, *splits, is_first_microbatch=first)
        y.backward(dy)
        for key, count in hits.items():
            assert dispatch.STATS.get(key, 0) - before[key] == count, key
        if not primary:
            cols = [ws._columnwise_data for ws in layer._fp8_workspaces.values()]
            assert len(cols) == len(rows) and all(c.t().is_contiguous() for c in cols)
            if not first:
                assert [c.data_ptr() for c in cols] == cached
            cached = [c.data_ptr() for c in cols]
        _check(y, torch.cat(ys).bfloat16())
        _check(x.grad, torch.cat(dxs).bfloat16())
        for param, dw in zip(params, expected_dw):
            _check(param.main_grad, dw)
            if primary:
                assert param._columnwise_data.is_contiguous()
                assert not param._with_gemm_swizzled_scales


@pytest.mark.parametrize("cache", [False, True])
def test_private_column_cannot_fall_back_after_opt_out(v900, cache):
    from transformer_engine.pytorch.cpp_extensions.gemm import general_gemm
    from transformer_engine.pytorch.deepgemm_backend import transpose

    q = v900.MXFP8Quantizer(v900.DType.kFloat8E4M3, rowwise=True, columnwise=True)
    x = torch.ones(128, 256, dtype=torch.bfloat16, device="cuda")
    w = transpose.quantize(x, q, cache=cache)
    dy = transpose.quantize(x.T.contiguous(), q)
    os.environ["NVTE_DEEPGEMM_TRANSPOSE_SS"] = "0"
    with pytest.raises(RuntimeError, match="V900 SS cannot fall back"):
        general_gemm(w, dy, layout="NN", grad=True)


def test_empty_linear_microbatches(v900):
    """An empty Dgrad must also work with a cached transposed weight."""
    from transformer_engine.common.recipe import Format, MXFP8BlockScaling

    recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
    layer = v900.Linear(
        512, 256, params_dtype=torch.bfloat16, bias=False, fuse_wgrad_accumulation=True
    )
    layer.weight.main_grad = torch.empty_like(layer.weight, dtype=torch.float32)
    for first in (True, False):
        layer.weight.main_grad.fill_(7)
        x = torch.empty(0, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with v900.autocast(enabled=True, recipe=recipe):
            y = layer(x, is_first_microbatch=first)
        assert y.shape == (0, 256)
        y.backward(torch.empty_like(y))
        assert x.grad.shape == x.shape
        assert torch.all(layer.weight.main_grad == (0 if first else 7))


def test_ss_fused_rmsnorm_linear(v900):
    """Compare the same quantized RMSNorm output in native TE and SS training."""
    from transformer_engine.common.recipe import Format, MXFP8BlockScaling
    from transformer_engine.pytorch.deepgemm_backend import dispatch

    te = v900
    recipe = MXFP8BlockScaling(fp8_format=Format.E4M3)
    layer = te.LayerNormLinear(
        512,
        256,
        normalization="RMSNorm",
        bias=False,
        params_dtype=torch.bfloat16,
        fuse_wgrad_accumulation=True,
    )
    rng = torch.Generator(device="cuda").manual_seed(53)
    data = torch.randn(2, 128, 512, generator=rng, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(2, 128, 256, generator=rng, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        layer.weight.normal_(0.0, 0.02, generator=rng)

    def run(enabled):
        os.environ["NVTE_DEEPGEMM_BACKEND"] = str(int(enabled))
        x = data.clone().requires_grad_()
        layer.zero_grad(set_to_none=True)
        layer.weight.main_grad = torch.full_like(layer.weight, float("nan"), dtype=torch.float32)
        before = dispatch.STATS["mxfp8"]
        with te.autocast(enabled=True, recipe=recipe):
            y = layer(x, is_first_microbatch=True)
        y.backward(dy.clone())
        assert dispatch.STATS["mxfp8"] - before == (3 if enabled else 0)
        return y.detach(), x.grad, layer.weight.main_grad, layer.layer_norm_weight.grad

    reference = run(False)
    actual = run(True)
    for got, ref in zip(actual, reference):
        _check(got, ref.cpu())
