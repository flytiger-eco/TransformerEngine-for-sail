# SPDX-License-Identifier: Apache-2.0
"""CPU layout and adapter tests. Device math is checked by test_v900_mxfp8_ss_device."""

import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from transformer_engine.pytorch.deepgemm_backend import (
    availability,
    dispatch,
    env,
    grouped,
    scale_layout,
    transpose,
)
from transformer_engine.pytorch.deepgemm_backend.backends.sail import SailBackend


def _swizzle(sf):
    m, blocks = sf.shape
    return sf.view(m // 128, 4, 32, blocks // 4, 4).permute(0, 3, 2, 1, 4).contiguous()


def _cast(x):
    """Stand in for the cast primitive with distinct bytes for both directions."""
    assert x.ndim == 3 and x.shape[0] == 1 and x.is_contiguous()
    m, n = x.shape[-2:]
    assert m % 128 == n % 128 == 0 and x.dtype == torch.bfloat16
    row = x[0].byte()
    col = (row.T + 1).contiguous()
    return row, col, _swizzle(row[:, ::32]), _swizzle(col[:, ::32])


@pytest.mark.parametrize("shape", [(128, 256), (2, 80, 224), (32, 128), (256, 320)])
def test_cast_layout(shape):
    x = torch.randint(0, 128, shape).bfloat16()
    row, col, sr, sc = transpose.pack(x, _cast)
    m, n = row.shape
    assert torch.equal(row, x.view(m, n).byte())
    assert torch.equal(col, row.T + 1)
    assert torch.equal(scale_layout.unswizzle_128x4(sr, m, n), row[:, ::32])
    assert torch.equal(scale_layout.unswizzle_128x4(sc, n, m), col[:, ::32])
    # Linear discards the row copy before saving this operand for Wgrad.
    t = SimpleNamespace(
        _rowwise_data=None,
        _rowwise_scale_inv=None,
        _columnwise_data=col.T.view(shape),
        _columnwise_scale_inv=sc,
        size=lambda: shape,
        get_metadata=lambda: {"with_gemm_swizzled_scales": True},
    )
    assert dispatch._shape(t) == shape and dispatch._device(t) == x.device
    data, scale = dispatch._mxfp8_operand(t, "columnwise", True, k_major=True)
    assert data.data_ptr() == col.data_ptr() and data.is_contiguous()
    assert scale.data_ptr() == sc.data_ptr() and scale.dtype == torch.int32


@pytest.mark.parametrize("shape", [(64, 31), (33, 128), (0, 128), (128,)])
def test_cast_rejects_incomplete_blocks(shape):
    with pytest.raises(ValueError):
        transpose.pack(torch.empty(shape, dtype=torch.bfloat16), _cast)


def test_native_parameters_keep_compact_scales_and_layout():
    m, n = 256, 384
    data = torch.randint(256, (m, n), dtype=torch.uint8)
    scales = torch.randint(256, (m // 32, n), dtype=torch.uint8)
    t = SimpleNamespace(shape=(m, n), _columnwise_data=data, _columnwise_scale_inv=scales)
    for _ in range(2):
        op, sf = dispatch._mxfp8_operand(t, "columnwise", True, k_major=True)
        assert op.is_contiguous() and torch.equal(op.view(torch.uint8), data.T)
        assert torch.equal(sf.view(torch.uint8).flatten(), _swizzle(scales.T).flatten())
        assert t._columnwise_data is data and t._columnwise_scale_inv is scales
        native, _ = dispatch._mxfp8_operand(t, "columnwise", True)
        assert not native.is_contiguous() and native.data_ptr() == data.data_ptr()
        data.add_(1)
        scales.add_(1)


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("g", [1, 14, 32, 33])
def test_expert_transpose(shared, g):
    m, n = 256, 128
    physical = torch.randint(256, (g, n, m), dtype=torch.uint8)
    weights = []
    for col in physical:
        weights.append(
            SimpleNamespace(
                shape=(m, n),
                _columnwise_data=col.T if shared else col.T.contiguous(),
                _columnwise_scale_inv=torch.randint(256, (m // 32, n), dtype=torch.uint8),
            )
        )
    _, _, data, sf = grouped._extract_weights_columnwise(weights, "mxfp8", {}, True, k_major=True)
    assert torch.equal(data.view(torch.uint8), physical)
    assert (data.data_ptr() == physical.data_ptr()) == shared
    assert data.is_contiguous() and sf.shape == (g, n, m // 128)
    for scale, weight in zip(sf, weights):
        assert torch.equal(
            scale.view(torch.uint8).flatten(), _swizzle(weight._columnwise_scale_inv.T).flatten()
        )


def test_global_activation_has_no_second_scale_permutation():
    rows, width = [128, 384, 256], 256
    col = torch.randint(256, (width, sum(rows)), dtype=torch.uint8)
    sc = torch.randint(256, (sum(rows) // 32, width), dtype=torch.uint8)
    t = SimpleNamespace(
        num_tensors=len(rows),
        logical_shape=(sum(rows), width),
        tensor_shapes=[(r, width) for r in rows],
        columnwise_data=col.flatten(),
        columnwise_scale_inv=sc.flatten(),
        _with_gemm_swizzled_scales=True,
        _global_mxfp8_transpose=True,
    )
    counts, _, data, sf = grouped._global_column(t, {})
    assert counts == rows and data.data_ptr() == col.data_ptr()
    assert sf.data_ptr() == sc.data_ptr() and sf.shape == (width, sum(rows) // 128)
    t._global_mxfp8_transpose = False
    with pytest.raises((grouped._Rejected, RuntimeError)):
        grouped._global_column(t, {})


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("accumulate", [False, True])
def test_main_grad_writeback(packed, accumulate):
    # Nonzero offset catches incorrect as_strided views into larger DDP buckets.
    backing = torch.rand(4, 8, 16)
    out = list(backing[1:].unbind()) if packed else [v.clone() for v in backing[1:]]
    d, writeback = grouped._prepare_k_grouped_out(out, 3, 8, 16, {}, ss=True, accumulate=accumulate)
    assert (writeback is None) == packed
    assert d.dtype == torch.float32
    if accumulate:
        assert torch.equal(d, backing[1:])
    d.fill_(3)
    if writeback is not None:
        for i, dst in enumerate(writeback):
            dst.copy_(d[i])
    assert torch.all(torch.stack(out) == 3) and backing[0].max() <= 1


@pytest.fixture
def ppu_backend():
    old = {k: v for k, v in os.environ.items() if k.startswith("NVTE_DEEPGEMM_")}
    try:
        for key in old:
            os.environ.pop(key)
        os.environ["NVTE_DEEPGEMM_BACKEND"] = "1"
        yield
    finally:
        for key in list(os.environ):
            if key.startswith("NVTE_DEEPGEMM_"):
                os.environ.pop(key)
        os.environ.update(old)


def _dense_ss(layout, a, b, *, out=None, out_dtype=torch.float32, accumulate=False):
    def operand(shape):
        return SimpleNamespace(
            shape=shape,
            _rowwise_data=torch.zeros(shape, dtype=torch.uint8),
            _rowwise_scale_inv=torch.zeros(shape[0], shape[1] // 32, dtype=torch.uint8),
        )

    with (
        patch.object(dispatch, "_e4m3", return_value=True),
        patch.object(transpose, "enabled", return_value=True),
    ):
        return dispatch.try_gemm(
            operand(a),
            operand(b),
            out=out,
            out_dtype=out_dtype,
            quantization_params=None,
            gelu=False,
            gelu_in=None,
            alpha=1.0,
            beta=None,
            accumulate=accumulate,
            layout=layout,
            bias=None,
            grad=layout != "TN",
            ub=None,
            extra_output=None,
            bulk_overlap=False,
        )[0]


@pytest.mark.usefixtures("ppu_backend")
def test_dense_accumulation_requires_existing_output():
    launch = Mock()
    bk = SailBackend(SimpleNamespace(ppu0017_fp8_gemm_nt=launch))
    with patch.object(dispatch, "backend", return_value=bk):
        with pytest.raises(ValueError, match="Accumulation requires an output buffer"):
            _dense_ss("TN", (128, 128), (128, 128), accumulate=True)
        launch.assert_not_called()
        out = torch.ones(128, 128)
        assert _dense_ss("TN", (128, 128), (128, 128), out=out, accumulate=True) is out
        assert launch.call_args.kwargs["c"].data_ptr() == out.data_ptr()


@pytest.mark.usefixtures("ppu_backend")
def test_dense_output_dtype_checked_before_launch():
    launch = Mock()
    bk = SailBackend(SimpleNamespace(ppu0017_fp8_gemm_nt=launch))
    with patch.object(dispatch, "backend", return_value=bk):
        out = torch.ones(128, 128, dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="Output dtype does not match out_dtype"):
            _dense_ss("TN", (128, 128), (128, 128), out=out)
        with pytest.raises(ValueError, match="Unsupported output"):
            _dense_ss("TN", (128, 128), (128, 128), out=out.int(), out_dtype=None)
        launch.assert_not_called()
        fp32 = out.float()
        assert _dense_ss("TN", (128, 128), (128, 128), out=fp32, out_dtype=None) is fp32
        launch.assert_called_once()


@pytest.mark.usefixtures("ppu_backend")
def test_empty_tokens_skip_dense_ss_launch():
    launch = Mock()
    bk = SailBackend(SimpleNamespace(ppu0017_fp8_gemm_nt=launch))
    with patch.object(dispatch, "backend", return_value=bk):
        assert _dense_ss("TN", (128, 256), (0, 256)).shape == (0, 128)
        assert _dense_ss("NN", (128, 256), (0, 128)).shape == (0, 256)
        assert torch.equal(_dense_ss("NT", (0, 256), (0, 128)), torch.zeros(128, 256))
        dw = torch.full((128, 256), 7.0)
        for accumulate in (True, False):
            assert _dense_ss("NT", (0, 256), (0, 128), out=dw, accumulate=accumulate) is dw
            assert torch.all(dw == (7.0 if accumulate else 0.0))
        launch.assert_not_called()


@pytest.mark.usefixtures("ppu_backend")
@pytest.mark.parametrize("vendor", [None, "sail"])
def test_sail_selection_without_vendor_symbols(vendor):
    if vendor is not None:
        os.environ["NVTE_DEEPGEMM_VENDOR"] = vendor
    api = SimpleNamespace(use_deterministic_algorithms=Mock())
    with patch.dict("sys.modules", deep_gemm=api):
        bk = availability._load()
    assert isinstance(bk, SailBackend) and bk.prepacked_te_scales()
    assert not bk.supports(op="nt", dtype="mxfp8", grad=False)
    api.use_deterministic_algorithms.assert_called_once_with(True)


@pytest.mark.usefixtures("ppu_backend")
def test_upstream_selection_with_mixed_symbols():
    os.environ["NVTE_DEEPGEMM_VENDOR"] = "upstream"
    api = SimpleNamespace(acblaslt_gemm_nt=Mock(), ppu0017_fp8_gemm_nt=Mock(), fp8_gemm_nt=Mock())
    with (
        patch.dict("sys.modules", deep_gemm=api),
        patch.object(torch.cuda, "is_available", return_value=True),
        patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
    ):
        bk = availability._load()
    assert bk.name == "upstream" and not bk.prepacked_te_scales()
    operand = (torch.empty(32, 32), torch.empty(32, 1))
    bk.gemm(op="nt", dtype="mxfp8", a=operand, b=operand, out=torch.empty(32, 32), accumulate=False)
    api.fp8_gemm_nt.assert_called_once()
    api.ppu0017_fp8_gemm_nt.assert_not_called()
    os.environ["NVTE_DEEPGEMM_PREPACKED_SCALES"] = "1"
    assert bk.prepacked_te_scales()


@pytest.mark.usefixtures("ppu_backend")
@pytest.mark.parametrize("vendor", ["", "auto", "ppu", "nvidia", "SAIL", "invalid", " sail "])
def test_invalid_vendor_is_rejected(vendor):
    os.environ["NVTE_DEEPGEMM_VENDOR"] = vendor
    with pytest.raises(ValueError, match="NVTE_DEEPGEMM_VENDOR must be 'sail' or 'upstream'"):
        availability._load()


@pytest.mark.usefixtures("ppu_backend")
def test_invalid_vendor_does_not_poison_cache_or_fall_back():
    inputs = [torch.empty(32, 32, dtype=torch.bfloat16)]
    with (
        patch.object(availability, "_backend", None),
        patch.object(availability, "_checked", False),
        patch.dict("sys.modules", deep_gemm=SimpleNamespace()),
    ):
        os.environ["NVTE_DEEPGEMM_VENDOR"] = "invalid"
        with pytest.raises(env.InvalidVendorError):
            availability.backend()
        with pytest.raises(env.InvalidVendorError):
            grouped.try_grouped_gemm(inputs, inputs, inputs)
        del os.environ["NVTE_DEEPGEMM_VENDOR"]
        assert availability.vendor() == "sail"


@pytest.mark.usefixtures("ppu_backend")
@pytest.mark.parametrize("capability", [(9, 0), None])
def test_unsupported_upstream_device_does_not_switch_adapters(capability):
    os.environ["NVTE_DEEPGEMM_VENDOR"] = "upstream"
    with (
        patch.dict("sys.modules", deep_gemm=SimpleNamespace()),
        patch.object(torch.cuda, "is_available", return_value=capability is not None),
        patch.object(torch.cuda, "get_device_capability", return_value=capability),
    ):
        assert availability._load() is None


@pytest.mark.usefixtures("ppu_backend")
@pytest.mark.parametrize("mode", [None, "auto", "1", "0"])
def test_ss_mode(mode):
    if mode is not None:
        os.environ["NVTE_DEEPGEMM_TRANSPOSE_SS"] = mode
    bk = SailBackend(SimpleNamespace(ppu0017_fp8_gemm_nt=Mock()))
    for grad in (True, False):
        assert bk.supports(op="nt", dtype="mxfp8", grad=grad) == (mode != "0")
        assert not bk.supports(op="tn", dtype="mxfp8", grad=grad)
    assert bk.supports(op="nt", dtype="bf16", grad=False)
    assert not bk.supports(op="nt", dtype="bf16", grad=True)
    assert not bk.supports_grouped(layout="TN", dtype="mxfp8")
    assert not bk.supports_grouped(layout="NT", dtype="mxfp8")
    if mode == "1":
        with pytest.raises(RuntimeError, match="V900"):
            transpose.unavailable("V900")
    else:
        assert not transpose.unavailable("V900")


@pytest.mark.usefixtures("ppu_backend")
@pytest.mark.parametrize("gate", ["BACKEND", "MXFP8", "PREPACKED_SCALES", "GROUPED"])
def test_ss_respects_existing_gates(gate):
    os.environ["NVTE_DEEPGEMM_" + gate] = "0"
    bk = SailBackend(SimpleNamespace(ppu0017_fp8_gemm_nt=Mock()))
    assert bk.supports(op="nt", dtype="mxfp8", grad=False) == (gate == "GROUPED")
    if gate != "PREPACKED_SCALES":
        assert not transpose.enabled(grouped=True)
    if gate in ("BACKEND", "MXFP8"):
        assert not transpose.enabled()
        os.environ["NVTE_DEEPGEMM_TRANSPOSE_SS"] = "1"
        assert not env.transpose_ss(explicit=True)


@pytest.mark.usefixtures("ppu_backend")
def test_no_backend_by_default():
    del os.environ["NVTE_DEEPGEMM_BACKEND"]
    assert not env.enabled() and not transpose.enabled() and not transpose.enabled(grouped=True)


@pytest.mark.parametrize(
    "rows,valid", [([], False), ([0, 0], False), ([128, 0, 256], True), ([64, 192], False)]
)
def test_ss_expert_splits(rows, valid):
    assert transpose.valid_splits(rows) == valid


def test_ss_preflight_keeps_deferred_main_grad_lazy():
    class Deferred:
        @property
        def main_grad(self):
            raise AssertionError("premature main_grad access")

    grad = torch.empty(128, 256, dtype=torch.float32)
    assert transpose.valid_main_grads([Deferred(), SimpleNamespace(main_grad=grad)])
    assert transpose.valid_main_grads(
        [SimpleNamespace(main_grad=SimpleNamespace(rowwise_data=grad))]
    )
    for invalid in (grad.bfloat16(), grad.T):
        assert not transpose.valid_main_grads([SimpleNamespace(main_grad=invalid)])


@pytest.mark.usefixtures("ppu_backend")
def test_ppu_default_launch_contract():
    api = SimpleNamespace(
        ppu0017_fp8_gemm_nt=Mock(),
        m_grouped_fp8_fp4_gemm_nt_contiguous=Mock(),
        k_grouped_fp8_gemm_nt_contiguous=Mock(),
    )
    bk = SailBackend(api)
    assert bk.supports(op="nt", dtype="mxfp8", grad=False)
    assert bk.supports(op="nt", dtype="bf16", grad=False)
    assert not env.grouped_force_path() and not env.transpose_ss(explicit=True)
    assert not SailBackend(None).supports(op="nt", dtype="mxfp8", grad=False)

    def pair(*shape):
        return (
            torch.empty(shape, dtype=torch.float8_e4m3fn),
            torch.empty((*shape[:-1], shape[-1] // 128), dtype=torch.int32),
        )

    rows = [128, 0, 256]
    counts = torch.tensor(rows)
    out = torch.empty(sum(rows), 128, dtype=torch.bfloat16)
    bk.gemm(
        op="nt", dtype="mxfp8", a=pair(sum(rows), 256), b=pair(128, 256), out=out, accumulate=False
    )
    assert api.ppu0017_fp8_gemm_nt.call_args.kwargs == dict(recipe=(1, 1, 32), c=None)
    for layout in ("TN", "NN"):
        bk.grouped_gemm(
            layout=layout,
            dtype="mxfp8",
            a=pair(sum(rows), 256),
            b=pair(3, 128, 256),
            out=out,
            grouped_layout=(rows, counts),
            accumulate=False,
        )
        call = api.m_grouped_fp8_fp4_gemm_nt_contiguous.call_args
        assert call.kwargs == dict(recipe=(1, 1, 32), use_psum_layout=False)
        assert call.args[3].dtype == torch.int32
        assert call.args[3].tolist() == [0] * 128 + [2] * 256
    dw = torch.empty(3, 128, 256)
    for accumulate in (False, True):
        bk.grouped_gemm(
            layout="NT",
            dtype="mxfp8",
            a=pair(128, sum(rows)),
            b=pair(256, sum(rows)),
            out=dw,
            grouped_layout=(rows, counts),
            accumulate=accumulate,
        )
        call = api.k_grouped_fp8_gemm_nt_contiguous.call_args
        assert call.args[3] == rows and call.args[4].tolist() == rows
        assert call.args[4].dtype == torch.int32 and call.args[5] is (dw if accumulate else None)
        assert call.kwargs == dict(recipe=(1, 1, 32), use_psum_layout=False)


@pytest.mark.parametrize("bad", ["data", "scale", "dtype"])
def test_bad_operands_fail_before_launch(bad):
    a = torch.empty(128, 256, dtype=torch.float8_e4m3fn)
    s = torch.empty(128, 2, dtype=torch.int32)
    pair = {"data": (a.t(), s), "scale": (a, s.float()), "dtype": (a.view(torch.uint8), s)}
    with pytest.raises(ValueError, match="K-major"):
        SailBackend._check_operands((a, s), pair[bad], torch.empty(128, 128))


@pytest.mark.parametrize("columnwise", [True, False])
def test_batched_experts_reuse_swizzled_buffers(columnwise):
    g, m, n = 3, 256, 128
    data = torch.randint(256, (g, n, m) if columnwise else (g, m, n), dtype=torch.uint8)
    sf = torch.randint(256, (g, m // 32, n) if columnwise else (g, m, n // 32), dtype=torch.uint8)
    weights = [
        SimpleNamespace(
            _columnwise_data=d.T,
            _columnwise_scale_inv=s,
            _rowwise_data=d,
            _rowwise_scale_inv=s,
            _with_gemm_swizzled_scales=True,
        )
        for d, s in zip(data, sf)
    ]
    _, _, out, scales = grouped._ss_weights(weights, [m] * g, n, columnwise, {})
    assert out.data_ptr() == data.data_ptr()
    assert scales.data_ptr() == sf.data_ptr()
    assert out.shape == data.shape
    assert scales.shape == (g, data.size(1), data.size(2) // 128)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_dual_cast_never_changes_source_dtype(dtype):
    with pytest.raises(ValueError, match="BF16"):
        transpose.pack(torch.ones(128, 256, dtype=dtype), _cast)
