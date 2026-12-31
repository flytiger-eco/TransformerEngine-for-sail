"""Chunk pipeline using original BF16 expert Parameters and FP32 main_grad."""
from contextlib import nullcontext
from functools import lru_cache
import os
import torch
import torch.distributed as dist
from torch.autograd.function import once_differentiable
from .zero_cta_route import CONTIGUOUS_PACKET_ALIGNMENT, extension, pack_compact, unpack_compact
from . import blockscale_fp8, fused_ops
from .pipelined import comm_stream, enqueue, expert_wgrad, gemm, pointers

def _wire_scale_bytes():
    scale_format = os.environ.get("MEGA_MOE_FP8_TOKEN_SCALE_FORMAT", "fp32")
    try:
        return {"fp32": 4, "ue8m0": 1, "bf16": 2}[scale_format]
    except KeyError:
        raise ValueError(f"Unknown per-token FP8 scale format: {scale_format}") from None


def enqueue_compact_dy(dy, send_offsets, workspace, chunks, main, comm, coalesced=False,
                       cast=(), live_counts=None, fp8_wire=False):
    lanes = int(os.environ.get("MEGA_MOE_FP8_FUSED_DY_LANES", "0")) if fp8_wire else 0
    row_bytes = dy.size(1) * 2
    if fp8_wire:
        row_bytes = dy.size(1) + (dy.size(1) // 128 * _wire_scale_bytes())

    def exchange(chunk):
        annotation = torch.profiler.record_function("MoE dY exchange") if torch.autograd._profiler_enabled() else nullcontext()
        with annotation:
            if live_counts is not None:
                return workspace.exchange_prefix(chunk, live_counts, row_bytes, comm, role="dy")
            return workspace.exchange(chunk, comm)

    main.wait_event(workspace.reusable)
    if fp8_wire:
        if not lanes:
            dy = blockscale_fp8.extension().encode_wire(dy)
        if cast:
            if os.environ.get("MEGA_MOE_FP8_ROUTER_VECTOR_CAST") == "1":
                blockscale_fp8.extension().router_cast_fp32(*cast)
            else:
                cast[1].copy_(cast[0])
            cast = ()

    def pack_dy(chunk=-1, cast=()):
        if lanes:
            blockscale_fp8.extension().encode_wire_into_packets(
                dy, send_offsets, workspace.outgoing, lanes, chunk,
            )
        else:
            extension().pack_compact_dy(dy, send_offsets, workspace.outgoing, *cast, chunk=chunk)

    if chunks == 2 and not coalesced and os.environ.get("MEGA_MOE_SPLIT_DY_PACK") == "1":
        pack_dy(chunk=0)
        comm.wait_stream(main)
        first = exchange(0)
        pack_dy(chunk=1, cast=cast)
        comm.wait_stream(main)
        return [first, exchange(1)]
    pack_dy(cast=cast)
    comm.wait_stream(main)
    if coalesced:
        return [workspace.exchange_coalesced(comm)] * chunks
    return [exchange(chunk) for chunk in range(chunks)]



class _ExpertInputRelay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value):
        return value

    @staticmethod
    def backward(ctx, gradient):
        # The producer on this stream has already enqueued the dX reduction.
        return gradient


def relay_expert_input(x):
    with torch.cuda.stream(comm_stream(x.device)):
        return _ExpertInputRelay.apply(x)


class SharedOverlapSchedule:
    def __init__(self):
        self.final_fc2_ready = None
        self.on_first_dispatch = None
        self.on_count_wait = None
        self.on_dispatch_enqueued = None
        self.shared_for_sum = None
        self.dispatch_workspace = None
        self.events = None
        self.router_projection = None
        self.early_probability = False
        self.delayed_shared_wgrad = None
        self.deferred_input = None
        self.router_projection_stage = None

    def launch_shared_and_aux(self):
        launch = self.on_first_dispatch
        self.on_first_dispatch = None
        if launch is not None:
            launch()

    def start_backward_dispatch(self, gradient):
        workspace, send_offsets, chunks, hidden, coalesced, live_counts, fp8_wire = self.dispatch_workspace
        dy = gradient.reshape(-1, hidden).contiguous()
        main = torch.cuda.current_stream(dy.device)
        cast = ()
        if (
            self.router_projection is not None and self.router_projection_stage == "fused_dispatch"
            and self.router_projection.needs_fp32_input and dy.size(-1) == 2048 and send_offsets.size(-1) == 8
        ):
            cast = self.router_projection.allocate_for_dispatch()
        placement = os.environ.get("MEGA_MOE_DY_PREPARE_STREAM")
        if placement not in (None, "pack", "all"):
            raise ValueError("Invalid dY producer stream placement")
        producer = _dy_producer_stream(dy.device) if placement else main
        if placement:
            # Batched copies wait for producer readiness. The gradient
            # returned to autograd remains ready on the original stream.
            producer.wait_event(main.record_event())
            dy.record_stream(producer)
            send_offsets.record_stream(producer)
        with torch.cuda.stream(producer):
            cast_during_copy = (
                bool(cast) and fp8_wire and os.environ.get("MEGA_MOE_FP8_ROUTER_CAST_WITH_COPY") == "1"
            )
            self.events = enqueue_compact_dy(
                dy, send_offsets, workspace, chunks, producer, comm_stream(dy.device), coalesced,
                () if cast_during_copy else cast, live_counts, fp8_wire,
            )
            if cast_during_copy:
                self.router_projection.cast_during_copy(cast, producer)
            elif placement and cast:
                for value in cast:
                    value.record_stream(producer)
                self.router_projection.ready = producer.record_event()
            if self.router_projection is not None and self.router_projection_stage == "dispatch":
                self.router_projection.prepare()
        return gradient


@lru_cache(None)
def _weight_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _forward_scale_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _dy_producer_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _dy_wgrad_pack_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _routed_dx_stream(device, priority):
    return torch.cuda.Stream(device=device, priority=priority)


@lru_cache(None)
def _probability_stream(device):
    return torch.cuda.Stream(device=device)


@lru_cache(None)
def _dy_unpack_stream(device):
    return torch.cuda.Stream(device=device)


def _expert_weight_gradients(weights):
    from transformer_engine.pytorch.module import base

    # Newer TE releases let MCore consume main_grad directly. Match the
    # installed GroupedLinear hook contract after the side stream completes.
    get_dummy_wgrad = getattr(base, "get_dummy_wgrad", None)
    if get_dummy_wgrad is None:
        from transformer_engine.pytorch.module.grouped_linear import _finish_wgrad

        return [_finish_wgrad(weight, None, True) for weight in weights]

    gradients = []
    # TE shares the backing storage of all dummy gradients of a shape. The
    # entire tuple is returned before any AccumulateGrad node can consume it.
    # Initialize each required zero buffer once and preserve the TE views.
    coalesce_zeros = os.environ.get("MEGA_MOE_COALESCE_DUMMY_WGRAD_ZERO") == "1"
    initialized = set()
    for parameter in weights:
        assert hasattr(parameter, "grad_added_to_main_grad")
        parameter.grad_added_to_main_grad = True
        shape = tuple(parameter.shape)
        zero = getattr(parameter, "zero_out_wgrad", False)
        if coalesce_zeros and zero:
            key = (shape, parameter.dtype, parameter.device)
            zero = key not in initialized
            initialized.add(key)
        gradients.append(get_dummy_wgrad(list(shape), parameter.dtype, zero=zero))
    return gradients


class _ExpertWeightGate(torch.autograd.Function):
    """Make the expert parameter gradients depend on the wgrad stream."""

    @staticmethod
    def forward(ctx, *weights):
        ctx.save_for_backward(*weights)
        return weights[0].new_empty(())

    @staticmethod
    @once_differentiable
    def backward(ctx, unused_gradient):
        # Autograd runs here on the stream where the gate was created.
        # That stream has already enqueued all writes to expert main_grad.
        return tuple(_expert_weight_gradients(ctx.saved_tensors))


def expert_weight_gate(weights):
    if os.environ.get("MEGA_MOE_SIDE_STREAM_WGRAD") != "1" or not torch.is_grad_enabled():
        return None
    if os.environ.get("MEGA_MOE_SEGMENTED_WGRAD") != "1":
        raise ValueError("Side-stream expert wgrad requires segmented accumulation")
    with torch.cuda.stream(_weight_stream(weights[0].device)):
        return _ExpertWeightGate.apply(*weights)


class DirectPipelinedExperts(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,ids,p,group,capacity,chunks,experts,schedule,weight_gate,*weights):
        from turbox.liger_kernel.ppu_swiglu import swiglu_forward
        peers=dist.get_world_size(group)
        assert len(weights)==experts*2 and all(w.dtype==torch.bfloat16 and w.is_contiguous() and hasattr(w,'main_grad') for w in weights)
        w1,w2=weights[:experts],weights[experts:]
        assert all(w.dim()==2 and w.shape==w1[0].shape for w in w1) and all(w.dim()==2 and w.shape==w2[0].shape for w in w2)
        save_h=os.environ.get("MEGA_MOE_SAVE_H","0")=="1"
        fused_return=os.environ.get("MEGA_MOE_FUSED_RETURN","0")=="1"
        reuse_inverse=fused_return and os.environ.get('MEGA_MOE_REUSE_INVERSE','0')=='1'
        fused_pointwise=os.environ.get('MEGA_MOE_FUSED_POINTWISE','0')=='1'
        if fused_pointwise and save_h:raise ValueError('Fused recomputation requires SAVE_H=0')
        token_capacity = int(os.environ.get("MEGA_MOE_COMPACT_TOKEN_CAPACITY", "0"))
        routes_per_peer = capacity // chunks
        size = peers * routes_per_peer
        main = torch.cuda.current_stream(x.device)
        comm = comm_stream(x.device)
        zero_cta = os.environ.get("MEGA_MOE_PCCL_ZERO_CTA", "0") == "1"
        compact_dy = os.environ.get("MEGA_MOE_COMPACT_DY", "0") == "1"
        zero_cta_forward_return = os.environ.get("MEGA_MOE_ZERO_CTA_FORWARD_RETURN") == "1"
        sendrecv_chunk = int(os.environ.get("MEGA_MOE_FORWARD_SENDRECV_CHUNK", "-1"))
        if sendrecv_chunk != -1 and (not zero_cta_forward_return or not 0 <= sendrecv_chunk < chunks):
            raise ValueError("Hybrid return requires a valid chunk and registered forward returns")
        if zero_cta_forward_return and (not zero_cta or not fused_return):
            raise ValueError("Zero-CTA forward return requires registered dispatch and FC2 scatter")
        if schedule is not None and not (compact_dy and zero_cta_forward_return):
            raise ValueError("Shared overlap schedule requires all-Zero-CTA compact transport")
        coalesced_backward = os.environ.get("MEGA_MOE_COALESCED_BACKWARD") == "1"
        zero_cta_grad_return = os.environ.get("MEGA_MOE_ZERO_CTA_GRADIENT_RETURN") == "1"
        fp8 = blockscale_fp8.enabled()
        bf16_backward = fp8 and os.environ.get("MEGA_MOE_FP8_BF16_BACKWARD") == "1"
        fp8_backward = fp8 and not bf16_backward
        wgrad_precision = "bf16" if bf16_backward else os.environ.get("MEGA_MOE_FP8_WGRAD", "fp8")
        if fp8 and wgrad_precision not in ("fp8", "bf16"):
            raise ValueError("MEGA_MOE_FP8_WGRAD must be fp8 or bf16")
        if fp8 and (chunks != 2 or coalesced_backward or os.environ.get("MEGA_MOE_SEGMENTED_WGRAD") != "1"):
            raise ValueError("Blockscale FP8 requires split backward and deferred wgrad")
        fp8_scatter = fp8 and fused_return and os.environ.get("MEGA_MOE_FP8_FUSE_SCATTER") == "1"
        reuse_inverse = reuse_inverse and (not fp8 or fp8_scatter)
        if fp8 and torch.cuda.is_current_stream_capturing():
            raise ValueError("Blockscale FP8 live slots require eager execution")
        if coalesced_backward and not (
            chunks == 2 and compact_dy and zero_cta_forward_return and zero_cta_grad_return and reuse_inverse
        ):
            raise ValueError("Coalesced backward requires two all-Zero-CTA forward chunks and a validated inverse")
        if compact_dy and not zero_cta:
            raise ValueError("Compact dY requires the registered Zero-CTA workspace")
        return_workspace = None
        stride = x.shape[1] * 2 + 16
        dy_source_offsets = []
        live_dispatch = os.environ.get("MEGA_MOE_LIVE_DISPATCH") == "1"
        host_live = os.environ.get("MEGA_MOE_HOST_LIVE_DISPATCH") == "1"
        fused_host = host_live and os.environ.get("MEGA_MOE_FUSED_HOST_PACK") == "1"
        live_dy = os.environ.get("MEGA_MOE_PCCL_LIVE_DY") == "1"
        live_returns = os.environ.get("MEGA_MOE_PCCL_LIVE_RETURN") == "1"
        live_forward_return = live_returns or os.environ.get("MEGA_MOE_PCCL_LIVE_FORWARD_RETURN") == "1"
        live_grad_return = live_returns or os.environ.get("MEGA_MOE_PCCL_LIVE_GRAD_RETURN") == "1"
        if (live_dy or live_forward_return or live_grad_return) and (
            not host_live or coalesced_backward or os.environ.get("MEGA_MOE_PCCL_VENDOR_BATCH") != "1"
        ):
            raise ValueError("Live dY and returns require eager host counts, split chunks and PCCL batches")
        if live_dy and not compact_dy:
            raise ValueError("Live dY requires compact gradient dispatch")
        if live_forward_return and (not zero_cta_forward_return or sendrecv_chunk != -1):
            raise ValueError("Live forward returns require Zero-CTA forward returns")
        if live_grad_return and not zero_cta_grad_return:
            raise ValueError("Live gradient returns require Zero-CTA gradient returns")
        live_counts = None
        contiguous_live = os.environ.get("MEGA_MOE_PCCL_CONTIGUOUS_LIVE") == "1"
        planned_live = os.environ.get("MEGA_MOE_PCCL_PLAN_CONTIGUOUS") == "1"
        native_counts = os.environ.get("MEGA_MOE_PCCL_NATIVE_COUNTS") == "1"
        block_plan = os.environ.get("MEGA_MOE_PCCL_BLOCK_PLAN") == "1"
        if block_plan and not planned_live:
            raise ValueError("Block planning requires planned contiguous packets")
        if native_counts and not planned_live:
            raise ValueError("Native count readback requires planned contiguous packets")
        if planned_live and not (contiguous_live and fused_host):
            raise ValueError("Planned live packets require contiguous host live dispatch")
        if contiguous_live and not fused_host:
            raise ValueError("Contiguous live packets require fused host packing")
        shared_live_placement = os.environ.get("MEGA_MOE_LIVE_SHARED_PLACEMENT")
        if shared_live_placement not in (None, "pack", "counts", "shared_counts"):
            raise ValueError("Live shared placement must be pack, counts, or shared_counts")
        if shared_live_placement is not None and (not fused_host or schedule is None):
            raise ValueError("Live shared placement requires fused live packets and a shared overlap schedule")
        early_mode = os.environ.get("MEGA_MOE_PCCL_EARLY_READY")
        early_ready = early_mode in ("1", "first")
        if early_ready and not fused_host:
            raise ValueError("Early receive readiness requires fused host live dispatch")
        if host_live and (live_dispatch or torch.cuda.is_current_stream_capturing()):
            raise ValueError("Host live-slot dispatch requires eager execution and exclusive transport")
        if (live_dispatch or host_live) and not zero_cta:
            raise ValueError("Live dispatch requires a registered PCCL workspace")
        fp8_wire = fp8 and os.environ.get("MEGA_MOE_FP8_WIRE") == "1"
        fp8_wire_dy = fp8_wire and os.environ.get("MEGA_MOE_FP8_WIRE_DY", "1") == "1"
        compressed_wgrad = fp8 and os.environ.get("MEGA_MOE_FP8_WGRAD_COMPRESSED_INPUTS") == "1"
        if compressed_wgrad and (
            not fp8_wire or wgrad_precision != "fp8"
            or (not fp8_wire_dy and os.environ.get("MEGA_MOE_FP8_TOKEN_WGRAD_PREPACK") != "x")
        ):
            raise ValueError("Compressed wgrad inputs require FP8 X wire and serial packing with FP8 dY or cached X")
        fp8_unpack = fp8_wire or (fp8 and os.environ.get("MEGA_MOE_FP8_FUSE_UNPACK") == "1")
        if fp8_wire and not (planned_live and compact_dy and live_dy and early_ready):
            raise ValueError("FP8 wire requires planned live dispatch and live compact dY")
        if fp8 and any(os.environ.get(option) == "1" for option in (
            "MEGA_MOE_FP8_SHARED_PANEL_SCALES", "MEGA_MOE_FP8_COMPACT_WIRE",
            "MEGA_MOE_FP8_COMMON_PROJECTION_UE8M0", "MEGA_MOE_FP8_COMMON_PROJECTION_BF16_SCALES",
            "MEGA_MOE_FP8_WGRAD_UE8M0", "MEGA_MOE_FP8_WGRAD_BF16_SCALES",
        )):
            raise ValueError("Routed FP8 activations require independent scales for every token")
        if fp8 and _wire_scale_bytes() != 4 and not (
            fp8_wire and os.environ.get("MEGA_MOE_FP8_FUSED_X_WIRE") == "1"
            and (not fp8_wire_dy or int(os.environ.get("MEGA_MOE_FP8_FUSED_DY_LANES", "0")))
        ):
            raise ValueError("Packed per-token scales require the fused X and dY packet encoders")
        fused_x = fp8_wire and os.environ.get("MEGA_MOE_FP8_FUSED_X_WIRE") == "1"
        if fused_x and not native_counts:
            raise ValueError("Fused FP8 forward dispatch requires native count readback")
        dispatch_x = blockscale_fp8.extension().encode_wire(x) if fp8_wire and not fused_x else x
        dispatch_width = dispatch_x.size(1)
        if fused_x:
            dispatch_width = (x.size(1) + (x.size(1) // 128 * _wire_scale_bytes())) // 2
        if not zero_cta or token_capacity <= 0 or chunks != 2 or capacity % chunks or not fused_return:
            raise ValueError("Zero-CTA requires compact two-chunk dispatch and fused return")
        from .pccl_zero_cta import get_workspace

        packet_bytes = token_capacity * dispatch_width * 2 + routes_per_peer * 16
        if contiguous_live:
            packet_bytes += CONTIGUOUS_PACKET_ALIGNMENT
        workspace = get_workspace(group, x.device, (chunks, peers, packet_bytes), main)
        dy_workspace = workspace
        dy_packet_bytes = packet_bytes
        if fp8_wire and not fp8_wire_dy:
            dy_packet_bytes = token_capacity * x.shape[1] * 2 + routes_per_peer * 16 + CONTIGUOUS_PACKET_ALIGNMENT
            dy_workspace = get_workspace(group, x.device, (chunks, peers, dy_packet_bytes), main)
            dy_workspace.prepare_copy_engine(main)
        if host_live:
            workspace.prepare_copy_engine(main)
        if early_ready:
            workspace.announce_receive_ready(comm)
        native_readback = workspace.prepare_native_count_readback(main) if native_counts else ()
        if shared_live_placement == "pack":
            schedule.launch_shared_and_aux()
        packets, pos, dispatch_counts, *dy_send_offsets = pack_compact(
            dispatch_x, ids, p, experts, peers, routes_per_peer, token_capacity,
            output=workspace.outgoing,
            save_dy_offsets=compact_dy, chunks=chunks, coalesced_dy=coalesced_backward,
            live_only=live_dispatch or host_live, plan_only=host_live and (planned_live or not fused_host),
            fused_host=fused_host and not planned_live, contiguous=contiguous_live,
            native_counts=native_readback, block_plan=block_plan, fp8_lanes=8 if fused_x else 0,
        )
        if fp8_wire and not fp8_wire_dy:
            dy_send_offsets[0] = blockscale_fp8.extension().reindex_dy(
                dy_send_offsets[0], packet_bytes // 2, dy_packet_bytes // 2, dispatch_width, x.size(1),
            )
        if native_counts:
            count_ready = workspace.native_count_ready
        elif fused_host and not planned_live:
            count_ready = workspace.read_counts(dispatch_counts, main, after_pack=True)
        elif host_live:
            counts, pack_offsets, *staged_routes = dispatch_counts
            count_ready = workspace.read_counts(counts, main)
            extension().pack_live_tokens(dispatch_x.contiguous(), pack_offsets, counts, packets, token_capacity, *staged_routes)
        if zero_cta_forward_return:
            return_workspace = get_workspace(
                group, x.device, (chunks, peers, routes_per_peer * stride), main,
            )
            if live_forward_return or live_grad_return:
                return_workspace.prepare_pull(main)
            returned = return_workspace.incoming.view(chunks * size, stride)
        else:
            returned = torch.empty(
                (chunks * size, stride), dtype=torch.uint8, device=x.device,
            )

        comm.wait_stream(main)
        both_weight_layouts = fp8_backward and os.environ.get("MEGA_MOE_FP8_DUAL_WEIGHT_LAYOUT") == "1"
        # Stop the copy-stream dependency at the packet boundary. Start FC1
        # conversion on main before the host waits for peer counts.
        packed_w1 = None
        if fp8 and host_live and os.environ.get("MEGA_MOE_FP8_CAST_DURING_DISPATCH") == "1":
            t1 = pointers(w1, cache=os.environ.get("MEGA_MOE_CACHE_WEIGHT_POINTERS") == "1")
            packed_w1 = blockscale_fp8.weights(t1, w1[0], both=both_weight_layouts)
        incoming = workspace.incoming
        events = []
        if host_live:
            if shared_live_placement == "counts":
                schedule.launch_shared_and_aux()
            if schedule is not None and schedule.on_count_wait is not None:
                launch_shared = schedule.on_count_wait
                schedule.on_count_wait = None
                launch_shared()
            count_ready.synchronize()
            if live_dy or live_forward_return or live_grad_return:
                # Another forward can reuse the workspace before this layer runs backward.
                live_counts = workspace.host_counts.clone()
        for i in range(chunks):
            if host_live:
                events.append(workspace.exchange_live_copy_engine(
                    i, dispatch_width, token_capacity, routes_per_peer, comm,
                    ready_already=early_ready and (i == 0 or early_mode == "1"),
                    contiguous=contiguous_live,
                ))
            elif live_dispatch:
                events.append(workspace.exchange_live(
                    i, *dispatch_counts, x.shape[1], token_capacity, routes_per_peer, comm,
                ))
            else:
                events.append(workspace.exchange(i, comm))
            if i == 0 and schedule is not None:
                schedule.launch_shared_and_aux()
        if schedule is not None and schedule.on_dispatch_enqueued is not None:
            submit_aux = schedule.on_dispatch_enqueued
            schedule.on_dispatch_enqueued = None
            submit_aux()
        b1 = w1[0].unsqueeze(0)
        cache_tables = os.environ.get("MEGA_MOE_CACHE_WEIGHT_POINTERS") == "1"
        if packed_w1 is None:
            t1 = pointers(w1, cache=cache_tables)
        t2 = pointers(w2, cache=cache_tables)
        fc2_weight_ready = None
        if fp8:
            if os.environ.get("MEGA_MOE_FP8_OVERLAP_FC2_WEIGHT_CAST") == "1":
                cast_stream = _forward_scale_stream(x.device)
                cast_stream.wait_stream(main)
                with torch.cuda.stream(cast_stream):
                    packed_w2 = blockscale_fp8.weights(t2, w2[0], both=both_weight_layouts)
                    fc2_weight_ready = cast_stream.record_event()
                for tensor in (*w2, t2):
                    tensor.record_stream(cast_stream)
            else:
                packed_w2 = None
            if packed_w1 is None:
                packed_w1 = blockscale_fp8.weights(t1, w1[0], both=both_weight_layouts)
            if packed_w2 is None:
                packed_w2 = blockscale_fp8.weights(t2, w2[0], both=both_weight_layouts)
            q1, q2 = packed_w1[:2], packed_w2[:2]
        saved=[];sends=[];done=[]
        compressed_x = []
        fuse_return_metadata = (
            fp8_scatter and reuse_inverse and fp8_unpack and token_capacity > 0 and compact_dy
            and return_workspace is not None
            and zero_cta_forward_return and zero_cta_grad_return and live_grad_return and sendrecv_chunk == -1
            and fused_pointwise and x.size(1) == 2048 and w1[0].size(0) <= 2048
            and os.environ.get("MEGA_MOE_FP8_FUSE_DZ") == "1"
            and os.environ.get("MEGA_MOE_FP8_POINTWISE_PANEL_LANES") in ("8", "16")
            and os.environ.get("MEGA_MOE_FP8_FUSE_RETURN_METADATA") == "1"
        )
        group_source_peer = fp8 and os.environ.get("MEGA_MOE_FP8_GROUP_RECEIVE_BY_PEER") == "1"
        swiglu_lanes = 32
        if compressed_wgrad or bf16_backward:
            swiglu_lanes = int(os.environ.get("MEGA_MOE_FP8_FORWARD_SWIGLU_LANES", "32"))
        packed_x = ()
        ctx.token_wgrad_prepack = os.environ.get("MEGA_MOE_FP8_TOKEN_WGRAD_PREPACK")
        ctx.bf16_fc2_wgrad = os.environ.get("MEGA_MOE_FP8_BF16_FC2_WGRAD") == "1"
        if ctx.bf16_fc2_wgrad and (
            ctx.token_wgrad_prepack != "x" or w1[0].shape != (1024, 2048) or w2[0].shape != (2048, 512)
        ):
            raise ValueError("BF16 FC2 weight gradients require the Qwen expert shapes and per-token X-only prepack")
        if ctx.token_wgrad_prepack is not None:
            if (ctx.token_wgrad_prepack != "x"
                    or wgrad_precision != "fp8" or weight_gate is None
                    or os.environ.get("MEGA_MOE_SEGMENTED_WGRAD") != "1"
                    or os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_AIU") != "1"
                    or os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_PREFETCH_SCALES") != "1"
                    or os.environ.get("MEGA_MOE_FP8_WGRAD_STORE_WORDS") != "4"):
                raise ValueError("Per-token prepacking requires two compressed segments and vectorized AIU wgrad packing")
            ctx.token_wgrad_threads = int(os.environ.get("MEGA_MOE_FP8_WGRAD_PACK_THREADS", "512"))

        token_pack_stage = os.environ.get("MEGA_MOE_FP8_TOKEN_X_PACK_STAGE")
        if token_pack_stage not in (None, "after_unpack", "after_fc1"):
            raise ValueError("Unknown per-token X prepack stage")
        if token_pack_stage is not None and ctx.token_wgrad_prepack != "x":
            raise ValueError("Earlier per-token X prepack requires X-only mode")

        def pack_token_x(last_rows):
            if len(compressed_x) != 4:
                raise ValueError("Per-token prepacking requires two compressed segments")
            # The final FC2 return runs on comm. Keep late packing on main
            # so it can start immediately after FC2 without a third stream.
            stream = main if token_pack_stage is None else _dy_wgrad_pack_stream(x.device)
            if stream != main:
                stream.wait_stream(main)
            inputs = (*compressed_x, saved[3], last_rows)
            with torch.cuda.stream(stream):
                packed = blockscale_fp8.extension().prepack_token_wgrad(
                    *inputs, threads=ctx.token_wgrad_threads,
                )
            for tensor in inputs:
                tensor.record_stream(stream)
            return packed, stream

        def unpack_chunk(i):
            prepared_return = return_workspace.outgoing[i].view(size, stride) if fuse_return_metadata else None
            return unpack_compact(
                incoming[i], x.shape[1], experts, routes_per_peer, token_capacity,
                save_dy_offsets=compact_dy, dy_chunk=i if coalesced_backward else -1,
                live_only=live_dispatch or host_live, contiguous=contiguous_live, fp8=fp8_unpack,
                wire_fp8=fp8_wire, dy_peer_stride=dy_packet_bytes // 2 if fp8_wire else 0,
                materialize_bf16=not compressed_wgrad,
                group_source_peer=group_source_peer, forward_return=prepared_return,
            )

        next_chunk = None
        receive_stage = os.environ.get("MEGA_MOE_FP8_OVERLAP_FORWARD_UNPACK")
        if not fp8 and os.environ.get("MEGA_MOE_BF16_OVERLAP_FORWARD_UNPACK") == "1":
            if len(events) != 2 or not (token_capacity and host_live):
                raise ValueError("BF16 overlap requires two compact host-dispatch chunks")
            receive_stage = "after_first_fc1"
        if receive_stage in ("1", "after_first_fc1"):
            if len(events) != 2 or (fp8 and not (fp8_wire and compressed_wgrad)):
                raise ValueError("Early forward unpack requires two chunks of compressed FP8 activations")
            recv_stream = _forward_scale_stream(x.device)
            # Capture initialization dependencies before either FC1 is enqueued.
            recv_stream.wait_stream(main)
            recv_stream.wait_event(events[1])

            def enqueue_second_unpack():
                with torch.cuda.stream(recv_stream):
                    received = unpack_chunk(1)
                    return received, recv_stream.record_event()

            if receive_stage == "1":
                next_chunk, unpack_ready = enqueue_second_unpack()

        for i,event in enumerate(events):
            if i == 1 and next_chunk is not None:
                main.wait_event(unpack_ready)
                for tensor in next_chunk:
                    tensor.record_stream(main)
            else:
                main.wait_event(event)
            received = next_chunk if i == 1 and next_chunk is not None else unpack_chunk(i)
            gx, gp, mapping, rows, tiles, *chunk_dy_offsets = received
            if fp8_unpack:
                chunk_dy_offsets, gx_fp8 = chunk_dy_offsets[:-2], chunk_dy_offsets[-2:]
            inverse = None
            if fuse_return_metadata:
                *chunk_dy_offsets, inverse = chunk_dy_offsets
            dy_source_offsets.extend(chunk_dy_offsets)
            if compressed_wgrad:
                compressed_x.extend(gx_fp8)
            # Both received token segments are complete at the second unpack.
            if i == 1 and token_pack_stage == "after_unpack":
                packed_x, pack_stream = pack_token_x(rows)
            if fp8_unpack:
                z = blockscale_fp8.matmul(gx_fp8, q1, rows)
            elif fp8:
                z = blockscale_fp8.linear(gx, q1, rows)
            else:
                z = gemm(gx,b1,rows,tiles,t1)
            if i == 0 and receive_stage == "after_first_fc1":
                next_chunk, unpack_ready = enqueue_second_unpack()
            if i == 1 and token_pack_stage == "after_fc1":
                packed_x, pack_stream = pack_token_x(rows)
            if not fp8 or save_h:
                h = swiglu_forward(z, weights=gp)
            if i == 0 and fc2_weight_ready is not None:
                main.wait_event(fc2_weight_ready)
                for tensor in packed_w2:
                    tensor.record_stream(main)
            if fp8_scatter:
                from .fp8_scatter import return_wire

                activations = blockscale_fp8.extension().rows(z, rows, gp, swiglu_lanes)
                output = return_workspace.outgoing[i].view(size, stride) if return_workspace is not None else None
                wire, inverse = return_wire(
                    activations, q2, rows, mapping, gp, inverse=inverse if fuse_return_metadata else None,
                    output=output, prepare_header=not fuse_return_metadata,
                )
            elif fp8:
                y = blockscale_fp8.linear(z, q2, rows, probabilities=gp)
                output = return_workspace.outgoing[i].view(size, stride) if return_workspace is not None else None
                wire = extension().backward_pack(y, gp, mapping, output)
            else:
                result = fused_ops.return_wire(
                    h,w2[0],t2,rows,tiles,gp,mapping,return_inverse=reuse_inverse,
                    output=return_workspace.outgoing[i].view(size, stride)
                    if return_workspace is not None else None,
                )
                if reuse_inverse:wire,inverse=result
                else:wire=result
            sends.append(wire)
            ready=torch.cuda.Event();ready.record(main)
            if schedule is not None and i == chunks - 1:
                schedule.final_fc2_ready = ready
            if return_workspace is None or i == sendrecv_chunk:
                done.append(enqueue(returned[i*size:(i+1)*size],wire,group,comm,ready))
            else:
                comm.wait_event(ready)
                if live_forward_return:
                    done.append(return_workspace.exchange_prefix(
                        i, live_counts, stride, comm, pull=True, role="forward",
                        another_pull=i + 1 < chunks and i + 1 != sendrecv_chunk,
                    ))
                else:
                    done.append(return_workspace.exchange(i, comm))
            if (
                i == chunks - 1 and schedule is not None and schedule.router_projection is not None
                and schedule.router_projection_stage == "forward_return"
            ):
                schedule.router_projection.prepare()
            saved.extend((gx,gp,mapping,rows,tiles,z))
            if reuse_inverse:saved.append(inverse)
            if save_h:saved.append(h)
        if ctx.token_wgrad_prepack and token_pack_stage is None:
            width = 6 + int(save_h) + int(reuse_inverse)
            packed_x, pack_stream = pack_token_x(saved[width + 3])
        if packed_x:
            compressed_x = ()
            gx_fp8 = ()
        ctx.packed_x_count = len(packed_x)
        ctx.compressed_x_count = len(compressed_x)
        for event in done:main.wait_event(event)
        if (
            schedule is not None and schedule.router_projection is not None
            and schedule.router_projection_stage == "forward_return"
        ):
            main.wait_event(schedule.router_projection.ready)
        if schedule is not None and schedule.shared_for_sum is not None:
            shared, ready = schedule.shared_for_sum
            schedule.shared_for_sum = None
            main.wait_event(ready)
            output = extension().sum_with_shared(returned, pos, shared.view_as(x))
        else:
            output, _ = extension().sum(returned, pos, x.shape[1], with_probability=not fuse_return_metadata)
        if packed_x and pack_stream != main:
            main.wait_stream(pack_stream)
            for tensor in packed_x:
                tensor.record_stream(main)
        for used_workspace in (workspace, dy_workspace if fp8_wire else None, return_workspace):
            if used_workspace is not None:
                if used_workspace.reusable is None:
                    used_workspace.reusable = torch.cuda.Event()
                used_workspace.reusable.record(main)
        # Every application communication tensor was allocated on main and is
        # held until all comm events have been joined onto main. Reuse on its
        # creation stream is now ordered after the communication; recording the
        # side stream again would add redundant allocator event ownership.
        ctx.weight_gate = weight_gate is not None
        ctx.cache_tables = cache_tables
        ctx.save_h=save_h
        ctx.reuse_inverse=reuse_inverse
        ctx.fuse_return_metadata = fuse_return_metadata and fp8_backward
        ctx.fp8_scatter = fp8_scatter and fp8_backward
        ctx.fp8_wire_dy=fp8_wire_dy
        ctx.fp8_unpack = (fp8_backward and fp8_unpack) or fp8_wire_dy
        ctx.fp8 = fp8_backward
        ctx.fp8_wgrad = fp8_backward and wgrad_precision == "fp8"
        ctx.fused_pointwise=fused_pointwise
        ctx.group=group;ctx.chunks=chunks;ctx.size=size;ctx.experts=experts
        ctx.weight_pointers=tuple(w.data_ptr() for w in weights)
        ctx.dy_workspace = dy_workspace if compact_dy else None
        ctx.live_dy_counts = live_counts if live_dy else None
        ctx.live_return_counts = live_counts if live_grad_return else None
        ctx.shared_overlap_schedule = schedule
        if schedule is not None:
            schedule.dispatch_workspace = (
                dy_workspace, dy_send_offsets[0], chunks, x.shape[1], coalesced_backward,
                ctx.live_dy_counts, fp8_wire_dy,
            )
        ctx.zero_cta_gradient_return = zero_cta_grad_return
        ctx.coalesced_backward = coalesced_backward
        dy_offsets = (*dy_send_offsets, *dy_source_offsets) if compact_dy else ()
        quantized_weights = ()
        if fp8_backward:
            # Only the dgrad layout needs to survive forward in the fused variant.
            offset = 2 if both_weight_layouts else 0
            quantized_weights = (*packed_w1[offset:], *packed_w2[offset:])
        ctx.both_weight_layouts = both_weight_layouts
        ctx.compressed_wgrad = compressed_wgrad
        ctx.save_for_backward(pos,t1,t2,*weights,*quantized_weights,*compressed_x,*packed_x,*dy_offsets,*saved)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx,dy):
        from turbox.liger_kernel.ppu_swiglu import swiglu_forward,swiglu_backward
        pos,t1,t2,*tensors=ctx.saved_tensors
        weights=tensors[:ctx.experts*2];saved=tensors[ctx.experts*2:]
        assert tuple(w.data_ptr() for w in weights)==ctx.weight_pointers
        w1,w2=weights[:ctx.experts],weights[ctx.experts:]
        b2=w2[0].unsqueeze(0)
        if ctx.fp8:
            q1, q2 = saved[:2], saved[2:4]
            saved = saved[4:]
        compressed = [] if ctx.compressed_wgrad else None
        compressed_x, saved = saved[:ctx.compressed_x_count], saved[ctx.compressed_x_count:]
        packed_x, saved = saved[:ctx.packed_x_count], saved[ctx.packed_x_count:]
        chunks,size=ctx.chunks,ctx.size;dy=dy.contiguous();ext=extension()
        main=torch.cuda.current_stream(dy.device);comm=comm_stream(dy.device)
        workspace = ctx.dy_workspace
        coalesced = ctx.coalesced_backward
        dense_dx = os.environ.get("MEGA_MOE_FP8_DENSE_DX_PAYLOAD") == "1"
        stride = dy.shape[1] * 2 + (0 if dense_dx else 16)
        return_workspace = None
        if ctx.zero_cta_gradient_return:
            from .pccl_zero_cta import get_workspace

            peers = ctx.group.size()
            return_workspace = get_workspace(
                ctx.group, dy.device, (chunks, peers, (size // peers) * stride), main,
            )
            if ctx.live_return_counts is not None:
                return_workspace.prepare_pull(main)
            returned = return_workspace.incoming.view(chunks * size, stride)
        else:
            returned = torch.empty((chunks * size, stride), device=dy.device, dtype=torch.uint8)
        schedule = ctx.shared_overlap_schedule
        deferred_input = schedule.deferred_input if schedule is not None and not coalesced else None
        omit_local_dx = os.environ.get("MEGA_MOE_FP8_OMIT_LOCAL_DX_COPY") == "1"
        if omit_local_dx and (not dense_dx or deferred_input is None or deferred_input.use_router_epilogue
                              or os.environ.get("MEGA_MOE_FUSED_INPUT_THREADS") != "128"):
            raise ValueError("Local dX alias requires dense dX and a deferred vectorized input gradient")
        compact_probability = os.environ.get("MEGA_MOE_FP8_COMPACT_DP_RETURN") == "1"
        pair_probability = compact_probability and os.environ.get("MEGA_MOE_FP8_PAIR_DP_RETURN") == "1"
        probability_workspace = None
        last_dx_stream = os.environ.get("MEGA_MOE_FP8_LAST_DX_STREAM")
        if last_dx_stream not in (None, "normal", "high") or (last_dx_stream and not compact_probability):
            raise ValueError("Separate final FP8 dX requires a compact probability return")

        if dense_dx and (not compact_probability or not ctx.zero_cta_gradient_return
                         or dy.shape[1] != 2048 or deferred_input is None):
            raise ValueError("Headerless FP8 dX requires split zero-CTA returns and compact dP")
        bf16_dx = ctx.fp8_scatter and os.environ.get("MEGA_MOE_FP8_BF16_DX") == "1"
        if bf16_dx and (not dense_dx or not ctx.fuse_return_metadata or last_dx_stream):
            raise ValueError("BF16 dX requires prepared headerless returns on the main stream")
        if compact_probability:
            if (
                deferred_input is None or deferred_input.mode != "early_dp"
                or not ctx.fp8_scatter or not ctx.fuse_return_metadata
                or ctx.live_return_counts is None or ctx.group.size() not in (8, 32) or chunks != 2
                or os.environ.get("MEGA_MOE_OVERLAP_BACKWARD_COMBINE") != "1"
            ):
                raise ValueError("Compact dP requires the FP8 split return with deferred input reduction")
            peers = ctx.group.size()
            probability_workspace = get_workspace(ctx.group, dy.device, (chunks, peers, size // peers * 4), main)
            probability_workspace.prepare_pull(main)
            probability_stream = (
                comm if os.environ.get("MEGA_MOE_FP8_DP_ON_RETURN_STREAM") == "1" else _probability_stream(dy.device)
            )
        if workspace is not None:
            send_offsets, *rest = saved
            receive_offsets, saved = rest[:chunks], rest[chunks:]
            schedule = ctx.shared_overlap_schedule
            if schedule is not None and schedule.events is not None:
                events, schedule.events = schedule.events, None
            else:
                events = enqueue_compact_dy(
                    dy, send_offsets, workspace, chunks, main, comm, coalesced, live_counts=ctx.live_dy_counts,
                    fp8_wire=ctx.fp8_wire_dy,
                )
            incoming = workspace.incoming
        else:
            wire = ext.gather(dy, pos, chunks * size)
            incoming = torch.empty_like(wire)
            comm.wait_stream(main)
            events = [
                enqueue(incoming[i * size:(i + 1) * size], wire[i * size:(i + 1) * size],
                        ctx.group, comm) for i in range(chunks)
            ]
        if ctx.fp8 and not ctx.both_weight_layouts:
            q1 = blockscale_fp8.transpose_weights(q1)
            q2 = blockscale_fp8.transpose_weights(q2)
        g1,g2=[w.main_grad for w in w1],[w.main_grad for w in w2]
        assert all(g.dtype==torch.float32 and g.is_contiguous() and g.shape==w.shape for w,g in zip(weights,g1+g2))
        dw1=g1[0].unsqueeze(0).expand(ctx.experts,*g1[0].shape);dw2=g2[0].unsqueeze(0).expand(ctx.experts,*g2[0].shape)
        dt1, dt2 = pointers(g1, cache=ctx.cache_tables), pointers(g2, cache=ctx.cache_tables)
        sends=[];done=[]
        segmented=os.environ.get('MEGA_MOE_SEGMENTED_WGRAD','0')=='1'
        if segmented and os.environ.get('MEGA_MOE_WGRAD_PRESET', 'default') != 'default':
            raise ValueError('Segmented wgrad requires the native default math')
        segments=[]
        ready_wgrad = None
        launch_after_pointwise = (
            ctx.weight_gate and (ctx.fused_pointwise or ctx.save_h)
            and os.environ.get("MEGA_MOE_SIDE_WGRAD_READY") == "pointwise"
        )
        width = 6 + int(ctx.save_h) + int(ctx.reuse_inverse)
        reserve_dx_sms = int(os.environ.get("MEGA_MOE_FP8_LAST_DX_RESERVE_SMS", "0"))
        if reserve_dx_sms and (not ctx.fp8_scatter or reserve_dx_sms < 0):
            raise ValueError("The dX reservation requires FP8 scatter and a positive SM count")
        def unpack_dy(chunk, mapping):
            wire = incoming.flatten(0, 1) if coalesced else incoming[chunk]
            if ctx.fp8_unpack:
                return ext.unpack_compact_dy_fp8(
                    wire, receive_offsets[chunk], mapping, dy.shape[1], ctx.fp8, ctx.fp8_wire_dy,
                    not ctx.compressed_wgrad or ctx.bf16_fc2_wgrad or not ctx.fp8_wire_dy,
                )
            return (ext.unpack_compact_dy(wire, receive_offsets[chunk], mapping, dy.shape[1]),)

        lookahead = os.environ.get("MEGA_MOE_DY_UNPACK_LOOKAHEAD") if workspace is not None and not coalesced and chunks == 2 else None
        projection_modes = ("project_early", "project_after_dh", "project_after_pointwise", "project_after_dx")
        project_second = lookahead in projection_modes
        if lookahead not in (None, "as_ready", "pointwise", *projection_modes):
            raise ValueError("Invalid second dY receive schedule")
        if project_second and (not ctx.fp8 or not ctx.fp8_unpack or not ctx.fused_pointwise
                               or saved[5].size(1) > 2048
                               or os.environ.get("MEGA_MOE_FP8_FUSE_DZ") != "1"):
            raise ValueError("Second dH lookahead requires independent FP8 receive and fused SwiGLU")
        second_input_ready = main.record_event() if project_second else None

        def unpack_second_dy(after=None):
            side = _dy_unpack_stream(dy.device)
            side.wait_event(events[1])
            if after is not None:
                side.wait_event(after)
            projection = projection_ready = None
            if project_second:
                side.wait_event(second_input_ready)
            mapping, rows = saved[width + 2], saved[width + 3]
            with torch.cuda.stream(side):
                second = unpack_dy(1, mapping)
                packed = side.record_event()
                if project_second:
                    projection = blockscale_fp8.matmul(second[1:], q2, rows)
                    projection_ready = side.record_event()
            for tensor in (mapping, rows, receive_offsets[1]):
                tensor.record_stream(side)
            if project_second:
                for tensor in q2:
                    tensor.record_stream(side)
            return second, packed, projection, projection_ready

        if lookahead in ("as_ready", "project_early"):
            next_dy, next_dy_ready, next_dh, next_dh_ready = unpack_second_dy()

        for i,event in enumerate(events):
            gx,gp,mapping,rows,tiles,z=saved[i*width:i*width+6]
            if i == 1 and lookahead:
                main.wait_event(next_dy_ready)
                routed_dy, *gy_fp8 = next_dy
                for tensor in next_dy:
                    tensor.record_stream(main)
            else:
                main.wait_event(event)
                if workspace is not None:
                    routed_dy, *gy_fp8 = unpack_dy(i, mapping)
                else:
                    routed_dy = ext.compact(incoming[i * size:(i + 1) * size], mapping)
            gy = routed_dy
            if ctx.compressed_wgrad:
                compressed.extend((*compressed_x[2*i:2*i+2], *gy_fp8))
            fp8_pointwise = (ctx.fp8 and ctx.fused_pointwise and z.size(1) <= 2048
                             and os.environ.get("MEGA_MOE_FP8_FUSE_DZ") == "1")
            if fp8_pointwise:
                if i == 1 and project_second:
                    main.wait_event(next_dh_ready)
                    dh = next_dh
                    dh.record_stream(main)
                else:
                    dh = (blockscale_fp8.matmul(gy_fp8, q2, rows)
                          if ctx.fp8_unpack and workspace is not None else blockscale_fp8.linear(gy, q2, rows))
                    if i == 0 and lookahead == "project_after_dh":
                        next_dy, next_dy_ready, next_dh, next_dh_ready = unpack_second_dy()
                metadata_output = return_workspace.outgoing[i].view(size, stride) if ctx.fuse_return_metadata else None
                metadata_inverse = saved[i * width + 6] if ctx.fuse_return_metadata else None
                dz, dp, recomputed_h, *dz_fp8 = blockscale_fp8.extension().swiglu_backward(
                    dh, z, gp, rows, int(os.environ.get("MEGA_MOE_FP8_POINTWISE_WARP_ROWS", "0")),
                    int(os.environ.get("MEGA_MOE_FP8_POINTWISE_PANEL_LANES", "32")),
                    return_packet=metadata_output, inverse=metadata_inverse,
                    compact_dp=(probability_workspace.outgoing[i].view(torch.float32).reshape(-1)
                                if probability_workspace is not None else None),
                )
                if probability_workspace is not None and (not pair_probability or i == chunks - 1):
                    probability_stream.wait_event(main.record_event())
                    probability_workspace.exchange_prefix(
                        0 if pair_probability else i, ctx.live_return_counts, 4, probability_stream,
                        pull=True, role="dp", pair=pair_probability,
                    )
                    if i == chunks - 1:
                        with torch.cuda.stream(probability_stream):
                            compact_dp_result = ext.probability_gradients(probability_workspace.incoming.view(-1, 4), pos)
                            pos.record_stream(probability_stream)
                            probability_ready = probability_stream.record_event()
                        probability_workspace.reusable = probability_ready
            else:
                if ctx.fp8 and ctx.fp8_unpack and workspace is not None:
                    dh = blockscale_fp8.matmul(gy_fp8, q2, rows)
                elif ctx.fp8:
                    dh = blockscale_fp8.linear(gy, q2, rows)
                else:
                    dh = gemm(gy, b2, rows, tiles, t2, transpose=True)
                if ctx.fused_pointwise:
                    dz, dp, recomputed_h = fused_ops.extension().backward_recompute(dh, z, gp)
                else:
                    dz, dp = swiglu_backward(dh, z, weights=gp)
            if ctx.fp8_wgrad:
                h = (saved[i*width+6+int(ctx.reuse_inverse)] if ctx.save_h else
                     recomputed_h if ctx.fused_pointwise else swiglu_forward(z, weights=gp))
                segment = (dz, gx, gy, h, rows)
                segments.append(segment)
            if launch_after_pointwise and i == chunks - 1:
                ready_wgrad = main.record_event()
            if i == 0 and lookahead in ("pointwise", "project_after_pointwise"):
                next_dy, next_dy_ready, next_dh, next_dh_ready = unpack_second_dy(
                    None if project_second else main.record_event(),
                )
            if schedule is not None and schedule.delayed_shared_wgrad is not None:
                schedule.delayed_shared_wgrad.launch(i, chunks, main, pointwise=True)
            dx_producer = main
            if last_dx_stream and i == chunks - 1:
                priority = -1 if last_dx_stream == "high" else 0
                dx_producer = _routed_dx_stream(dy.device, priority)
                dx_producer.wait_stream(main)
            if bf16_dx:
                from .grouped_gemm import get_num_sms

                outgoing = return_workspace.outgoing[i].view(size, stride)
                inverse = saved[i * width + 6]
                fused_ops.scatter(
                    dz, w1[0], t1, rows, tiles, outgoing, inverse, True, get_num_sms(), dense_payload=True,
                )
            elif ctx.fp8_scatter:
                from .fp8_scatter import return_wire

                activations = dz_fp8 if fp8_pointwise else blockscale_fp8.extension().rows(dz, rows)
                output = return_workspace.outgoing[i].view(size, stride) if return_workspace is not None else None
                inverse = saved[i*width+6] if ctx.reuse_inverse else None
                with torch.cuda.stream(dx_producer):
                    outgoing, _ = return_wire(
                        activations, q1, rows, mapping, dp, inverse, output,
                        prepare_header=not ctx.fuse_return_metadata,
                        reserve_sms=reserve_dx_sms if i == chunks - 1 else 0, dense_payload=dense_dx,
                    )
                if dx_producer is not main:
                    for tensor in (*activations, *q1, rows, mapping, dp, inverse, outgoing):
                        if tensor is not None:
                            tensor.record_stream(dx_producer)
            elif ctx.fp8:
                dx = (blockscale_fp8.matmul(dz_fp8, q1, rows) if fp8_pointwise
                      else blockscale_fp8.linear(dz, q1, rows))
                output = return_workspace.outgoing[i].view(size, stride) if return_workspace is not None else None
                outgoing = ext.backward_pack(dx, dp, mapping, output)
            elif coalesced:
                from .grouped_gemm import get_num_sms

                outgoing = return_workspace.outgoing.view(chunks * size, stride)
                inverse = fused_ops.extension().prepare_coalesced(
                    mapping, dp, outgoing, i, size // ctx.group.size()
                )
                fused_ops.scatter(
                    dz, w1[0], t1, rows, tiles, outgoing, inverse, True, get_num_sms(), coalesced=True
                )
            else:
                outgoing = fused_ops.return_wire(
                    dz, w1[0], t1, rows, tiles, dp, mapping, transpose=True,
                    inverse=saved[i*width+6] if ctx.reuse_inverse else None,
                    output=return_workspace.outgoing[i].view(size, stride)
                    if return_workspace is not None else None)
            if i == 0 and lookahead == "project_after_dx":
                next_dy, next_dy_ready, next_dh, next_dh_ready = unpack_second_dy()
            sends.append(outgoing)
            if not coalesced:
                ready=torch.cuda.Event();ready.record(dx_producer)
                if return_workspace is None:
                    done.append(enqueue(returned[i*size:(i+1)*size],outgoing,ctx.group,comm,ready))
                else:
                    comm.wait_event(ready)
                    if ctx.live_return_counts is not None:
                        done.append(return_workspace.exchange_prefix(
                            i, ctx.live_return_counts, stride, comm, pull=True, role="dx", omit_self=omit_local_dx,
                            another_pull=i + 1 < chunks,
                        ))
                    else:
                        done.append(return_workspace.exchange(i, comm))
            schedule = ctx.shared_overlap_schedule
            if schedule is not None and schedule.delayed_shared_wgrad is not None:
                schedule.delayed_shared_wgrad.launch(i, chunks, dx_producer)
            if (
                i == 0 and schedule is not None and schedule.router_projection is not None
                and schedule.router_projection_stage == "backward_return"
            ):
                schedule.router_projection.prepare()
            # Return dX/dP while the compute stream finishes expert FP32 dW.
            if segmented:
                if not ctx.fp8_wgrad:
                    h=saved[i*width+6+int(ctx.reuse_inverse)] if ctx.save_h else recomputed_h if ctx.fused_pointwise else swiglu_forward(z,weights=gp)
                    segments.append((dz,gx,gy,h,rows))
            else:
                expert_wgrad(dz,gx,rows,dw1,dt1,True)
                h=saved[i*width+6+int(ctx.reuse_inverse)] if ctx.save_h else recomputed_h if ctx.fused_pointwise else swiglu_forward(z,weights=gp)
                expert_wgrad(gy,h,rows,dw2,dt2,True)
        if coalesced:
            comm.wait_stream(main)
            done.append(return_workspace.exchange_coalesced(comm))
        overlap_combine = os.environ.get("MEGA_MOE_OVERLAP_BACKWARD_COMBINE") == "1"
        if overlap_combine and (not segmented or return_workspace is None):
            raise ValueError("Backward combine overlap requires segmented wgrad and Zero-CTA returns")
        early_probability = ctx.shared_overlap_schedule is not None and ctx.shared_overlap_schedule.early_probability
        if early_probability and (not overlap_combine or coalesced or not ctx.weight_gate):
            raise ValueError("Early router gradients require split Zero-CTA returns and side-stream wgrad")
        per_peer = size // ctx.group.size() if coalesced else 0
        peers = ctx.group.size() if coalesced else 0
        combine_after_weight = (
            ctx.fp8_wgrad and os.environ.get("MEGA_MOE_FP8_COMBINE_AFTER_WEIGHT") == "1"
        )
        if combine_after_weight and (not overlap_combine or not ctx.weight_gate):
            raise ValueError("Deferred FP8 combine requires side-stream gradient accumulation")
        midpoint_order = os.environ.get("MEGA_MOE_FP8_COMBINE_WGRAD_MIDPOINT") if combine_after_weight else None
        if midpoint_order not in (None, "w1-first", "w2-first"):
            raise ValueError("Invalid FP8 midpoint combine projection order")
        combine_ready = torch.cuda.Event() if midpoint_order else None
        deferred_input = (
            schedule.deferred_input if schedule is not None and overlap_combine and not coalesced else None
        )
        early_fused_dp = deferred_input is not None and deferred_input.mode == "early_dp"
        if deferred_input is not None and early_probability:
            raise ValueError("Choose one routed input-gradient relay")

        def gather_dp():
            with torch.cuda.stream(comm):
                probability = ext.probability_gradients(returned, pos)
                pos.record_stream(comm)
                return probability, comm.record_event()

        def combine_returns():
            # Both reduction kernels follow the last return copy on comm.
            with torch.cuda.stream(comm):
                if early_probability:
                    dx, _ = ext.sum(returned, pos, dy.shape[1], with_probability=False)
                    pos.record_stream(comm)
                    return dx, None, None
                dx, dp = ext.sum(returned, pos, dy.shape[1], per_peer, peers)
                return dx, dp, comm.record_event()

        if probability_workspace is None and (early_probability or early_fused_dp):
            dp, probability_ready = gather_dp()
        if overlap_combine and not combine_after_weight and deferred_input is None:
            dx, combined_dp, combined = combine_returns()
        if segmented:
            if ctx.fp8_wgrad:
                from functools import partial

                accumulate = partial(
                    blockscale_fp8.accumulate, compressed=compressed,
                    packed_x=packed_x, combine_ready=combine_ready,
                    second_projection_first=midpoint_order == "w2-first", bf16_fc2=ctx.bf16_fc2_wgrad,
                    dense_bf16_dy=ctx.compressed_wgrad and not ctx.fp8_wire_dy,
                )
            else:
                from .segmented_wgrad import accumulate
            if ctx.weight_gate:
                side = _weight_stream(dy.device)
                if ready_wgrad is None:
                    side.wait_stream(main)
                else:
                    side.wait_event(ready_wgrad)
                with torch.cuda.stream(side):
                    accumulate(segments, dt1, dt2)
                for segment in segments:
                    for tensor in segment:
                        tensor.record_stream(side)
                for tensor in (dt1, dt2):
                    tensor.record_stream(side)
                if compressed is not None:
                    for tensor in (*compressed, *packed_x):
                        tensor.record_stream(side)
            else:
                accumulate(segments, dt1, dt2)
        if combine_after_weight and not early_fused_dp:
            if combine_ready is None:
                comm.wait_stream(side)
            else:
                comm.wait_event(combine_ready)
            if deferred_input is None:
                dx, combined_dp, combined = combine_returns()
        if deferred_input is not None:
            if not early_fused_dp:
                dp, probability_ready = gather_dp()
            if probability_workspace is not None:
                deferred_input.record_routed(
                    returned, pos, return_workspace, done[-1], local_return=omit_local_dx,
                )
                dp = compact_dp_result
            else:
                deferred_input.record_routed(returned, pos, return_workspace, probability_ready)
            main.wait_event(probability_ready)
            dp.record_stream(main)
            dx = None
        elif overlap_combine:
            if early_probability:
                # The input relay consumes dX on comm. Only dP is needed
                # on main, where router backward can start before dX.
                main.wait_event(probability_ready)
            else:
                dp = combined_dp
                main.wait_event(combined)
            dx.record_stream(main)
            dp.record_stream(main)
        else:
            for event in done:
                main.wait_event(event)
            dx, dp = ext.sum(returned, pos, dy.shape[1], per_peer, peers)
        if schedule is not None and schedule.delayed_shared_wgrad is not None:
            main.wait_event(schedule.delayed_shared_wgrad.ready)
        if workspace is not None:
            workspace.reusable.record(main)
        if return_workspace is not None and deferred_input is None:
            if return_workspace.reusable is None:
                return_workspace.reusable = torch.cuda.Event()
            return_workspace.reusable.record(comm if early_probability else main)

        if ctx.weight_gate:
            gate_gradient = dy.new_empty(())
            gradients = [None] * len(weights)
        else:
            gate_gradient = None
            gradients = _expert_weight_gradients(weights)
        return dx, None, dp, None, None, None, None, None, gate_gradient, *gradients
