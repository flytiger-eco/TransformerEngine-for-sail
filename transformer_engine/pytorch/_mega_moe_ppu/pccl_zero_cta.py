"""Persistent symmetric PCCL windows for compact dispatch on one EP node."""

import ctypes as ct
from functools import lru_cache
import math
import os

import torch
import torch.distributed as dist

_WORKSPACES = {}


@lru_cache(None)
def _load():
    lib = ct.CDLL(os.environ["MEGA_MOE_PCCL_ZERO_CTA_LIB"])
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    APIs = {
        "id_bytes": ([], size),
        "id": ([ptr], integer),
        "create": ([ct.POINTER(ptr), ptr, integer, integer], integer),
        "alloc": ([ct.POINTER(ptr), size], integer),
        "register": ([ptr, ptr, size, ct.POINTER(ptr)], integer),
        "exchange": ([ptr, ptr, ptr, size, ptr], integer),
        "unregister": ([ptr, ptr], integer),
        "free": ([ptr], integer),
        "destroy": ([ptr], integer),
        "strerror": ([integer], ct.c_char_p),
    }
    for name, (args, result) in APIs.items():
        function = getattr(lib, f"zero_cta_{name}")
        function.argtypes = args
        function.restype = result
    return lib


def _call(name, *args):
    lib = _load()
    code = getattr(lib, f"zero_cta_{name}")(*args)
    if code:
        message = lib.zero_cta_strerror(code).decode()
        raise RuntimeError(f"Zero-CTA PCCL {name}: {message} ({code})")


@lru_cache(None)
def _load_live_dispatch():
    lib = ct.CDLL(os.environ["MEGA_MOE_LIVE_DISPATCH_LIB"])
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    lib.live_dispatch_create.argtypes = [ptr, ct.POINTER(ptr)]
    lib.live_dispatch_exchange.argtypes = [ptr, ptr, size, ptr, ptr, ptr] + [integer] * 5 + [ptr]
    lib.live_dispatch_destroy.argtypes = [ptr]
    return lib


@lru_cache(None)
def _load_copy_engine():
    lib = _load_live_dispatch()
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    lib.live_dispatch_export.argtypes = [ptr, ptr, size, ptr, ptr]
    lib.live_dispatch_ready.argtypes = [ptr, ptr]
    copy_args = [ptr] * 4 + [integer] * 6 + [ptr]
    lib.live_dispatch_copy_engine.argtypes = copy_args
    if hasattr(lib, "live_dispatch_copy_engine_aligned"):
        lib.live_dispatch_copy_engine_aligned.argtypes = copy_args
    if hasattr(lib, "live_dispatch_prefix"):
        lib.live_dispatch_prefix.argtypes = [ptr] * 4 + [size] + [integer] * 4 + [ptr]
    if hasattr(lib, "live_dispatch_prefix_signals"):
        lib.live_dispatch_prefix_signals.argtypes = [ptr] * 4 + [size] + [integer] * 4 + [ptr] * 3
        lib.live_dispatch_export_signals.argtypes = [ptr] * 4
    if hasattr(lib, "live_dispatch_prefix_pull_ready"):
        lib.live_dispatch_prefix_pull_ready.argtypes = [ptr] * 4 + [size] + [integer] * 6 + [ptr] * 4
    if hasattr(lib, "live_dispatch_prefix_remote_only"):
        lib.live_dispatch_prefix_remote_only.argtypes = [ptr] * 4 + [size] + [integer] * 3 + [ptr] * 3
    if hasattr(lib, "live_dispatch_prefix_pair"):
        lib.live_dispatch_prefix_pair.argtypes = [ptr] * 4 + [size, integer] + [ptr] * 3
    return lib


@lru_cache(None)
def _count_stream(device):
    return torch.cuda.Stream(device=device)


def _live_dispatch_call(name, *args):
    result = getattr(_load_live_dispatch(), f"live_dispatch_{name}")(*args)
    if result:
        message = _load().zero_cta_strerror(result).decode()
        raise RuntimeError(f"PCCL live dispatch {name}: {message} ({result})")


class _CudaBuffer:
    def __init__(self, pointer, shape):
        self.__cuda_array_interface__ = dict(
            shape=shape,
            typestr="|u1",
            data=(pointer, False),
            version=3,
        )


class Workspace:
    def __init__(self, group, device, shape, owner=None):
        self.device = device
        self.group = group
        self.comm = ct.c_void_p()
        self.buffers = []
        self.windows = []
        self.reusable = None
        self.peer_reusable = None
        self.live_dispatch = ct.c_void_p()
        self.host_destinations = None
        self.host_sources = None
        self.signal_buffer = self.peer_signals = None
        self.host_counts = None
        self.native_plan_ready = self.native_count_ready = None

        # The first workspace is released last by close_workspaces. Share only
        # its host communicator. Windows and device barriers stay independent.
        self._owns_comm = owner is None
        if owner is None:
            self._create_comm(group, device)
        else:
            self.comm = owner.comm
        try:
            self.outgoing = self._buffer(shape)
            self.incoming = self._buffer(shape)
        except Exception:
            self.close()
            raise

    def _create_comm(self, group, device):
        size = _load().zero_cta_id_bytes()
        message = [None]
        if group.rank() == 0:
            buf = ct.create_string_buffer(size)
            _call("id", buf)
            message[0] = buf.raw
        dist.broadcast_object_list(
            message,
            src=dist.get_global_rank(group, 0),
            group=group,
            device=device,
        )
        _call(
            "create",
            ct.byref(self.comm),
            ct.create_string_buffer(message[0]),
            group.rank(),
            group.size(),
        )
    def _buffer(self, shape):
        size = math.prod(shape)
        address, window = ct.c_void_p(), ct.c_void_p()
        _call("alloc", ct.byref(address), size)
        self.buffers.append(address)
        tensor = torch.as_tensor(_CudaBuffer(address.value, shape), device=self.device)
        if tensor.data_ptr() != address.value or tensor.dtype != torch.uint8:
            raise RuntimeError(
                "Expected a zero-copy view of the registered PCCL buffer"
            )
        _call("register", self.comm, address, size, ct.byref(window))
        self.windows.append(window)
        return tensor

    def exchange(self, chunk, stream):
        return self._exchange(self.outgoing[chunk], self.incoming[chunk], self.outgoing.shape[-1], stream)

    def _prepare_live_dispatch(self):
        if not self.live_dispatch:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up PCCL live dispatch before CUDA graph capture")
            _live_dispatch_call("create", self.comm, ct.byref(self.live_dispatch))

    def _export_peer_addresses(self, window, main):
        self._prepare_live_dispatch()
        _load_copy_engine()
        _, peers, packet_bytes = self.outgoing.shape
        addresses = torch.empty(peers, dtype=torch.int64, device=self.device)
        _live_dispatch_call("export", self.live_dispatch, window, packet_bytes,
                            addresses.data_ptr(), main.cuda_stream)
        return addresses.cpu()

    def prepare_copy_engine(self, main):
        if self.host_destinations is None:
            chunks, peers, _ = self.outgoing.shape
            self.host_destinations = self._export_peer_addresses(self.windows[1], main)
            self.host_counts = torch.empty((chunks + 1, peers), dtype=torch.int32, pin_memory=True)

    def prepare_pull(self, main):
        if self.host_sources is None:
            self.host_sources = self._export_peer_addresses(self.windows[0], main)

    def exchange_prefix(self, chunk, counts, row_bytes, stream, pull=False, role=None, pair=False, omit_self=False,
                        another_pull=False):
        remote, local = (self.host_sources, self.incoming) if pull else (self.host_destinations, self.outgoing)
        signals = os.environ.get("MEGA_MOE_PREFIX_STREAM_SIGNALS")
        signal_args = ()
        if signals and (signals == "1" or role in signals.split("+")):
            if self.signal_buffer is None:
                main = torch.cuda.current_stream(self.device)
                peers = local.shape[1]
                self.signal_buffer = self._buffer((peers * 4,))
                self.signal_buffer.zero_()
                addresses = torch.empty(peers, dtype=torch.int64, device=self.device)
                _live_dispatch_call("export_signals", self.live_dispatch, self.windows[-1],
                                    addresses.data_ptr(), main.cuda_stream)
                self.peer_signals = addresses.cpu()
            signal_args = (self.signal_buffer.data_ptr(), self.peer_signals.data_ptr())
        early_roles = os.environ.get("MEGA_MOE_PREFIX_LOCAL_READY", "")
        if pull and role in early_roles.split("+"):
            if not signal_args or not hasattr(_load_copy_engine(), "live_dispatch_prefix_pull_ready"):
                raise ValueError("Local-ready pulls require the signaled copy bridge")
            # The next pull's ready barrier also proves every peer consumed
            # the previous packet. This shortcut is limited to callers that
            # enqueue both pulls in order on this stream.
            skip_end = another_pull and os.environ.get("MEGA_MOE_PREFIX_JOIN_READY_BARRIERS") == "1"
            done = torch.cuda.Event()
            done.record(stream)  # Allocate the native event before recording it in the bridge.
            count = 2 if pair else 1
            origin = local if pair else local[chunk]
            _live_dispatch_call(
                "prefix_pull_ready", self.live_dispatch, remote.data_ptr(), origin.data_ptr(),
                counts.data_ptr(), local.shape[-1], chunk, local.shape[0], count, row_bytes,
                int(omit_self), int(not skip_end), *signal_args, stream.cuda_stream, done.cuda_event,
            )
            if not skip_end:
                self.peer_reusable = stream.record_event(self.peer_reusable)
            return done
        if omit_self:
            if not pull or pair or not signal_args or not hasattr(_load_copy_engine(), "live_dispatch_prefix_remote_only"):
                raise ValueError("Remote-only dX requires the signaled pull bridge")
            _live_dispatch_call("prefix_remote_only", self.live_dispatch, remote.data_ptr(), local[chunk].data_ptr(),
                                counts.data_ptr(), local.shape[-1], chunk, local.shape[0], row_bytes,
                                *signal_args, stream.cuda_stream)
        elif pair:
            if not pull or chunk != 0 or local.shape[0] != 2:
                raise ValueError("A paired prefix requires two pull chunks")
            _live_dispatch_call("prefix_pair", self.live_dispatch, remote.data_ptr(), local.data_ptr(),
                                counts.data_ptr(), local.shape[-1], row_bytes,
                                *(signal_args or (None, None)), stream.cuda_stream)
        else:
            args = (self.live_dispatch, remote.data_ptr(), local[chunk].data_ptr(), counts.data_ptr(),
                    local.shape[-1], chunk, local.shape[0], row_bytes, pull)
            entry = "prefix_signals" if signal_args else "prefix"
            _live_dispatch_call(entry, *args, *signal_args, stream.cuda_stream)
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def prepare_native_count_readback(self, main):
        stream = _count_stream(self.device)
        if self.native_plan_ready is None:
            self.native_plan_ready = torch.cuda.Event()
            self.native_count_ready = torch.cuda.Event()
            self.native_plan_ready.record(main)
            self.native_count_ready.record(stream)
        return (self.host_counts, stream.cuda_stream, self.native_plan_ready.cuda_event,
                self.native_count_ready.cuda_event)

    def read_counts(self, counts, main, after_pack=False):
        if after_pack:
            self.host_counts.copy_(counts, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record(main)
            return ready
        stream = _count_stream(self.device)
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            self.host_counts.copy_(counts, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        return ready

    def announce_receive_ready(self, stream):
        if self.reusable is not None:
            stream.wait_event(self.reusable)
        _live_dispatch_call("ready", self.live_dispatch, stream.cuda_stream)

    def exchange_live_copy_engine(self, chunk, hidden, token_capacity, route_capacity, stream, ready_already=False, contiguous=False):
        _live_dispatch_call(
            "copy_engine_aligned" if contiguous else "copy_engine",
            self.live_dispatch, self.host_destinations.data_ptr(),
            self.outgoing[chunk].data_ptr(), self.host_counts.data_ptr(),
            chunk, self.outgoing.shape[0], hidden, token_capacity, route_capacity, ready_already, stream.cuda_stream,
        )
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def exchange_live(self, chunk, tokens, routes, hidden, token_capacity, route_capacity, stream):
        self._prepare_live_dispatch()
        chunks, peers, packet_bytes = self.outgoing.shape
        _live_dispatch_call(
            "exchange", self.live_dispatch, self.windows[1], chunk * peers * packet_bytes,
            self.outgoing[chunk].data_ptr(), tokens.data_ptr(), routes.data_ptr(),
            chunk, chunks, hidden, token_capacity, route_capacity, stream.cuda_stream,
        )
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def exchange_coalesced(self, stream):
        return self._exchange(self.outgoing, self.incoming, self.outgoing.shape[0] * self.outgoing.shape[-1], stream)

    def _exchange(self, outgoing, incoming, peer_bytes, stream):
        _call("exchange", self.comm, outgoing.data_ptr(), incoming.data_ptr(), peer_bytes, stream.cuda_stream)
        done = torch.cuda.Event()
        done.record(stream)
        return done

    def close(self, collective=False):
        if not self.comm and not self.buffers:
            return

        def drain():
            torch.cuda.synchronize(self.device)
            if collective:
                dist.barrier(group=self.group, device_ids=[self.device.index])
                torch.cuda.synchronize(self.device)

        drain()
        if self.live_dispatch:
            _live_dispatch_call("destroy", self.live_dispatch)
            self.live_dispatch = ct.c_void_p()
            drain()
        while self.windows:
            _call("unregister", self.comm, self.windows[-1])
            self.windows.pop()
        self.outgoing = self.incoming = self.signal_buffer = None
        if not self._owns_comm:
            self.comm = ct.c_void_p()
            drain()
        if self.comm:
            drain()
            if collective and not getattr(self, "_finalized", False):
                lib = _load()
                finalize = lib.pcclCommFinalize
                finalize.argtypes = [ct.c_void_p]
                finalize.restype = ct.c_int
                code = finalize(self.comm)
                if code:
                    raise RuntimeError(f"PCCL finalize failed ({code})")
                self._finalized = True
                drain()
            _call("destroy", self.comm)
            self.comm = ct.c_void_p()
            # All peers must finish destroying their mappings before any free.
            drain()
        while self.buffers:
            _call("free", self.buffers[-1])
            self.buffers.pop()
        drain()


def get_workspace(group, device, shape, main):
    key = (group, device, shape)
    if key not in _WORKSPACES:
        owner = next((w for (g, d, _), w in _WORKSPACES.items()
                      if g is group and d == device), None)
        _WORKSPACES[key] = Workspace(group, device, shape, owner)
    workspace = _WORKSPACES[key]
    if workspace.reusable is not None:
        main.wait_event(workspace.reusable)
    if workspace.peer_reusable is not None:
        main.wait_event(workspace.peer_reusable)
    return workspace


def close_workspaces():
    workspaces = list(_WORKSPACES.items())
    groups = {(workspace.group, workspace.device) for _, workspace in workspaces}
    # Synchronize every peer before any rank unregisters its windows.
    for group, device in sorted(groups, key=lambda item: tuple(dist.get_process_group_ranks(item[0]))):
        torch.cuda.synchronize(device)
        dist.barrier(group=group, device_ids=[device.index])
    for _, workspace in reversed(workspaces):
        workspace.close(collective=True)
    _WORKSPACES.clear()
