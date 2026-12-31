"""Stream ownership, cached expert pointers and grouped expert GEMMs."""

from functools import lru_cache

import torch
import torch.distributed as dist


@lru_cache(None)
def comm_stream(device):
    return torch.cuda.Stream(device=device)


def enqueue(output, input, group, stream, ready=None):
    with torch.cuda.stream(stream):
        if ready is not None:
            stream.wait_event(ready)
        dist.all_to_all_single(output, input, group=group)
        done = torch.cuda.Event()
        done.record(stream)
    return done


def expert_wgrad(dy, x, rows, out, pointers, accumulate):
    from .grouped_gemm import grouped_wgrad, wgrad_config

    config = wgrad_config(dy.shape[1], x.shape[1])
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        grouped_wgrad(dy, x, out, rows, pointers, accumulate, **config)


@lru_cache(maxsize=512)
def _stable_pointer_table(device, stream, addresses):
    # The stream is part of the key so consumers share ordering with the
    # first upload. The addresses, rather than tensor identity, detect
    # replaced parameter and main-gradient storage.
    return torch.tensor(addresses, device="cpu", dtype=torch.int64).to(device, non_blocking=True)


def pointers(values, cache=False):
    device = values[0].device
    if cache:
        addresses = tuple(value.data_ptr() for value in values)
        return _stable_pointer_table(
            device, torch.cuda.current_stream(device).cuda_stream, addresses
        )
    return torch.tensor([x.data_ptr() for x in values], device="cpu", dtype=torch.int64).to(
        device, non_blocking=True
    )


def gemm(x, w, rows, tiles, pointers, transpose=False):
    from .grouped_gemm import gemm_config, grouped_bf16

    n, k = (w.shape[2], w.shape[1]) if transpose else w.shape[1:]
    out = torch.empty((x.shape[0], n), device=x.device, dtype=x.dtype)

    config = gemm_config(n, k)
    with torch.cuda.device(x.device):
        torch.cuda.current_blas_handle()
        grouped_bf16(x, out, rows, tiles, pointers, transpose, **config)
    return out
