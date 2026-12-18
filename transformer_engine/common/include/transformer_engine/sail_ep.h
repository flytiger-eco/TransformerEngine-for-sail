/*************************************************************************
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * See LICENSE for license information.
 ************************************************************************/

/*! \file sail_ep.h
 *  \brief SAIL BF16 transport for an intra-node group of eight peers.
 */
#ifndef TRANSFORMER_ENGINE_SAIL_EP_H_
#define TRANSFORMER_ENGINE_SAIL_EP_H_

#include <cuda_runtime_api.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*! Required byte alignment for the BF16 data and all peer base addresses. */
enum { NVTE_SAIL_EP8_ALIGNMENT = 512 };

/*! Whether this library contains the PPU sm_89 kernels. */
int nvte_sail_ep8_available(void);

/*! Move contiguous BF16 rows of width 2048 using a trusted, validated route plan.
 *  peers is a host array of eight device pointers to [9 * capacity, 2048].
 *  For nonempty transfers, data [rows, 2048] and all peers must be 512-byte
 *  aligned. rank is in [0, 8) and capacity is in [1, INT_MAX / 8].
 *  The caller validates the naturally aligned route and optional links arrays
 *  of length rows. Each route has a source rank in [0, 8) in the upper 32 bits
 *  and a unique slot in [0, capacity * 8) in the lower 32 bits for that rank.
 *  Pull (1) reads slot / 8. Optional links form disjoint forward chains for
 *  the same source token. A head stores next_row + 1 or zero for end. Other
 *  rows store the bitwise complement of that encoding. Push (0) writes row
 *  capacity + slot and ignores links. Device arrays must not overlap.
 *  Keep allocations alive until stream completion and synchronize peers
 *  before reuse. Invalid host arguments return cudaErrorInvalidValue.
 */
cudaError_t nvte_sail_ep8_move(void *const *peers, void *data, const int64_t *route,
                               const int32_t *links, int rows, int rank, int capacity, int pull,
                               cudaStream_t stream);

/*! Reduce [tokens, 8, 2048] BF16 slots in slot order to [tokens, 2048].
 *  Nonempty buffers must be disjoint, 8-byte aligned and live until stream completion.
 */
cudaError_t nvte_sail_ep8_reduce(const void *slots, void *output, int64_t tokens,
                                 cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // TRANSFORMER_ENGINE_SAIL_EP_H_
