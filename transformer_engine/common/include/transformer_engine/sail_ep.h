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

/*! Whether this library contains the PPU sm_89 kernels. */
int nvte_sail_ep8_available(void);

/*! Move contiguous BF16 rows of width 2048 using a trusted, validated route plan.
 *  peers is a host array of eight device pointers to [9 * capacity, 2048].
 *  route[i] stores the source rank in its upper 32 bits and token * 8 + slot
 *  in its lower bits. Pull reads the source token, optionally zeroes padding
 *  from probs and follows the packed fanout links. Push writes one slot per row.
 *  The caller owns the buffers and synchronizes peers before reuse.
 */
cudaError_t nvte_sail_ep8_move(void *const *peers, void *data, const int64_t *route,
                               const float *probs, const int32_t *links, int rows, int rank,
                               int capacity, int pull, cudaStream_t stream);

/*! Reduce [tokens, 8, 2048] BF16 slots in slot order to [tokens, 2048]. */
cudaError_t nvte_sail_ep8_reduce(const void *slots, void *output, int64_t tokens,
                                 cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // TRANSFORMER_ENGINE_SAIL_EP_H_
