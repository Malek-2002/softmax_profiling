#pragma once
#include <stdint.h>
#include "softmax_configs.cuh"

// ──────────────────────────────────────────────
//  Warp-level primitives
// ──────────────────────────────────────────────

__inline__ __device__ float warp_allreduce_max(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
    }
    return __shfl_sync(0xffffffff, value, 0);
}

__inline__ __device__ float warp_allreduce_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }
    return __shfl_sync(0xffffffff, value, 0);
}

// ──────────────────────────────────────────────
//  Kernel  (one warp → one row)
//  Launch:  grid  = ceil(rows / warps_per_block)
//           block = BLOCK_SIZE  (multiple of 32)
// ──────────────────────────────────────────────
__global__ void softmax_warp_kernel(const float* data, float* result, int cols, int rows)
{
    const int tid  = threadIdx.x + blockIdx.x * blockDim.x;
    const int row  = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    if (row >= rows) return;

    const int base = row * cols;

    // get the max
    float row_max = -__FLT_MAX__;
    for (int i = lane; i < cols; i += WARP_SIZE) {
        row_max = fmaxf(row_max, data[base + i]);
    }
    row_max = warp_allreduce_max(row_max);

    // get exp sum
    float row_sum = 0.0f;
    for (int i = lane; i < cols; i += WARP_SIZE) {
        row_sum += expf(data[base + i] - row_max);
    }
    row_sum = warp_allreduce_sum(row_sum);

    // normalize 
    for (int i = lane; i < cols; i += WARP_SIZE) {
        result[base + i] = expf(data[base + i] - row_max) / row_sum;
    }
}


// ──────────────────────────────────────────────
//  Block-level primitives  (reduce → shared → warp-0 finishes)
// ──────────────────────────────────────────────

__inline__ __device__ float warp_reduce_max(float val) {
    for (int off = 16; off > 0; off >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, off));
    return val;
}

__inline__ __device__ float warp_reduce_sum(float val) {
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffff, val, off);
    return val;
}

// ──────────────────────────────────────────────
//  Kernel  (one block → one row)
//  Launch:  grid  = rows
//           block = BLOCK_SIZE
// ──────────────────────────────────────────────
__global__ void softmax_block_kernel(const float* __restrict__ data, float* __restrict__ result, int cols)
{
    const int tid    = threadIdx.x;
    const int warpId = tid >> 5;           // tid / WARP_SIZE
    const int lane   = tid & 31;           // tid % WARP_SIZE
    const int base   = blockIdx.x * cols;

    __shared__ float sh_max[BLOCK_SIZE / WARP_SIZE];
    __shared__ float sh_sum[BLOCK_SIZE / WARP_SIZE];
    __shared__ float s_max;
    __shared__ float s_sum;

    // get max for all the row elements
    float val = -__FLT_MAX__;
    for (int i = tid; i < cols; i += BLOCK_SIZE) {
        val = fmaxf(val, data[base + i]);
    }
    
    val = warp_reduce_max(val);
    if (lane == 0) sh_max[warpId] = val;
    __syncthreads();

    if (warpId == 0) {
        val = (lane < BLOCK_SIZE / WARP_SIZE) ? sh_max[lane] : -__FLT_MAX__;
        val = warp_reduce_max(val);
        if (lane == 0) s_max = val;
    }
    __syncthreads();

    // get the exp sum for all the row elements
    float sum = 0.0f;
    for (int i = tid; i < cols; i += BLOCK_SIZE) {
        float e = expf(data[base + i] - s_max);
        result[base + i] = e;          // stash exp values
        sum += e;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) sh_sum[warpId] = sum;
    __syncthreads();

    if (warpId == 0) {
        sum = (lane < BLOCK_SIZE / WARP_SIZE) ? sh_sum[lane] : 0.0f;
        sum = warp_reduce_sum(sum);
        if (lane == 0) s_sum = sum;
    }
    __syncthreads();

    // now normalize
    for (int i = tid; i < cols; i += BLOCK_SIZE) {
        result[base + i] /= s_sum;
    }
}
