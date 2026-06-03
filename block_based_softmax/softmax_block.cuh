#pragma once
#include "../kernels/softmax_kernels.cuh"

// ──────────────────────────────────────────────
//  Host wrapper
// ──────────────────────────────────────────────
inline void softmax_block(const float* h_data, float* h_result, int cols, int rows)
{
    const int FULL_SIZE = (cols * rows);

    // define the device memory 
    float *dev_data, *dev_result;
    cudaMalloc((void**)&dev_data, FULL_SIZE * sizeof(float));
    cudaMalloc((void**)&dev_result, FULL_SIZE * sizeof(float));

    // transform the data from host to device
    cudaMemcpy(dev_data, h_data, FULL_SIZE * sizeof(float), cudaMemcpyHostToDevice);
    
    // get the grid size (no. blocks)
    int grid_size = rows;

    // luanch the kernel to get the result 
    softmax_block_kernel<<<grid_size, BLOCK_SIZE>>>(dev_data, dev_result, cols);
    cudaDeviceSynchronize();

    // transfom the result arr from device to host
    cudaMemcpy(h_result, dev_result, FULL_SIZE * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(dev_data);
    cudaFree(dev_result);
}
