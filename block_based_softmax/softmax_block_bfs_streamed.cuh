#pragma once
#include "../kernels/softmax_kernels.cuh"

inline void softmax_block_streamed_bfs(const float* h_data, float* h_result, int cols, int rows, int rows_per_chunck=1024)
{
    const size_t STREAM_CHUNK_SIZE = (size_t)rows_per_chunck * cols;

    // allocate 2 sets of device buffers for double buffering
    float *dev_data_0, *dev_result_0;
    float *dev_data_1, *dev_result_1;

    cudaMalloc((void**)&dev_data_0, STREAM_CHUNK_SIZE * sizeof(float));
    cudaMalloc((void**)&dev_result_0, STREAM_CHUNK_SIZE * sizeof(float));
    cudaMalloc((void**)&dev_data_1, STREAM_CHUNK_SIZE * sizeof(float));
    cudaMalloc((void**)&dev_result_1, STREAM_CHUNK_SIZE * sizeof(float));

    // initialize two streams
    cudaStream_t stream0, stream1;
    cudaStreamCreate(&stream0);
    cudaStreamCreate(&stream1);

    // loop through the total rows, processing 2 chunks at a time using BFS pattern
    for (int i = 0; i < rows; i += rows_per_chunck * 2) {
        
        // first: calculate sizes and offsets
        int chunk0_rows = min(rows_per_chunck, rows - i);
        size_t chunk0_elements = (size_t)chunk0_rows * cols;
        size_t offset0 = (size_t)i * cols;

        int i1 = i + rows_per_chunck;
        int chunk1_rows = (i1 < rows) ? min(rows_per_chunck, rows - i1) : 0;
        size_t chunk1_elements = (size_t)chunk1_rows * cols;
        size_t offset1 = (size_t)i1 * cols;

        // transfer data from host to device (H2D)
        if (chunk0_rows > 0) {
            cudaMemcpyAsync(dev_data_0, h_data + offset0, chunk0_elements * sizeof(float), cudaMemcpyHostToDevice, stream0);
        }
        if (chunk1_rows > 0) {
            cudaMemcpyAsync(dev_data_1, h_data + offset1, chunk1_elements * sizeof(float), cudaMemcpyHostToDevice, stream1);
        }

        // launch the kernels 
        if (chunk0_rows > 0) {
            softmax_block_kernel<<<chunk0_rows, BLOCK_SIZE, 0, stream0>>>(dev_data_0, dev_result_0, cols);
        }
        if (chunk1_rows > 0) {
            softmax_block_kernel<<<chunk1_rows, BLOCK_SIZE, 0, stream1>>>(dev_data_1, dev_result_1, cols);
        }

        // transfer data back from device to host (D2H)
        if (chunk0_rows > 0) {
            cudaMemcpyAsync(h_result + offset0, dev_result_0, chunk0_elements * sizeof(float), cudaMemcpyDeviceToHost, stream0);
        }
        if (chunk1_rows > 0) {
            cudaMemcpyAsync(h_result + offset1, dev_result_1, chunk1_elements * sizeof(float), cudaMemcpyDeviceToHost, stream1);
        }
    }

    // synchronize and clean up
    cudaStreamSynchronize(stream0);
    cudaStreamSynchronize(stream1);

    cudaStreamDestroy(stream0);
    cudaStreamDestroy(stream1);

    cudaFree(dev_data_0);
    cudaFree(dev_result_0);
    cudaFree(dev_data_1);
    cudaFree(dev_result_1);
}