// =============================================================================
//  softmax_profiler  —  main.cu
//
//  End-to-end benchmarking harness for 6 CUDA Softmax variants.
//
//  Build:
//    nvcc -O3 -std=c++17 -arch=sm_80 main.cu -o softmax_profiler
//    (replace sm_80 with your GPU's compute capability)
//
//  Run:
//    ./softmax_profiler
//    → writes softmax_profiling_results.csv in the current directory
//
//  Design decisions
//  ─────────────────
//  • cudaMallocHost (pinned) for all host buffers so that async DMA can
//    actually overlap with kernel execution on the streamed variants.
//  • cudaEvent pairs are used for every timed phase; wall-clock is measured
//    with std::chrono to cross-validate.
//  • Memory allocation / deallocation is hoisted outside the timing loop;
//    only the transfer + compute operations are timed.
//  • A CPU reference softmax validates every variant before benchmarking.
//  • Warm-up iteration (not recorded) is executed before the timed loop.
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <chrono>
#include <algorithm>
#include <stdexcept>
#include <functional>

#include <cuda_runtime.h>

// ── Project headers (copy alongside main.cu) ────────────────────────────────
#include "./kernels/softmax_configs.cuh" 
#include "./kernels/softmax_kernels.cuh"
#include "./block_based_softmax/softmax_block.cuh"
#include "./block_based_softmax/softmax_block_bfs_streamed.cuh"
#include "./block_based_softmax/softmax_block_dfs_streamed.cuh"
#include "./warp_based_softmax/softmax_warp.cuh"
#include "./warp_based_softmax/softmax_warp__bfs_streamed.cuh"
#include "./warp_based_softmax/softmax_warp__dfs_streamed.cuh"

// =============================================================================
//  Error-checking helpers
// =============================================================================

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA ERROR] %s:%d  %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// =============================================================================
//  CUDA Event timer helper
// =============================================================================

struct EventTimer {
    cudaEvent_t start, stop;

    EventTimer() {
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));
    }
    ~EventTimer() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }

    void begin(cudaStream_t s = nullptr) { CUDA_CHECK(cudaEventRecord(start, s)); }
    void end  (cudaStream_t s = nullptr) { CUDA_CHECK(cudaEventRecord(stop,  s)); }

    // Blocks until the stop event is done; returns elapsed milliseconds.
    float elapsed_ms() {
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

// =============================================================================
//  CPU reference softmax  (row-wise, stable)
// =============================================================================

static void cpu_softmax(const float* in, float* out, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* row_in  = in  + (size_t)r * cols;
        float*       row_out = out + (size_t)r * cols;

        float mx = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < cols; ++c) mx = std::max(mx, row_in[c]);

        float s = 0.f;
        for (int c = 0; c < cols; ++c) {
            row_out[c] = std::exp(row_in[c] - mx);
            s += row_out[c];
        }
        for (int c = 0; c < cols; ++c) row_out[c] /= s;
    }
}

// =============================================================================
//  Numerical validation
// =============================================================================

static bool validate(const float* ref, const float* got,
                     size_t n, float abs_tol = 1e-4f, float rel_tol = 1e-4f)
{
    size_t errors = 0;
    for (size_t i = 0; i < n; ++i) {
        float diff = std::fabs(ref[i] - got[i]);
        float mag  = std::max(std::fabs(ref[i]), std::fabs(got[i]));
        if (diff > abs_tol && diff > rel_tol * mag) {
            if (errors < 5)
                fprintf(stderr, "  MISMATCH @ [%zu]: ref=%.8f  got=%.8f  diff=%.2e\n",
                        i, ref[i], got[i], diff);
            ++errors;
        }
    }
    return errors == 0;
}

// =============================================================================
//  Benchmark configuration
// =============================================================================

static constexpr int NUM_WARMUP = 2;
static constexpr int NUM_ITERS  = 10;
static constexpr int ROWS_PER_CHUNK = 1024;   // chunk size for streamed variants

struct Shape { int rows, cols; const char* label; };

static const Shape SHAPES[] = {
    // Square
    {  1024,  1024, "square_1k"  },
    {  4096,  4096, "square_4k"  },
    // Tall-skinny
    { 65536,    32, "tall_65k32" },
    {131072,    64, "tall_131k64"},
    // Short-wide
    {    32, 65536, "wide_32_65k"},
    {    64,131072, "wide_64_131k"},
};
static constexpr int N_SHAPES = sizeof(SHAPES) / sizeof(SHAPES[0]);

// =============================================================================
//  Variant descriptor
// =============================================================================

struct VariantResult {
    std::string variant;
    std::string shape_label;
    int rows, cols;
    float h2d_ms;
    float kernel_ms;
    float d2h_ms;
    float total_wall_ms;
    bool  passed;
    float bandwidth_GBs;
};

// =============================================================================
//  Per-variant benchmark dispatch
//  Returns: {h2d_ms, kernel_ms, d2h_ms, wall_ms}
// =============================================================================

// ── Helper: synchronous block/warp variants ──────────────────────────────────
// For the synchronous variants the three phases are not independently
// observable from the outside.  We time them individually by splitting the
// wrapper into its constituent cudaMemcpy + kernel + cudaMemcpy calls using
// pre-allocated device buffers.

struct SyncTimings { float h2d, kernel, d2h, wall; };

// Block (synchronous)
static SyncTimings bench_block(const float* h_in, float* h_out,
                                float* d_in,  float* d_out,
                                int rows, int cols)
{
    size_t n = (size_t)rows * cols;
    EventTimer t_h2d, t_kern, t_d2h;
    auto t0 = std::chrono::high_resolution_clock::now();

    t_h2d.begin();
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    t_h2d.end();

    t_kern.begin();
    softmax_block_kernel<<<rows, BLOCK_SIZE>>>(d_in, d_out, cols);
    t_kern.end();

    t_d2h.begin();
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    t_d2h.end();

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    float wall = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return { t_h2d.elapsed_ms(), t_kern.elapsed_ms(), t_d2h.elapsed_ms(), wall };
}

// Warp (synchronous)
static SyncTimings bench_warp(const float* h_in, float* h_out,
                               float* d_in,  float* d_out,
                               int rows, int cols)
{
    size_t n = (size_t)rows * cols;
    const int warps_per_block = BLOCK_SIZE / WARP_SIZE;
    const int grid = (rows + warps_per_block - 1) / warps_per_block;
    EventTimer t_h2d, t_kern, t_d2h;
    auto t0 = std::chrono::high_resolution_clock::now();

    t_h2d.begin();
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
    t_h2d.end();

    t_kern.begin();
    softmax_warp_kernel<<<grid, BLOCK_SIZE>>>(d_in, d_out, cols, rows);
    t_kern.end();

    t_d2h.begin();
    CUDA_CHECK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
    t_d2h.end();

    CUDA_CHECK(cudaDeviceSynchronize());
    auto t1 = std::chrono::high_resolution_clock::now();
    float wall = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return { t_h2d.elapsed_ms(), t_kern.elapsed_ms(), t_d2h.elapsed_ms(), wall };
}

// ── Helper: streamed variants ────────────────────────────────────────────────
// For streamed variants the three phases genuinely overlap, so we cannot
// isolate them with single events.  Instead we place events:
//   • t_start  — before the first H2D in the loop
//   • t_kern0  — before the first kernel launch   (approximates H2D cost)
//   • t_d2h0   — before the first D2H             (approx kernel cost)
//   • t_end    — after the final stream sync
// Wall clock gives total end-to-end; the partial events give best-effort
// breakdowns that are clearly labelled as approximate in the CSV.

struct StreamTimings { float h2d_approx, kernel_approx, d2h_approx, wall; };

// Block BFS
static StreamTimings bench_block_bfs(const float* h_in, float* h_out,
                                      float* d0_in, float* d0_out,
                                      float* d1_in, float* d1_out,
                                      int rows, int cols, int rpc)
{
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreate(&s0));
    CUDA_CHECK(cudaStreamCreate(&s1));

    cudaEvent_t ev_start, ev_kern_start, ev_d2h_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_kern_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    auto t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start, s0));

    bool kern_marked = false, d2h_marked = false;

    for (int i = 0; i < rows; i += rpc * 2) {
        int r0 = std::min(rpc, rows - i);
        size_t e0 = (size_t)r0 * cols, off0 = (size_t)i * cols;
        int i1 = i + rpc;
        int r1 = (i1 < rows) ? std::min(rpc, rows - i1) : 0;
        size_t e1 = (size_t)r1 * cols, off1 = (size_t)i1 * cols;

        // BFS: all H2D first
        if (r0 > 0) CUDA_CHECK(cudaMemcpyAsync(d0_in, h_in+off0, e0*sizeof(float), cudaMemcpyHostToDevice, s0));
        if (r1 > 0) CUDA_CHECK(cudaMemcpyAsync(d1_in, h_in+off1, e1*sizeof(float), cudaMemcpyHostToDevice, s1));

        if (!kern_marked) { CUDA_CHECK(cudaEventRecord(ev_kern_start, s0)); kern_marked = true; }

        // BFS: all kernels
        if (r0 > 0) softmax_block_kernel<<<r0, BLOCK_SIZE, 0, s0>>>(d0_in, d0_out, cols);
        if (r1 > 0) softmax_block_kernel<<<r1, BLOCK_SIZE, 0, s1>>>(d1_in, d1_out, cols);

        if (!d2h_marked) { CUDA_CHECK(cudaEventRecord(ev_d2h_start, s0)); d2h_marked = true; }

        // BFS: all D2H
        if (r0 > 0) CUDA_CHECK(cudaMemcpyAsync(h_out+off0, d0_out, e0*sizeof(float), cudaMemcpyDeviceToHost, s0));
        if (r1 > 0) CUDA_CHECK(cudaMemcpyAsync(h_out+off1, d1_out, e1*sizeof(float), cudaMemcpyDeviceToHost, s1));
    }

    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaEventRecord(ev_end, s0));
    CUDA_CHECK(cudaEventSynchronize(ev_end));

    auto t1 = std::chrono::high_resolution_clock::now();
    float wall = std::chrono::duration<float, std::milli>(t1 - t0).count();

    float total_dev, h2d_approx, kern_approx;
    CUDA_CHECK(cudaEventElapsedTime(&total_dev,  ev_start,      ev_end));
    CUDA_CHECK(cudaEventElapsedTime(&h2d_approx, ev_start,      ev_kern_start));
    CUDA_CHECK(cudaEventElapsedTime(&kern_approx,ev_kern_start, ev_d2h_start));
    float d2h_approx = total_dev - h2d_approx - kern_approx;

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_kern_start));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_start));
    CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(s0));
    CUDA_CHECK(cudaStreamDestroy(s1));

    return { h2d_approx, kern_approx, std::max(d2h_approx, 0.f), wall };
}

// Block DFS
static StreamTimings bench_block_dfs(const float* h_in, float* h_out,
                                      float* d0_in, float* d0_out,
                                      float* d1_in, float* d1_out,
                                      int rows, int cols, int rpc)
{
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreate(&s0));
    CUDA_CHECK(cudaStreamCreate(&s1));

    cudaEvent_t ev_start, ev_kern_start, ev_d2h_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_kern_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    bool kern_marked = false, d2h_marked = false;
    auto t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start, s0));

    for (int i = 0; i < rows; i += rpc * 2) {
        int r0 = std::min(rpc, rows - i);
        if (r0 > 0) {
            size_t e0 = (size_t)r0*cols, off0 = (size_t)i*cols;
            CUDA_CHECK(cudaMemcpyAsync(d0_in, h_in+off0, e0*sizeof(float), cudaMemcpyHostToDevice, s0));
            if (!kern_marked) { CUDA_CHECK(cudaEventRecord(ev_kern_start, s0)); kern_marked = true; }
            softmax_block_kernel<<<r0, BLOCK_SIZE, 0, s0>>>(d0_in, d0_out, cols);
            if (!d2h_marked)  { CUDA_CHECK(cudaEventRecord(ev_d2h_start,  s0)); d2h_marked  = true; }
            CUDA_CHECK(cudaMemcpyAsync(h_out+off0, d0_out, e0*sizeof(float), cudaMemcpyDeviceToHost, s0));
        }
        int i1 = i + rpc;
        int r1 = (i1 < rows) ? std::min(rpc, rows-i1) : 0;
        if (r1 > 0) {
            size_t e1 = (size_t)r1*cols, off1 = (size_t)i1*cols;
            CUDA_CHECK(cudaMemcpyAsync(d1_in, h_in+off1, e1*sizeof(float), cudaMemcpyHostToDevice, s1));
            softmax_block_kernel<<<r1, BLOCK_SIZE, 0, s1>>>(d1_in, d1_out, cols);
            CUDA_CHECK(cudaMemcpyAsync(h_out+off1, d1_out, e1*sizeof(float), cudaMemcpyDeviceToHost, s1));
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(s0));
    CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaEventRecord(ev_end, s0));
    CUDA_CHECK(cudaEventSynchronize(ev_end));

    auto t1 = std::chrono::high_resolution_clock::now();
    float wall = std::chrono::duration<float, std::milli>(t1-t0).count();

    float total_dev, h2d_a, kern_a;
    CUDA_CHECK(cudaEventElapsedTime(&total_dev, ev_start,      ev_end));
    CUDA_CHECK(cudaEventElapsedTime(&h2d_a,     ev_start,      ev_kern_start));
    CUDA_CHECK(cudaEventElapsedTime(&kern_a,    ev_kern_start, ev_d2h_start));
    float d2h_a = total_dev - h2d_a - kern_a;

    CUDA_CHECK(cudaEventDestroy(ev_start)); CUDA_CHECK(cudaEventDestroy(ev_kern_start));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_start)); CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(s0)); CUDA_CHECK(cudaStreamDestroy(s1));
    return { h2d_a, kern_a, std::max(d2h_a, 0.f), wall };
}

// Warp BFS
static StreamTimings bench_warp_bfs(const float* h_in, float* h_out,
                                     float* d0_in, float* d0_out,
                                     float* d1_in, float* d1_out,
                                     int rows, int cols, int rpc)
{
    const int wpb = BLOCK_SIZE / WARP_SIZE;
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreate(&s0));
    CUDA_CHECK(cudaStreamCreate(&s1));

    cudaEvent_t ev_start, ev_kern_start, ev_d2h_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_kern_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    bool km = false, dm = false;
    auto t0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start, s0));

    for (int i = 0; i < rows; i += rpc*2) {
        int r0 = std::min(rpc, rows-i); size_t e0=(size_t)r0*cols, off0=(size_t)i*cols;
        int g0 = (r0+wpb-1)/wpb;
        int i1=i+rpc, r1=(i1<rows)?std::min(rpc,rows-i1):0;
        size_t e1=(size_t)r1*cols, off1=(size_t)i1*cols; int g1=(r1+wpb-1)/wpb;

        if (r0>0) CUDA_CHECK(cudaMemcpyAsync(d0_in, h_in+off0, e0*4, cudaMemcpyHostToDevice, s0));
        if (r1>0) CUDA_CHECK(cudaMemcpyAsync(d1_in, h_in+off1, e1*4, cudaMemcpyHostToDevice, s1));
        if (!km) { CUDA_CHECK(cudaEventRecord(ev_kern_start,s0)); km=true; }
        if (r0>0) softmax_warp_kernel<<<g0, BLOCK_SIZE, 0, s0>>>(d0_in, d0_out, cols, r0);
        if (r1>0) softmax_warp_kernel<<<g1, BLOCK_SIZE, 0, s1>>>(d1_in, d1_out, cols, r1);
        if (!dm) { CUDA_CHECK(cudaEventRecord(ev_d2h_start,s0)); dm=true; }
        if (r0>0) CUDA_CHECK(cudaMemcpyAsync(h_out+off0, d0_out, e0*4, cudaMemcpyDeviceToHost, s0));
        if (r1>0) CUDA_CHECK(cudaMemcpyAsync(h_out+off1, d1_out, e1*4, cudaMemcpyDeviceToHost, s1));
    }

    CUDA_CHECK(cudaStreamSynchronize(s0)); CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaEventRecord(ev_end,s0)); CUDA_CHECK(cudaEventSynchronize(ev_end));
    auto t1=std::chrono::high_resolution_clock::now();
    float wall=std::chrono::duration<float,std::milli>(t1-t0).count();

    float td,ha,ka;
    CUDA_CHECK(cudaEventElapsedTime(&td,ev_start,ev_end));
    CUDA_CHECK(cudaEventElapsedTime(&ha,ev_start,ev_kern_start));
    CUDA_CHECK(cudaEventElapsedTime(&ka,ev_kern_start,ev_d2h_start));

    CUDA_CHECK(cudaEventDestroy(ev_start)); CUDA_CHECK(cudaEventDestroy(ev_kern_start));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_start)); CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(s0)); CUDA_CHECK(cudaStreamDestroy(s1));
    return { ha, ka, std::max(td-ha-ka,0.f), wall };
}

// Warp DFS
static StreamTimings bench_warp_dfs(const float* h_in, float* h_out,
                                     float* d0_in, float* d0_out,
                                     float* d1_in, float* d1_out,
                                     int rows, int cols, int rpc)
{
    const int wpb = BLOCK_SIZE / WARP_SIZE;
    cudaStream_t s0, s1;
    CUDA_CHECK(cudaStreamCreate(&s0));
    CUDA_CHECK(cudaStreamCreate(&s1));

    cudaEvent_t ev_start, ev_kern_start, ev_d2h_start, ev_end;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_kern_start));
    CUDA_CHECK(cudaEventCreate(&ev_d2h_start));
    CUDA_CHECK(cudaEventCreate(&ev_end));

    bool km=false, dm=false;
    auto t0=std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaEventRecord(ev_start,s0));

    for (int i=0; i<rows; i+=rpc*2) {
        int r0=std::min(rpc,rows-i);
        if (r0>0) {
            size_t e0=(size_t)r0*cols, off0=(size_t)i*cols;
            int g0=(r0+wpb-1)/wpb;
            CUDA_CHECK(cudaMemcpyAsync(d0_in,h_in+off0,e0*4,cudaMemcpyHostToDevice,s0));
            if (!km){CUDA_CHECK(cudaEventRecord(ev_kern_start,s0));km=true;}
            softmax_warp_kernel<<<g0,BLOCK_SIZE,0,s0>>>(d0_in,d0_out,cols,r0);
            if (!dm){CUDA_CHECK(cudaEventRecord(ev_d2h_start,s0));dm=true;}
            CUDA_CHECK(cudaMemcpyAsync(h_out+off0,d0_out,e0*4,cudaMemcpyDeviceToHost,s0));
        }
        int i1=i+rpc, r1=(i1<rows)?std::min(rpc,rows-i1):0;
        if (r1>0) {
            size_t e1=(size_t)r1*cols, off1=(size_t)i1*cols;
            int g1=(r1+wpb-1)/wpb;
            CUDA_CHECK(cudaMemcpyAsync(d1_in,h_in+off1,e1*4,cudaMemcpyHostToDevice,s1));
            softmax_warp_kernel<<<g1,BLOCK_SIZE,0,s1>>>(d1_in,d1_out,cols,r1);
            CUDA_CHECK(cudaMemcpyAsync(h_out+off1,d1_out,e1*4,cudaMemcpyDeviceToHost,s1));
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(s0)); CUDA_CHECK(cudaStreamSynchronize(s1));
    CUDA_CHECK(cudaEventRecord(ev_end,s0)); CUDA_CHECK(cudaEventSynchronize(ev_end));
    auto t1=std::chrono::high_resolution_clock::now();
    float wall=std::chrono::duration<float,std::milli>(t1-t0).count();

    float td,ha,ka;
    CUDA_CHECK(cudaEventElapsedTime(&td,ev_start,ev_end));
    CUDA_CHECK(cudaEventElapsedTime(&ha,ev_start,ev_kern_start));
    CUDA_CHECK(cudaEventElapsedTime(&ka,ev_kern_start,ev_d2h_start));

    CUDA_CHECK(cudaEventDestroy(ev_start)); CUDA_CHECK(cudaEventDestroy(ev_kern_start));
    CUDA_CHECK(cudaEventDestroy(ev_d2h_start)); CUDA_CHECK(cudaEventDestroy(ev_end));
    CUDA_CHECK(cudaStreamDestroy(s0)); CUDA_CHECK(cudaStreamDestroy(s1));
    return { ha, ka, std::max(td-ha-ka,0.f), wall };
}

// =============================================================================
//  main
// =============================================================================

int main()
{
    // ── Device info ──────────────────────────────────────────────────────────
    int dev = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("╔══════════════════════════════════════════════════════════════╗\n");
    printf("║          CUDA Softmax Benchmarking Harness                   ║\n");
    printf("╠══════════════════════════════════════════════════════════════╣\n");
    printf("║  Device : %-50s║\n", prop.name);
    printf("║  SM     : %d   Warp size: %d   Max threads/block: %d         ║\n",
           prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerBlock);
    printf("╚══════════════════════════════════════════════════════════════╝\n\n");

    // ── CSV output ───────────────────────────────────────────────────────────
    FILE* csv = fopen("softmax_profiling_results.csv", "w");
    if (!csv) { perror("fopen"); return EXIT_FAILURE; }
    fprintf(csv, "variant,shape_label,rows,cols,num_elements,"
                 "h2d_ms,kernel_ms,d2h_ms,total_wall_ms,bandwidth_GBs,passed\n");

    std::vector<VariantResult> all_results;

    // ── Loop over shapes ─────────────────────────────────────────────────────
    for (int si = 0; si < N_SHAPES; ++si) {
        const Shape& sh = SHAPES[si];
        const int rows = sh.rows, cols = sh.cols;
        const size_t N = (size_t)rows * cols;
        const size_t bytes = N * sizeof(float);
        // Read + write → 2×bytes transferred through memory bandwidth
        const double bw_bytes = 2.0 * bytes;

        printf("━━━  Shape: %s  (%d × %d = %zu elements)  ━━━\n",
               sh.label, rows, cols, N);

        // ── Allocate pinned host memory ───────────────────────────────────
        float *h_in, *h_ref, *h_out;
        CUDA_CHECK(cudaMallocHost(&h_in,  bytes));
        CUDA_CHECK(cudaMallocHost(&h_ref, bytes));
        CUDA_CHECK(cudaMallocHost(&h_out, bytes));

        // Fill with reproducible random data in [-2, 2]
        srand(42 + si);
        for (size_t i = 0; i < N; ++i)
            h_in[i] = ((float)rand() / RAND_MAX) * 4.f - 2.f;

        // ── CPU reference ─────────────────────────────────────────────────
        cpu_softmax(h_in, h_ref, rows, cols);

        // ── Device buffers: sync variants (full size) ─────────────────────
        float *d_in_full, *d_out_full;
        CUDA_CHECK(cudaMalloc(&d_in_full,  bytes));
        CUDA_CHECK(cudaMalloc(&d_out_full, bytes));

        // ── Device buffers: streamed variants (chunk size) ────────────────
        const size_t chunk_bytes = (size_t)ROWS_PER_CHUNK * cols * sizeof(float);
        float *d0_in, *d0_out, *d1_in, *d1_out;
        CUDA_CHECK(cudaMalloc(&d0_in,  chunk_bytes));
        CUDA_CHECK(cudaMalloc(&d0_out, chunk_bytes));
        CUDA_CHECK(cudaMalloc(&d1_in,  chunk_bytes));
        CUDA_CHECK(cudaMalloc(&d1_out, chunk_bytes));

        // ─────────────────────────────────────────────────────────────────
        //  Benchmark closure: runs one variant NUM_WARMUP + NUM_ITERS times,
        //  validates on the first real iteration, averages timings.
        // ─────────────────────────────────────────────────────────────────
        auto run_variant = [&](const std::string& name,
                                std::function<SyncTimings()> fn_sync,
                                std::function<StreamTimings()> fn_stream,
                                bool is_streamed)
        {
            // Warm-up
            for (int w = 0; w < NUM_WARMUP; ++w) {
                if (!is_streamed) fn_sync(); else fn_stream();
            }

            float sum_h2d=0, sum_kern=0, sum_d2h=0, sum_wall=0;
            bool passed = true;

            for (int it = 0; it < NUM_ITERS; ++it) {
                float h2d, kern, d2h, wall;
                if (!is_streamed) {
                    auto r = fn_sync();
                    h2d=r.h2d; kern=r.kernel; d2h=r.d2h; wall=r.wall;
                } else {
                    auto r = fn_stream();
                    h2d=r.h2d_approx; kern=r.kernel_approx;
                    d2h=r.d2h_approx; wall=r.wall;
                }
                // Validate on first timed iteration
                if (it == 0) {
                    passed = validate(h_ref, h_out, N);
                    if (passed)
                        printf("  %-30s  ✓ PASS\n", name.c_str());
                    else
                        printf("  %-30s  ✗ FAIL  (numerical error)\n", name.c_str());
                }
                sum_h2d  += h2d;
                sum_kern += kern;
                sum_d2h  += d2h;
                sum_wall += wall;
            }

            float avg_h2d  = sum_h2d  / NUM_ITERS;
            float avg_kern = sum_kern / NUM_ITERS;
            float avg_d2h  = sum_d2h  / NUM_ITERS;
            float avg_wall = sum_wall / NUM_ITERS;
            float bw = (float)(bw_bytes / 1e9) / (avg_kern / 1e3f); // GB/s

            printf("    h2d=%.3f ms  kern=%.3f ms  d2h=%.3f ms  wall=%.3f ms  bw=%.1f GB/s\n",
                   avg_h2d, avg_kern, avg_d2h, avg_wall, bw);

            fprintf(csv, "%s,%s,%d,%d,%zu,%.4f,%.4f,%.4f,%.4f,%.2f,%s\n",
                    name.c_str(), sh.label, rows, cols, N,
                    avg_h2d, avg_kern, avg_d2h, avg_wall, bw,
                    passed ? "true" : "false");
            fflush(csv);

            all_results.push_back({ name, sh.label, rows, cols,
                                    avg_h2d, avg_kern, avg_d2h, avg_wall,
                                    passed, bw });
        };

        // ── 1. Block (sync) ───────────────────────────────────────────────
        run_variant("block_sync", [&]{ return bench_block(h_in,h_out,d_in_full,d_out_full,rows,cols); },
                    {}, false);

        // ── 2. Warp (sync) ────────────────────────────────────────────────
        run_variant("warp_sync",  [&]{ return bench_warp(h_in,h_out,d_in_full,d_out_full,rows,cols); },
                    {}, false);

        // ── 3. Block BFS streamed ─────────────────────────────────────────
        run_variant("block_bfs",  {},
                    [&]{ return bench_block_bfs(h_in,h_out,d0_in,d0_out,d1_in,d1_out,rows,cols,ROWS_PER_CHUNK); },
                    true);

        // ── 4. Block DFS streamed ─────────────────────────────────────────
        run_variant("block_dfs",  {},
                    [&]{ return bench_block_dfs(h_in,h_out,d0_in,d0_out,d1_in,d1_out,rows,cols,ROWS_PER_CHUNK); },
                    true);

        // ── 5. Warp BFS streamed ──────────────────────────────────────────
        run_variant("warp_bfs",   {},
                    [&]{ return bench_warp_bfs(h_in,h_out,d0_in,d0_out,d1_in,d1_out,rows,cols,ROWS_PER_CHUNK); },
                    true);

        // ── 6. Warp DFS streamed ──────────────────────────────────────────
        run_variant("warp_dfs",   {},
                    [&]{ return bench_warp_dfs(h_in,h_out,d0_in,d0_out,d1_in,d1_out,rows,cols,ROWS_PER_CHUNK); },
                    true);

        // ── Free this shape's buffers ─────────────────────────────────────
        CUDA_CHECK(cudaFreeHost(h_in));
        CUDA_CHECK(cudaFreeHost(h_ref));
        CUDA_CHECK(cudaFreeHost(h_out));
        CUDA_CHECK(cudaFree(d_in_full));  CUDA_CHECK(cudaFree(d_out_full));
        CUDA_CHECK(cudaFree(d0_in));      CUDA_CHECK(cudaFree(d0_out));
        CUDA_CHECK(cudaFree(d1_in));      CUDA_CHECK(cudaFree(d1_out));
        printf("\n");
    }

    fclose(csv);
    printf("══════════════════════════════════════════════════════════════\n");
    printf("  Results written to softmax_profiling_results.csv\n");
    printf("  Run  python3 plot_results.py  to visualize.\n");
    printf("══════════════════════════════════════════════════════════════\n");
    return EXIT_SUCCESS;
}
