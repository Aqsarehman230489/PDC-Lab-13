// block_sweep.cu - Lab 13, Task 4: kernel time versus block size
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err_));                                  \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

#define N    (1 << 24)
#define REPS 100

__global__ void vec_add(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main(void)
{
    const int sizes[] = {32, 128, 256, 512, 1024};
    const int nsizes = sizeof(sizes) / sizeof(sizes[0]);
    size_t bytes = (size_t)N * sizeof(float);

    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));

    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    for (int i = 0; i < N; i++) { h_a[i] = i * 0.5f; h_b[i] = (N - i) * 0.25f; }
    float *d_a, *d_b, *d_c;
    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    printf("device: %s, n=%d, %d launches per block size\n", p.name, N, REPS);
    printf("csv,block_size,grid_size,kernel_ms,bandwidth_GBps,"
           "blocks_per_SM,occupancy_pct,correct\n");

    for (int s = 0; s < nsizes; s++) {
        int threads = sizes[s];
        int blocks = (N + threads - 1) / threads;

        vec_add<<<blocks, threads>>>(d_a, d_b, d_c, N);      // warm-up launch
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaEventRecord(start));
        for (int r = 0; r < REPS; r++)
            vec_add<<<blocks, threads>>>(d_a, d_b, d_c, N);
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        ms /= REPS;
        CUDA_CHECK(cudaGetLastError());

        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &per_sm, vec_add, threads, 0));
        double occ = 100.0 * per_sm * threads / p.maxThreadsPerMultiProcessor;

        CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
        long bad = 0;
        for (int i = 0; i < N; i++) if (fabsf(h_c[i] - (h_a[i] + h_b[i])) > 1e-5f) bad++;

        printf("csv,%d,%d,%.4f,%.1f,%d,%.1f,%s\n", threads, blocks, ms,
               3.0 * bytes / (ms * 1.0e6), per_sm, occ, bad == 0 ? "YES" : "NO");
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return 0;
}
