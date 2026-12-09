// vecadd.cu - Lab 13, Task 3: vector addition with explicit host-device transfers
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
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

#ifndef N
#define N       (1 << 24)      /* override with: nvcc -DN=1048576 ... */
#endif
#define THREADS 256

__global__ void vec_add(const float *a, const float *b, float *c, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
}

int main(void)
{
    size_t bytes = (size_t)N * sizeof(float);
    float *h_a = (float *)malloc(bytes), *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes), *h_ref = (float *)malloc(bytes);
    if (!h_a || !h_b || !h_c || !h_ref) { fprintf(stderr, "malloc failed\n"); return 1; }
    for (int i = 0; i < N; i++) { h_a[i] = i * 0.5f; h_b[i] = (N - i) * 0.25f; }

    double t0 = now_ms();
    for (int i = 0; i < N; i++) h_ref[i] = h_a[i] + h_b[i];
    double cpu_ms = now_ms() - t0;

    float *d_a, *d_b, *d_c;
    cudaEvent_t e0, e1, e2, e3;
    CUDA_CHECK(cudaEventCreate(&e0)); CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventCreate(&e2)); CUDA_CHECK(cudaEventCreate(&e3));

    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_c, bytes));
    CUDA_CHECK(cudaEventRecord(e0));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(e1));

    int blocks = (N + THREADS - 1) / THREADS;
    vec_add<<<blocks, THREADS>>>(d_a, d_b, d_c, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(e2));

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(e3));
    CUDA_CHECK(cudaEventSynchronize(e3));

    float h2d, ker, d2h;
    CUDA_CHECK(cudaEventElapsedTime(&h2d, e0, e1));
    CUDA_CHECK(cudaEventElapsedTime(&ker, e1, e2));
    CUDA_CHECK(cudaEventElapsedTime(&d2h, e2, e3));

    long bad = 0;
    for (int i = 0; i < N; i++) if (fabsf(h_c[i] - h_ref[i]) > 1e-5f) bad++;

    printf("[vecadd] n=%d threads/block=%d blocks=%d correct=%s (mismatches=%ld)\n",
           N, THREADS, blocks, bad == 0 ? "YES" : "NO", bad);
    printf("  H2D    : %8.3f ms\n", h2d);
    printf("  kernel : %8.3f ms\n", ker);
    printf("  D2H    : %8.3f ms\n", d2h);
    printf("  GPU total (copies + kernel): %8.3f ms\n", h2d + ker + d2h);
    printf("  CPU    : %8.3f ms\n", cpu_ms);
    printf("  effective kernel bandwidth : %.1f GB/s\n", 3.0 * bytes / (ker * 1.0e6));

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c); free(h_ref);
    return bad == 0 ? 0 : 1;
}
