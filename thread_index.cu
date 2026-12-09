// thread_index.cu - Lab 13, Task 1: verify the toolkit and print every thread's global index
#include <stdio.h>
#include <stdlib.h>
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

#define BLOCKS  3
#define THREADS 4

__global__ void whoami_1d(void)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp = threadIdx.x / warpSize;
    int lane = threadIdx.x % warpSize;
    printf("block %d thread %d -> global %d (warp %d, lane %d)\n",
           blockIdx.x, threadIdx.x, gid, warp, lane);
}

__global__ void whoami_2d(void)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    printf("block (%d,%d) thread (%d,%d) -> pixel (%d,%d)\n",
           blockIdx.x, blockIdx.y, threadIdx.x, threadIdx.y, x, y);
}

int main(void)
{
    int rt = 0, drv = 0, count = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&rt));
    CUDA_CHECK(cudaDriverGetVersion(&drv));
    CUDA_CHECK(cudaGetDeviceCount(&count));
    printf("runtime %d, driver %d, devices %d\n", rt, drv, count);
    if (count == 0) { fprintf(stderr, "no CUDA device found\n"); return 1; }

    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));
    printf("device 0: %s (compute capability %d.%d)\n", p.name, p.major, p.minor);

    printf("\n--- 1-D launch: %d blocks x %d threads ---\n", BLOCKS, THREADS);
    whoami_1d<<<BLOCKS, THREADS>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("\n--- 2-D launch: grid 2x2, block 4x2 ---\n");
    whoami_2d<<<dim3(2, 2), dim3(4, 2)>>>();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}
