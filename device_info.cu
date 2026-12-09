// device_info.cu - Lab 13, Task 2: report the GPU memory hierarchy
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

int main(void)
{
    int dev = 0;
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));

    printf("Device %d: %s (compute capability %d.%d)\n", dev, p.name, p.major, p.minor);
    printf("\n[Memory hierarchy]\n");
    printf("registers per block      : %d x 32-bit (%.1f KiB)\n",
           p.regsPerBlock, p.regsPerBlock * 4.0 / 1024.0);
    printf("shared memory per block  : %zu bytes (%.1f KiB)\n",
           p.sharedMemPerBlock, p.sharedMemPerBlock / 1024.0);
    printf("L2 cache                 : %d bytes (%.1f MiB)\n",
           p.l2CacheSize, p.l2CacheSize / 1048576.0);
    printf("constant memory          : %zu bytes (%.1f KiB)\n",
           p.totalConstMem, p.totalConstMem / 1024.0);
    printf("global memory            : %zu bytes (%.2f GiB)\n",
           p.totalGlobalMem, p.totalGlobalMem / 1073741824.0);
    printf("memory bus width         : %d bits\n", p.memoryBusWidth);

    printf("\n[Execution resources]\n");
    printf("streaming multiprocessors: %d\n", p.multiProcessorCount);
    printf("warp size                : %d\n", p.warpSize);
    printf("max threads per block    : %d\n", p.maxThreadsPerBlock);
    printf("max threads per SM       : %d\n", p.maxThreadsPerMultiProcessor);
    printf("max block dimensions     : %d x %d x %d\n",
           p.maxThreadsDim[0], p.maxThreadsDim[1], p.maxThreadsDim[2]);
    printf("max grid dimensions      : %d x %d x %d\n",
           p.maxGridSize[0], p.maxGridSize[1], p.maxGridSize[2]);
    return 0;
}
