// image_kernels.cu - Lab 13, optional Task 5: grayscale and 3x3 box blur on the GPU
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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

#define W 2048
#define H 2048

__global__ void gray_kernel(const unsigned char *rgb, unsigned char *gray, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * w + x;
    gray[i] = (unsigned char)((77 * rgb[3 * i] + 150 * rgb[3 * i + 1]
                              + 29 * rgb[3 * i + 2]) >> 8);
}

__global__ void blur_kernel(const unsigned char *in, unsigned char *out, int w, int h)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int sum = 0;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++) {
            int xx = min(max(x + dx, 0), w - 1);
            int yy = min(max(y + dy, 0), h - 1);
            sum += in[yy * w + xx];
        }
    out[y * w + x] = (unsigned char)(sum / 9);
}

static void cpu_gray(const unsigned char *rgb, unsigned char *gray)
{
    for (int i = 0; i < W * H; i++)
        gray[i] = (unsigned char)((77 * rgb[3 * i] + 150 * rgb[3 * i + 1]
                                  + 29 * rgb[3 * i + 2]) >> 8);
}

static void cpu_blur(const unsigned char *in, unsigned char *out)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int sum = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = x + dx, yy = y + dy;
                    xx = xx < 0 ? 0 : (xx > W - 1 ? W - 1 : xx);
                    yy = yy < 0 ? 0 : (yy > H - 1 ? H - 1 : yy);
                    sum += in[yy * W + xx];
                }
            out[y * W + x] = (unsigned char)(sum / 9);
        }
}

int main(int argc, char **argv)
{
    int save = (argc > 1 && strcmp(argv[1], "pgm") == 0);
    size_t rgb_bytes = (size_t)W * H * 3, g_bytes = (size_t)W * H;
    unsigned char *h_rgb = (unsigned char *)malloc(rgb_bytes);
    unsigned char *ref_g = (unsigned char *)malloc(g_bytes);
    unsigned char *ref_b = (unsigned char *)malloc(g_bytes);
    unsigned char *h_g = (unsigned char *)malloc(g_bytes);
    unsigned char *h_b = (unsigned char *)malloc(g_bytes);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            unsigned char *px = h_rgb + 3 * (y * W + x);
            px[0] = (unsigned char)(x * 255 / W);
            px[1] = (unsigned char)(y * 255 / H);
            px[2] = (unsigned char)(((x / 64) + (y / 64)) % 2 ? 220 : 30);
        }
    cpu_gray(h_rgb, ref_g);
    cpu_blur(ref_g, ref_b);

    unsigned char *d_rgb, *d_g, *d_b;
    CUDA_CHECK(cudaMalloc((void **)&d_rgb, rgb_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_g, g_bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, g_bytes));
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, rgb_bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16), grid((W + 15) / 16, (H + 15) / 16);
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    float gray_ms, blur_ms;

    CUDA_CHECK(cudaEventRecord(s));
    gray_kernel<<<grid, block>>>(d_rgb, d_g, W, H);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&gray_ms, s, e));

    CUDA_CHECK(cudaEventRecord(s));
    blur_kernel<<<grid, block>>>(d_g, d_b, W, H);
    CUDA_CHECK(cudaEventRecord(e));
    CUDA_CHECK(cudaEventSynchronize(e));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventElapsedTime(&blur_ms, s, e));

    CUDA_CHECK(cudaMemcpy(h_g, d_g, g_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_b, d_b, g_bytes, cudaMemcpyDeviceToHost));
    long bad_g = 0, bad_b = 0;
    for (size_t i = 0; i < g_bytes; i++) {
        bad_g += h_g[i] != ref_g[i];
        bad_b += h_b[i] != ref_b[i];
    }

    printf("[image] %dx%d  grid %dx%d  block 16x16\n", W, H, grid.x, grid.y);
    printf("  grayscale: %.3f ms  correct=%s (mismatches=%ld)\n",
           gray_ms, bad_g ? "NO" : "YES", bad_g);
    printf("  box blur : %.3f ms  correct=%s (mismatches=%ld)\n",
           blur_ms, bad_b ? "NO" : "YES", bad_b);

    if (save) {
        FILE *f = fopen("gray.pgm", "wb");
        fprintf(f, "P5\n%d %d\n255\n", W, H);
        fwrite(h_g, 1, g_bytes, f);
        fclose(f);
        f = fopen("blur.pgm", "wb");
        fprintf(f, "P5\n%d %d\n255\n", W, H);
        fwrite(h_b, 1, g_bytes, f);
        fclose(f);
        printf("  wrote gray.pgm and blur.pgm\n");
    }
    return (bad_g || bad_b) ? 1 : 0;
}
