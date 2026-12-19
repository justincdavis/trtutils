#include <cuda_fp16.h>

extern "C" __global__
void scaleSwapTransposeImagenet(
    const unsigned char* __restrict__ inImg,
    float* __restrict__ outImg,
    const float* __restrict__ mean,
    const float* __restrict__ std,
    const int height,
    const int width,
    const int batch_size
) {
    // one thread per pixel, so any block shape works
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) {
        return;
    }

    // compute batch offsets
    const int batch_idx = blockIdx.z;
    const int pixels_per_image = height * width;
    const unsigned char* batchInImg = inImg + batch_idx * pixels_per_image * 3;
    float* batchOutImg = outImg + batch_idx * 3 * pixels_per_image;

    // read BGR (HWC), write RGB planes (CHW)
    const int pixel = row * width + col;
    const int inIdx = pixel * 3;
    // convert to float in [0,1], then normalize per channel: (x - mean) / std
    const float b = (static_cast<float>(batchInImg[inIdx + 0]) / 255.0f - mean[2]) / std[2];
    const float g = (static_cast<float>(batchInImg[inIdx + 1]) / 255.0f - mean[1]) / std[1];
    const float r = (static_cast<float>(batchInImg[inIdx + 2]) / 255.0f - mean[0]) / std[0];

    batchOutImg[pixel + 0 * pixels_per_image] = r;
    batchOutImg[pixel + 1 * pixels_per_image] = g;
    batchOutImg[pixel + 2 * pixels_per_image] = b;
}

extern "C" __global__
void scaleSwapTransposeImagenet_f16(
    const unsigned char* __restrict__ inImg,
    __half* __restrict__ outImg,
    const float* __restrict__ mean,
    const float* __restrict__ std,
    const int height,
    const int width,
    const int batch_size
) {
    // one thread per pixel, so any block shape works
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= height || col >= width) {
        return;
    }

    // compute batch offsets
    const int batch_idx = blockIdx.z;
    const int pixels_per_image = height * width;
    const unsigned char* batchInImg = inImg + batch_idx * pixels_per_image * 3;
    __half* batchOutImg = outImg + batch_idx * 3 * pixels_per_image;

    // read BGR (HWC), write RGB planes (CHW)
    const int pixel = row * width + col;
    const int inIdx = pixel * 3;
    // convert to float in [0,1], then normalize per channel: (x - mean) / std
    const float b = (static_cast<float>(batchInImg[inIdx + 0]) / 255.0f - mean[2]) / std[2];
    const float g = (static_cast<float>(batchInImg[inIdx + 1]) / 255.0f - mean[1]) / std[1];
    const float r = (static_cast<float>(batchInImg[inIdx + 2]) / 255.0f - mean[0]) / std[0];

    batchOutImg[pixel + 0 * pixels_per_image] = __float2half(r);
    batchOutImg[pixel + 1 * pixels_per_image] = __float2half(g);
    batchOutImg[pixel + 2 * pixels_per_image] = __float2half(b);
}
