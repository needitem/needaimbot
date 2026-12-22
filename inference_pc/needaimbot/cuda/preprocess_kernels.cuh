#pragma once

// GPU preprocessing unit: RGB/BGRA -> CHW normalized FP16/FP32 kernels (same
// resolution and fused bilinear resize), their device sampling helpers, and the
// extern "C" cuda_preprocessing() launch wrapper.
// Include-only unit of simple_inference.cu: it holds __global__ / extern "C"
// definitions, so it must be included from exactly one translation unit.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

// RGB Preprocessing Kernels (RGB -> CHW normalized)

// Same resolution, no resize -> FP16 (vectorized: 4 pixels per thread)
// src_slot is a device cell holding the actual source pointer; reading it here
// (instead of taking the pointer by value) lets a captured CUDA graph keep a
// stable kernel argument while the source buffer varies per frame (Tegra
// zero-copy: the mapped receive buffer; dGPU: the constant H2D staging buffer).
//
// Each thread processes 4 consecutive pixels (12 bytes = 3 x uint32_t reads).
// Writes use __half2 to double write throughput on each CHW output plane.
// Requires width divisible by 4 (true for 256, 320, 640).
__global__ void preprocessKernelFP16(
    const uint8_t* const* __restrict__ src_slot,
    __half* __restrict__ dst,
    int width, int height,
    float scale_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    // Each thread handles 4 consecutive pixels in x
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= height) return;

    const int hw_size = width * height;
    const int dst_base = y * width + x4;

    // Load 12 bytes (4 RGB pixels) as 3 x uint32_t for coalesced reads.
    // 4 pixels x 3 bytes = 12 bytes: w0=[P0.R P0.G P0.B P1.R],
    // w1=[P1.G P1.B P2.R P2.G], w2=[P2.B P3.R P3.G P3.B]
    const int src_byte = (y * width + x4) * 3;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(src + src_byte);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(src + src_byte + 4);
    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(src + src_byte + 8);

    // Extract individual bytes and convert
    const float r0 = (float)(w0 & 0xFFu) * scale_factor;
    const float g0 = (float)((w0 >> 8) & 0xFFu) * scale_factor;
    const float b0 = (float)((w0 >> 16) & 0xFFu) * scale_factor;
    const float r1 = (float)((w0 >> 24) & 0xFFu) * scale_factor;
    const float g1 = (float)(w1 & 0xFFu) * scale_factor;
    const float b1 = (float)((w1 >> 8) & 0xFFu) * scale_factor;
    const float r2 = (float)((w1 >> 16) & 0xFFu) * scale_factor;
    const float g2 = (float)((w1 >> 24) & 0xFFu) * scale_factor;
    const float b2 = (float)(w2 & 0xFFu) * scale_factor;
    const float r3 = (float)((w2 >> 8) & 0xFFu) * scale_factor;
    const float g3 = (float)((w2 >> 16) & 0xFFu) * scale_factor;
    const float b3 = (float)((w2 >> 24) & 0xFFu) * scale_factor;

    // Write as __half2 pairs (32-bit writes) to each CHW plane
    __half2* dst2_r = reinterpret_cast<__half2*>(dst + dst_base);
    __half2* dst2_g = reinterpret_cast<__half2*>(dst + dst_base + hw_size);
    __half2* dst2_b = reinterpret_cast<__half2*>(dst + dst_base + 2 * hw_size);

    dst2_r[0] = __halves2half2(__float2half(r0), __float2half(r1));
    dst2_r[1] = __halves2half2(__float2half(r2), __float2half(r3));
    dst2_g[0] = __halves2half2(__float2half(g0), __float2half(g1));
    dst2_g[1] = __halves2half2(__float2half(g2), __float2half(g3));
    dst2_b[0] = __halves2half2(__float2half(b0), __float2half(b1));
    dst2_b[1] = __halves2half2(__float2half(b2), __float2half(b3));
}

// Same resolution, no resize -> FP32 (vectorized: 4 pixels per thread)
// Each thread processes 4 consecutive pixels (12 bytes = 3 x uint32_t reads).
// Requires width divisible by 4 (true for 256, 320, 640).
__global__ void preprocessKernel(
    const uint8_t* const* __restrict__ src_slot,
    float* __restrict__ dst,
    int width, int height,
    float scale_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= height) return;

    const int hw_size = width * height;
    const int dst_base = y * width + x4;

    // Load 12 bytes (4 RGB pixels) as 3 x uint32_t
    const int src_byte = (y * width + x4) * 3;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(src + src_byte);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(src + src_byte + 4);
    const uint32_t w2 = *reinterpret_cast<const uint32_t*>(src + src_byte + 8);

    // R plane: pixels 0-3 (128-bit float4 store)
    *reinterpret_cast<float4*>(dst + dst_base) = make_float4(
        (float)(w0 & 0xFFu) * scale_factor,
        (float)((w0 >> 24) & 0xFFu) * scale_factor,
        (float)((w1 >> 16) & 0xFFu) * scale_factor,
        (float)((w2 >> 8) & 0xFFu) * scale_factor
    );

    // G plane: pixels 0-3
    *reinterpret_cast<float4*>(dst + dst_base + hw_size) = make_float4(
        (float)((w0 >> 8) & 0xFFu) * scale_factor,
        (float)(w1 & 0xFFu) * scale_factor,
        (float)((w1 >> 24) & 0xFFu) * scale_factor,
        (float)((w2 >> 16) & 0xFFu) * scale_factor
    );

    // B plane: pixels 0-3
    *reinterpret_cast<float4*>(dst + dst_base + 2 * hw_size) = make_float4(
        (float)((w0 >> 16) & 0xFFu) * scale_factor,
        (float)((w1 >> 8) & 0xFFu) * scale_factor,
        (float)(w2 & 0xFFu) * scale_factor,
        (float)((w2 >> 24) & 0xFFu) * scale_factor
    );
}

// BGRA Preprocessing Kernels (BGRA -> CHW normalized, alpha ignored)

// Same resolution, no resize -> FP16 (vectorized: 4 pixels per thread)
// BGRA layout in memory: [B0 G0 R0 A0] per pixel.  Each pixel is a uint32_t.
// 4 pixels = 16 bytes = 4 x uint32_t reads.
// Output is CHW with R, G, B planes (identical to RGB output).
__global__ void preprocessKernelBGRA_FP16(
    const uint8_t* const* __restrict__ src_slot,
    __half* __restrict__ dst,
    int width, int height,
    float scale_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= height) return;

    const int hw_size = width * height;
    const int dst_base = y * width + x4;

    // 4 BGRA pixels = 16 bytes = 4 x uint32
    const int src_byte = (y * width + x4) * 4;
    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(src + src_byte);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(src + src_byte + 4);
    const uint32_t p2 = *reinterpret_cast<const uint32_t*>(src + src_byte + 8);
    const uint32_t p3 = *reinterpret_cast<const uint32_t*>(src + src_byte + 12);

    // BGRA little-endian: byte0=B, byte1=G, byte2=R, byte3=A
    const float r0 = (float)((p0 >> 16) & 0xFFu) * scale_factor;
    const float g0 = (float)((p0 >> 8) & 0xFFu) * scale_factor;
    const float b0 = (float)(p0 & 0xFFu) * scale_factor;
    const float r1 = (float)((p1 >> 16) & 0xFFu) * scale_factor;
    const float g1 = (float)((p1 >> 8) & 0xFFu) * scale_factor;
    const float b1 = (float)(p1 & 0xFFu) * scale_factor;
    const float r2 = (float)((p2 >> 16) & 0xFFu) * scale_factor;
    const float g2 = (float)((p2 >> 8) & 0xFFu) * scale_factor;
    const float b2 = (float)(p2 & 0xFFu) * scale_factor;
    const float r3 = (float)((p3 >> 16) & 0xFFu) * scale_factor;
    const float g3 = (float)((p3 >> 8) & 0xFFu) * scale_factor;
    const float b3 = (float)(p3 & 0xFFu) * scale_factor;

    __half2* dst2_r = reinterpret_cast<__half2*>(dst + dst_base);
    __half2* dst2_g = reinterpret_cast<__half2*>(dst + dst_base + hw_size);
    __half2* dst2_b = reinterpret_cast<__half2*>(dst + dst_base + 2 * hw_size);

    dst2_r[0] = __halves2half2(__float2half(r0), __float2half(r1));
    dst2_r[1] = __halves2half2(__float2half(r2), __float2half(r3));
    dst2_g[0] = __halves2half2(__float2half(g0), __float2half(g1));
    dst2_g[1] = __halves2half2(__float2half(g2), __float2half(g3));
    dst2_b[0] = __halves2half2(__float2half(b0), __float2half(b1));
    dst2_b[1] = __halves2half2(__float2half(b2), __float2half(b3));
}

// Same resolution, no resize -> FP32 (vectorized: 4 pixels per thread)
// BGRA: each pixel is a uint32_t [B G R A], 4 pixels = 4 x uint32_t.
__global__ void preprocessKernelBGRA(
    const uint8_t* const* __restrict__ src_slot,
    float* __restrict__ dst,
    int width, int height,
    float scale_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    int x4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x4 >= width || y >= height) return;

    const int hw_size = width * height;
    const int dst_base = y * width + x4;

    const int src_byte = (y * width + x4) * 4;
    const uint32_t p0 = *reinterpret_cast<const uint32_t*>(src + src_byte);
    const uint32_t p1 = *reinterpret_cast<const uint32_t*>(src + src_byte + 4);
    const uint32_t p2 = *reinterpret_cast<const uint32_t*>(src + src_byte + 8);
    const uint32_t p3 = *reinterpret_cast<const uint32_t*>(src + src_byte + 12);

    // R plane (byte 2 of each BGRA pixel, 128-bit float4 store)
    *reinterpret_cast<float4*>(dst + dst_base) = make_float4(
        (float)((p0 >> 16) & 0xFFu) * scale_factor,
        (float)((p1 >> 16) & 0xFFu) * scale_factor,
        (float)((p2 >> 16) & 0xFFu) * scale_factor,
        (float)((p3 >> 16) & 0xFFu) * scale_factor
    );

    // G plane (byte 1 of each BGRA pixel)
    *reinterpret_cast<float4*>(dst + dst_base + hw_size) = make_float4(
        (float)((p0 >> 8) & 0xFFu) * scale_factor,
        (float)((p1 >> 8) & 0xFFu) * scale_factor,
        (float)((p2 >> 8) & 0xFFu) * scale_factor,
        (float)((p3 >> 8) & 0xFFu) * scale_factor
    );

    // B plane (byte 0 of each BGRA pixel)
    *reinterpret_cast<float4*>(dst + dst_base + 2 * hw_size) = make_float4(
        (float)(p0 & 0xFFu) * scale_factor,
        (float)(p1 & 0xFFu) * scale_factor,
        (float)(p2 & 0xFFu) * scale_factor,
        (float)(p3 & 0xFFu) * scale_factor
    );
}

// Bilinear Resize + Preprocessing Kernels (fused & vectorized)

// Optimized bilinear interpolation for RGB given precomputed y0/y1 row pointers.
__device__ __forceinline__ void bilinearSampleRow(
    const uint8_t* __restrict__ row0,
    const uint8_t* __restrict__ row1,
    int src_w,
    float src_x, float fy,
    float& r, float& g, float& b
) {
    src_x = fmaxf(0.0f, fminf(src_x, (float)(src_w - 1)));
    const int x0 = (int)src_x;
    const int x1 = min(x0 + 1, src_w - 1);
    const float fx = src_x - (float)x0;

    const uint8_t* p00 = row0 + x0 * 3;
    const uint8_t* p10 = row0 + x1 * 3;
    const uint8_t* p01 = row1 + x0 * 3;
    const uint8_t* p11 = row1 + x1 * 3;

    // R channel
    const float r00 = p00[0], r10 = p10[0], r01 = p01[0], r11 = p11[0];
    const float r0 = r00 + fx * (r10 - r00);
    const float r1 = r01 + fx * (r11 - r01);
    r = r0 + fy * (r1 - r0);

    // G channel
    const float g00 = p00[1], g10 = p10[1], g01 = p01[1], g11 = p11[1];
    const float g0 = g00 + fx * (g10 - g00);
    const float g1 = g01 + fx * (g11 - g01);
    g = g0 + fy * (g1 - g0);

    // B channel
    const float b00 = p00[2], b10 = p10[2], b01 = p01[2], b11 = p11[2];
    const float b0 = b00 + fx * (b10 - b00);
    const float b1 = b01 + fx * (b11 - b01);
    b = b0 + fy * (b1 - b0);
}

// Bilinear interpolation for BGRA input (4 bytes/pixel, [B G R A]).
// Uses 4 aligned 32-bit loads instead of 12 scalar byte loads (critical when
// reading from Write-Combined mapped host memory on Tegra).
__device__ __forceinline__ void bilinearSampleBGRARow(
    const uint32_t* __restrict__ row0,
    const uint32_t* __restrict__ row1,
    int src_w,
    float src_x, float fy,
    float& r, float& g, float& b
) {
    src_x = fmaxf(0.0f, fminf(src_x, (float)(src_w - 1)));
    const int x0 = (int)src_x;
    const int x1 = min(x0 + 1, src_w - 1);
    const float fx = src_x - (float)x0;

    const uint32_t p00 = row0[x0];
    const uint32_t p10 = row0[x1];
    const uint32_t p01 = row1[x0];
    const uint32_t p11 = row1[x1];

    // R channel (byte 2)
    const float r00 = (float)((p00 >> 16) & 0xFFu);
    const float r10 = (float)((p10 >> 16) & 0xFFu);
    const float r01 = (float)((p01 >> 16) & 0xFFu);
    const float r11 = (float)((p11 >> 16) & 0xFFu);
    const float r0_ = r00 + fx * (r10 - r00);
    const float r1_ = r01 + fx * (r11 - r01);
    r = r0_ + fy * (r1_ - r0_);

    // G channel (byte 1)
    const float g00 = (float)((p00 >> 8) & 0xFFu);
    const float g10 = (float)((p10 >> 8) & 0xFFu);
    const float g01 = (float)((p01 >> 8) & 0xFFu);
    const float g11 = (float)((p11 >> 8) & 0xFFu);
    const float g0_ = g00 + fx * (g10 - g00);
    const float g1_ = g01 + fx * (g11 - g01);
    g = g0_ + fy * (g1_ - g0_);

    // B channel (byte 0)
    const float b00_ = (float)(p00 & 0xFFu);
    const float b10_ = (float)(p10 & 0xFFu);
    const float b01_ = (float)(p01 & 0xFFu);
    const float b11_ = (float)(p11 & 0xFFu);
    const float b0_ = b00_ + fx * (b10_ - b00_);
    const float b1_ = b01_ + fx * (b11_ - b01_);
    b = b0_ + fy * (b1_ - b0_);
}

// Bilinear resize + HWC->CHW + normalize -> FP16 (2 pixels/thread -> __half2 stores)
// Requires dst_w divisible by 2 (true for 160, 256, 320, 640).
__global__ void resizePreprocessKernelFP16(
    const uint8_t* const* __restrict__ src_slot,
    __half* __restrict__ dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    float scale_x, float scale_y,
    float norm_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    const int dx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx2 >= dst_w || dy >= dst_h) return;

    const float sy = fmaxf(0.0f, fminf(dy * scale_y, (float)(src_h - 1)));
    const int y0 = (int)sy;
    const int y1 = min(y0 + 1, src_h - 1);
    const float fy = sy - (float)y0;

    const uint8_t* row0 = src + (y0 * src_w) * 3;
    const uint8_t* row1 = src + (y1 * src_w) * 3;

    float r0, g0, b0, r1, g1, b1;
    bilinearSampleRow(row0, row1, src_w, dx2 * scale_x, fy, r0, g0, b0);
    bilinearSampleRow(row0, row1, src_w, (dx2 + 1) * scale_x, fy, r1, g1, b1);

    const int hw_size = dst_w * dst_h;
    const int dst_idx = dy * dst_w + dx2;
    *reinterpret_cast<__half2*>(dst + dst_idx)               = __halves2half2(__float2half(r0 * norm_factor), __float2half(r1 * norm_factor));
    *reinterpret_cast<__half2*>(dst + dst_idx + hw_size)     = __halves2half2(__float2half(g0 * norm_factor), __float2half(g1 * norm_factor));
    *reinterpret_cast<__half2*>(dst + dst_idx + 2 * hw_size) = __halves2half2(__float2half(b0 * norm_factor), __float2half(b1 * norm_factor));
}

// Bilinear resize + HWC->CHW + normalize -> FP32 (2 pixels/thread -> float2 stores)
__global__ void resizePreprocessKernel(
    const uint8_t* const* __restrict__ src_slot,
    float* __restrict__ dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    float scale_x, float scale_y,
    float norm_factor
) {
    const uint8_t* __restrict__ src = *src_slot;
    const int dx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx2 >= dst_w || dy >= dst_h) return;

    const float sy = fmaxf(0.0f, fminf(dy * scale_y, (float)(src_h - 1)));
    const int y0 = (int)sy;
    const int y1 = min(y0 + 1, src_h - 1);
    const float fy = sy - (float)y0;

    const uint8_t* row0 = src + (y0 * src_w) * 3;
    const uint8_t* row1 = src + (y1 * src_w) * 3;

    float r0, g0, b0, r1, g1, b1;
    bilinearSampleRow(row0, row1, src_w, dx2 * scale_x, fy, r0, g0, b0);
    bilinearSampleRow(row0, row1, src_w, (dx2 + 1) * scale_x, fy, r1, g1, b1);

    const int hw_size = dst_w * dst_h;
    const int dst_idx = dy * dst_w + dx2;
    *reinterpret_cast<float2*>(dst + dst_idx)               = make_float2(r0 * norm_factor, r1 * norm_factor);
    *reinterpret_cast<float2*>(dst + dst_idx + hw_size)     = make_float2(g0 * norm_factor, g1 * norm_factor);
    *reinterpret_cast<float2*>(dst + dst_idx + 2 * hw_size) = make_float2(b0 * norm_factor, b1 * norm_factor);
}

// Bilinear resize + BGRA->CHW + normalize -> FP16 (2 pixels/thread, 32-bit loads + __half2 stores)
__global__ void resizePreprocessKernelBGRA_FP16(
    const uint8_t* const* __restrict__ src_slot,
    __half* __restrict__ dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    float scale_x, float scale_y,
    float norm_factor
) {
    const uint32_t* __restrict__ src32 = reinterpret_cast<const uint32_t*>(*src_slot);
    const int dx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx2 >= dst_w || dy >= dst_h) return;

    const float sy = fmaxf(0.0f, fminf(dy * scale_y, (float)(src_h - 1)));
    const int y0 = (int)sy;
    const int y1 = min(y0 + 1, src_h - 1);
    const float fy = sy - (float)y0;

    const uint32_t* row0 = src32 + y0 * src_w;
    const uint32_t* row1 = src32 + y1 * src_w;

    float r0, g0, b0, r1, g1, b1;
    bilinearSampleBGRARow(row0, row1, src_w, dx2 * scale_x, fy, r0, g0, b0);
    bilinearSampleBGRARow(row0, row1, src_w, (dx2 + 1) * scale_x, fy, r1, g1, b1);

    const int hw_size = dst_w * dst_h;
    const int dst_idx = dy * dst_w + dx2;
    *reinterpret_cast<__half2*>(dst + dst_idx)               = __halves2half2(__float2half(r0 * norm_factor), __float2half(r1 * norm_factor));
    *reinterpret_cast<__half2*>(dst + dst_idx + hw_size)     = __halves2half2(__float2half(g0 * norm_factor), __float2half(g1 * norm_factor));
    *reinterpret_cast<__half2*>(dst + dst_idx + 2 * hw_size) = __halves2half2(__float2half(b0 * norm_factor), __float2half(b1 * norm_factor));
}

// Bilinear resize + BGRA->CHW + normalize -> FP32 (2 pixels/thread, 32-bit loads + float2 stores)
__global__ void resizePreprocessKernelBGRA(
    const uint8_t* const* __restrict__ src_slot,
    float* __restrict__ dst,
    int src_w, int src_h,
    int dst_w, int dst_h,
    float scale_x, float scale_y,
    float norm_factor
) {
    const uint32_t* __restrict__ src32 = reinterpret_cast<const uint32_t*>(*src_slot);
    const int dx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx2 >= dst_w || dy >= dst_h) return;

    const float sy = fmaxf(0.0f, fminf(dy * scale_y, (float)(src_h - 1)));
    const int y0 = (int)sy;
    const int y1 = min(y0 + 1, src_h - 1);
    const float fy = sy - (float)y0;

    const uint32_t* row0 = src32 + y0 * src_w;
    const uint32_t* row1 = src32 + y1 * src_w;

    float r0, g0, b0, r1, g1, b1;
    bilinearSampleBGRARow(row0, row1, src_w, dx2 * scale_x, fy, r0, g0, b0);
    bilinearSampleBGRARow(row0, row1, src_w, (dx2 + 1) * scale_x, fy, r1, g1, b1);

    const int hw_size = dst_w * dst_h;
    const int dst_idx = dy * dst_w + dx2;
    *reinterpret_cast<float2*>(dst + dst_idx)               = make_float2(r0 * norm_factor, r1 * norm_factor);
    *reinterpret_cast<float2*>(dst + dst_idx + hw_size)     = make_float2(g0 * norm_factor, g1 * norm_factor);
    *reinterpret_cast<float2*>(dst + dst_idx + 2 * hw_size) = make_float2(b0 * norm_factor, b1 * norm_factor);
}

// Preprocessing wrapper (handles RGB/BGRA resize/no-resize, FP16/FP32)
// d_src_slot is a device pointer to a device cell that holds the actual source
// buffer pointer. Passing the cell (rather than the source pointer directly) lets
// a captured graph bake a stable kernel argument while the source varies per frame.
extern "C" cudaError_t cuda_preprocessing(
    const uint8_t* const* d_src_slot,
    void* dst_chw,
    int src_width, int src_height,
    int target_width, int target_height,
    bool use_fp16,
    cudaStream_t stream,
    int bytesPerPixel
) {
    const float norm_factor = 1.0f / 255.0f;
    const bool bgra = (bytesPerPixel == 4);

    bool need_resize = (src_width != target_width) || (src_height != target_height);

    if (need_resize) {
        // Vectorized resize kernels: 2 output pixels per thread (__half2 / float2 stores).
        // target_width is always even for YOLO inputs (160/256/320/640).
        dim3 block(32, 8);
        dim3 grid(((target_width / 2) + block.x - 1) / block.x,
                  (target_height + block.y - 1) / block.y);

        float scale_x = (float)(src_width - 1) / (float)(target_width - 1);
        float scale_y = (float)(src_height - 1) / (float)(target_height - 1);

        if (bgra) {
            if (use_fp16) {
                resizePreprocessKernelBGRA_FP16<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<__half*>(dst_chw),
                    src_width, src_height,
                    target_width, target_height,
                    scale_x, scale_y, norm_factor
                );
            } else {
                resizePreprocessKernelBGRA<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<float*>(dst_chw),
                    src_width, src_height,
                    target_width, target_height,
                    scale_x, scale_y, norm_factor
                );
            }
        } else {
            if (use_fp16) {
                resizePreprocessKernelFP16<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<__half*>(dst_chw),
                    src_width, src_height,
                    target_width, target_height,
                    scale_x, scale_y, norm_factor
                );
            } else {
                resizePreprocessKernel<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<float*>(dst_chw),
                    src_width, src_height,
                    target_width, target_height,
                    scale_x, scale_y, norm_factor
                );
            }
        }
    } else {
        // Vectorized kernels: each thread processes 4 pixels, so grid.x
        // covers width/4. Block stays 32x8 = 256 threads.
        dim3 block(32, 8);
        dim3 grid(((target_width / 4) + block.x - 1) / block.x,
                  (target_height + block.y - 1) / block.y);

        if (bgra) {
            if (use_fp16) {
                preprocessKernelBGRA_FP16<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<__half*>(dst_chw),
                    target_width, target_height,
                    norm_factor
                );
            } else {
                preprocessKernelBGRA<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<float*>(dst_chw),
                    target_width, target_height,
                    norm_factor
                );
            }
        } else {
            if (use_fp16) {
                preprocessKernelFP16<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<__half*>(dst_chw),
                    target_width, target_height,
                    norm_factor
                );
            } else {
                preprocessKernel<<<grid, block, 0, stream>>>(
                    d_src_slot,
                    static_cast<float*>(dst_chw),
                    target_width, target_height,
                    norm_factor
                );
            }
        }
    }

    return cudaGetLastError();
}
