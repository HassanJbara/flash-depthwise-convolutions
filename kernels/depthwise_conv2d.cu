#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#define TILE_X 16
#define TILE_Y 8
#define TILE_Z 4

// Convert an element to float for accumulation. __half exposes many implicit
// conversion operators, so `float += __half` is ambiguous; convert explicitly.
__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

// x: input tensor of shape (N, D, D, C)
// w: weight tensor of shape (K, K, C)
// out: output tensor of shape (N, D, D, C)
// N: batch size. We index over N using z blocks, where gridDim.z = N * ceil(D / TILE_Z) so that each z tile belongs to the same sample.
template <int K>
__global__ void my_depthwise_conv2d_kernel_float(const float *__restrict__ x, const float *__restrict__ w,
                                                 float *__restrict__ out, int N, int C, int D)
{
    __shared__ float tile[TILE_Z + K - 1][TILE_Y + K - 1][TILE_X];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;
    int idx_x = blockIdx.x * TILE_X + tx;
    int idx_y = blockIdx.y * TILE_Y + ty;
    int n = blockIdx.z / ((D + TILE_Z - 1) / TILE_Z);      // batch index
    int tile_z = blockIdx.z % ((D + TILE_Z - 1) / TILE_Z); // tile index in z dimension, i.e. within the sample
    int idx_z = tile_z * TILE_Z + tz;                      // spatial index in z dimension, i.e. within the tile
    long long sample_offset = (long long)n * D * D * C;    // offset to the start of the sample in the input and output tensors

    int kernel_radius = K / 2;
    // Load input tile into shared memory
    // this should run at most twice
    for (int start_z = idx_z - kernel_radius; start_z < idx_z + TILE_Z + kernel_radius; start_z += TILE_Z)
    {
        // this should run at most twice
        for (int start_y = idx_y - kernel_radius; start_y < idx_y + TILE_Y + kernel_radius; start_y += TILE_Y)
        {
            // element tz, ty, tx in the tile corresponds to elements (tz - kernel_radius, ty - kernel_radius, tx) in the input window
            // as well as (tz - kernel_radius + TILE_Z, ty - kernel_radius + TILE_Y, tx)
            float value = (start_z >= 0 && start_z < D && start_y >= 0 && start_y < D) ? x[sample_offset + (start_z)*D * C + (start_y)*C + idx_x] : 0.0f;
            int tz_dst = start_z - (idx_z - kernel_radius) + tz;
            int ty_dst = start_y - (idx_y - kernel_radius) + ty;
            if (tz_dst < TILE_Z + K - 1 && ty_dst < TILE_Y + K - 1)
                tile[tz_dst][ty_dst][tx] = value;
        }
    }
    __syncthreads();

    if (idx_z < D && idx_y < D && idx_x < C)
    {
        float wreg[K * K];
#pragma unroll
        for (int k = 0; k < K * K; ++k)
        {
            wreg[k] = w[k * C + idx_x];
        }

        float sum = 0.0f; // better for accuracy
#pragma unroll
        for (int kz = 0; kz < K; ++kz)
        {
            for (int ky = 0; ky < K; ++ky)
            {
                int tile_z = tz + kz;
                int tile_y = ty + ky;
                sum += tile[tile_z][tile_y][tx] * wreg[kz * K + ky];
            }
        }

        out[sample_offset + idx_z * D * C + idx_y * C + idx_x] = sum;
    }
}

template <int K>
__global__ void my_depthwise_conv2d_kernel_half(const half *__restrict__ x, const half *__restrict__ w,
                                                half *__restrict__ out, int N, int C, int D)
{
    __shared__ half2 tile[TILE_Z + K - 1][TILE_Y + K - 1][TILE_X];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tz = threadIdx.z;
    int idx_x = blockIdx.x * TILE_X + tx;
    int idx_y = blockIdx.y * TILE_Y + ty;
    int n = blockIdx.z / ((D + TILE_Z - 1) / TILE_Z);         // batch index
    int tile_z = blockIdx.z % ((D + TILE_Z - 1) / TILE_Z);    // tile index in z dimension, i.e. within the sample
    int idx_z = tile_z * TILE_Z + tz;                         // spatial index in z dimension, i.e. within the tile
    long long sample_offset = (long long)n * D * D * (C / 2); // offset to the start of the sample in the input and output tensors

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    int kernel_radius = K / 2;
    // Load input tile into shared memory
    // this should run at most twice
    for (int start_z = idx_z - kernel_radius; start_z < idx_z + TILE_Z + kernel_radius; start_z += TILE_Z)
    {
        // this should run at most twice
        for (int start_y = idx_y - kernel_radius; start_y < idx_y + TILE_Y + kernel_radius; start_y += TILE_Y)
        {
            // element tz, ty, tx in the tile corresponds to elements (tz - kernel_radius, ty - kernel_radius, tx) in the input window
            // as well as (tz - kernel_radius + TILE_Z, ty - kernel_radius + TILE_Y, tx)
            half2 value = (start_z >= 0 && start_z < D && start_y >= 0 && start_y < D) ? x2[sample_offset + start_z * D * (C / 2) + start_y * (C / 2) + idx_x] : __float2half2_rn(0.0f);
            int tz_dst = start_z - (idx_z - kernel_radius) + tz;
            int ty_dst = start_y - (idx_y - kernel_radius) + ty;
            if (tz_dst < TILE_Z + K - 1 && ty_dst < TILE_Y + K - 1)
                tile[tz_dst][ty_dst][tx] = value;
        }
    }
    __syncthreads();

    if (idx_z < D && idx_y < D && idx_x < (C / 2))
    {
        half2 wreg[K * K];
#pragma unroll
        for (int k = 0; k < K * K; ++k)
        {
            wreg[k] = w2[k * (C / 2) + idx_x];
        }

        float2 sum = {0.0f, 0.0f}; // better for accuracy
#pragma unroll
        for (int kz = 0; kz < K; ++kz)
        {
            for (int ky = 0; ky < K; ++ky)
            {
                int tile_z = tz + kz;
                int tile_y = ty + ky;
                half2 xv = tile[tile_z][tile_y][tx];
                half2 wv = wreg[kz * K + ky];
                half2 p = __hmul2(xv, wv);
                sum.x += __low2float(p);
                sum.y += __high2float(p);
            }
        }

        out2[sample_offset + idx_z * D * (C / 2) + idx_y * (C / 2) + idx_x] = __float22half2_rn(sum);
    }
}

// Only float and __half are supported; the primary template is left undefined.
template <typename T>
void my_depthwise_conv2d(const T *x, const T *w, T *out, int N, int C, int D, int K);

// Float path: one thread per channel, so the channel axis uses the full C.
template <>
void my_depthwise_conv2d<float>(const float *x, const float *w, float *out, int N, int C, int D, int K)
{
    dim3 blockDim(TILE_X, TILE_Y, TILE_Z);
    dim3 gridDim((C + TILE_X - 1) / TILE_X, (D + TILE_Y - 1) / TILE_Y, N * ((D + TILE_Z - 1) / TILE_Z));

    switch (K)
    {
    case 3:
        my_depthwise_conv2d_kernel_float<3><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 5:
        my_depthwise_conv2d_kernel_float<5><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 7:
        my_depthwise_conv2d_kernel_float<7><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 9:
        my_depthwise_conv2d_kernel_float<9><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 11:
        my_depthwise_conv2d_kernel_float<11><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 13:
        my_depthwise_conv2d_kernel_float<13><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 15:
        my_depthwise_conv2d_kernel_float<15><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 17:
        my_depthwise_conv2d_kernel_float<17><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 19:
        my_depthwise_conv2d_kernel_float<19><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    default:
        // Handle unsupported kernel sizes
        break;
    }
}

// Half path: each thread handles a channel pair via half2, so the channel axis uses C/2.
template <>
void my_depthwise_conv2d<__half>(const __half *x, const __half *w, __half *out, int N, int C, int D, int K)
{
    dim3 blockDim(TILE_X, TILE_Y, TILE_Z);
    dim3 gridDim(((C / 2) + TILE_X - 1) / TILE_X, (D + TILE_Y - 1) / TILE_Y, N * ((D + TILE_Z - 1) / TILE_Z)); // divide C by 2 because we are using half2 for half precision

    switch (K)
    {
    case 3:
        my_depthwise_conv2d_kernel_half<3><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 5:
        my_depthwise_conv2d_kernel_half<5><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 7:
        my_depthwise_conv2d_kernel_half<7><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 9:
        my_depthwise_conv2d_kernel_half<9><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 11:
        my_depthwise_conv2d_kernel_half<11><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 13:
        my_depthwise_conv2d_kernel_half<13><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 15:
        my_depthwise_conv2d_kernel_half<15><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 17:
        my_depthwise_conv2d_kernel_half<17><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    case 19:
        my_depthwise_conv2d_kernel_half<19><<<gridDim, blockDim>>>(x, w, out, N, C, D);
        break;
    default:
        // Handle unsupported kernel sizes
        break;
    }
}

// Explicit instantiations (optional in a single translation unit, since each
// launch site instantiates the kernel implicitly). Kept per named kernel.
#define INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(K)                                                                          \
    template __global__ void my_depthwise_conv2d_kernel_float<K>(const float *, const float *, float *, int, int, int); \
    template __global__ void my_depthwise_conv2d_kernel_half<K>(const half *, const half *, half *, int, int, int);

INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(3)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(5)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(7)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(9)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(11)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(13)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(15)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(17)
INSTANTIATE_DEPTHWISE_CONV2D_KERNEL(19)

// ---------------------------------------------------------------------------
// Reference kernel (ported from depthwise_conv2d.cu): NCHW layout, float only,
// per-channel filter served from __constant__ memory. It has no batch dimension
// of its own, so the host launches it once per sample (see run_case).
// ---------------------------------------------------------------------------

#define MAX_WEIGHTS 8192
__constant__ float c_weight[MAX_WEIGHTS];

// gridDim  = (ceil(W/TILE_W), ceil(H/TILE_H), N*C), blockDim = (TILE_W, TILE_H)
// dynamic shared memory = (TILE_H + K - 1) * (TILE_W + K - 1) floats
// The batch is folded into gridDim.z (blockIdx.z = n*C + c) so the whole batch
// runs in ONE launch, matching how the "my" kernels handle N.
__global__ void depthwise_conv2d_kernel(const float *__restrict__ x,
                                        float *__restrict__ out,
                                        int N, int C, int H, int W, int K)
{
    extern __shared__ float tile[];

    const int pad = K / 2;
    const int TILE_W = blockDim.x;
    const int TILE_H = blockDim.y;
    const int sh_w = TILE_W + K - 1;
    const int sh_h = TILE_H + K - 1;

    const int nc = blockIdx.z;
    const int n = nc / C;
    const int c = nc % C;
    const int ow0 = blockIdx.x * TILE_W;
    const int oh0 = blockIdx.y * TILE_H;

    const float *xc = x + ((size_t)n * C + c) * H * W;
    const float *wc = c_weight + (size_t)c * K * K;

    const int nthreads = TILE_W * TILE_H;
    const int tid = threadIdx.y * TILE_W + threadIdx.x;
    for (int idx = tid; idx < sh_h * sh_w; idx += nthreads)
    {
        const int sy = idx / sh_w;
        const int sx = idx % sh_w;
        const int iy = oh0 - pad + sy;
        const int ix = ow0 - pad + sx;
        float v = 0.0f;
        if (iy >= 0 && iy < H && ix >= 0 && ix < W)
            v = xc[(size_t)iy * W + ix];
        tile[idx] = v;
    }
    __syncthreads();

    const int ow = ow0 + threadIdx.x;
    const int oh = oh0 + threadIdx.y;
    if (ow >= W || oh >= H)
        return;

    float acc = 0.0f;
    for (int kh = 0; kh < K; ++kh)
        for (int kw = 0; kw < K; ++kw)
        {
            const float xv = tile[(threadIdx.y + kh) * sh_w + (threadIdx.x + kw)];
            acc += xv * wc[kh * K + kw];
        }
    out[((size_t)n * C + c) * H * W + (size_t)oh * W + ow] = acc;
}

// ---------------------------------------------------------------------------
// Whole-channel "march" kernel (NCHW, float32). One block owns the ENTIRE H x W
// plane of a single (sample, channel) and slides a K-row window down H, keeping
// the K live rows in a shared-memory ring buffer. Because the block owns the
// full width and marches the full height, every input element is read from
// global memory EXACTLY ONCE -- there is no halo overlap at all, so the whole
// launch reads exactly N*C*H*W inputs: the DRAM load-once floor.
//   grid  = (N * C) blocks   (one block per sample-channel plane)
//   block = (TW) threads     (cover the W columns, strided)
//   dynamic shared memory = K * W floats  (the row ring buffer)
// Weights come from global memory (NCHW, (C,K,K)), so -- unlike the reference --
// this kernel is not bound by the constant-memory budget.
// The trade-off is parallelism: only N*C blocks exist (here 8*64 = 512, still
// plenty for an L4), each doing a lot of serial work down H.
template <int K>
__global__ void depthwise_march_nchw_kernel(const float *__restrict__ x,
                                            const float *__restrict__ w,
                                            float *__restrict__ out,
                                            int N, int C, int D)
{
    extern __shared__ float ring[]; // [K][D]

    const int kernel_radius = K / 2;
    const int nc = blockIdx.x;
    const int n = nc / C;
    const int c = nc % C;
    const float *xc = x + ((size_t)n * C + c) * D * D;
    float *outc = out + ((size_t)n * C + c) * D * D;
    const float *wc = w + (size_t)c * K * K;

    // Load input row `r` into ring slot `slot` (out-of-range rows -> 0).
    auto load_row = [&](int r, int slot)
    {
        float *dst = ring + (size_t)slot * D;
        for (int col = threadIdx.x; col < D; col += blockDim.x)
            dst[col] = (r >= 0 && r < D) ? xc[(size_t)r * D + col] : 0.0f;
    };

    // Preload the K rows needed for output row 0: input rows [-kernel_radius, K-1-kernel_radius].
    for (int r = -kernel_radius; r <= K - 1 - kernel_radius; ++r)
        load_row(r, ((r % K) + K) % K);
    __syncthreads();

    for (int oh = 0; oh < D; ++oh)
    {
        for (int col = threadIdx.x; col < D; col += blockDim.x)
        {
            float acc = 0.0f;
#pragma unroll
            for (int kh = 0; kh < K; ++kh)
            {
                const int ih = oh + kh - kernel_radius;
                const int slot = ((ih % K) + K) % K;
                const float *rrow = ring + (size_t)slot * D;
#pragma unroll
                for (int kw = 0; kw < K; ++kw)
                {
                    const int iw = col + kw - kernel_radius;
                    if (iw >= 0 && iw < D)
                        acc += rrow[iw] * wc[kh * K + kw];
                }
            }
            outc[(size_t)oh * D + col] = acc;
        }
        __syncthreads(); // all threads must finish reading the ring before we evict

        // Slide the window down by one row. The new bottom row lands in the slot
        // vacated by the row that just left the top: (oh + K - kernel_radius) - (oh - kernel_radius) == K,
        // so they share a ring slot. Works for both odd and even K.
        const int newh = oh + K - kernel_radius;
        load_row(newh, ((newh % K) + K) % K);
        __syncthreads();
    }
}

// Host launcher: dispatch on the compile-time K used by the benchmark configs.
static void depthwise_march_nchw(const float *x, const float *w, float *out,
                                 int N, int C, int D, int K, int TW)
{
    dim3 block(TW);
    dim3 grid(N * C);
    const size_t shmem = (size_t)K * D * sizeof(float);
    switch (K)
    {
    case 3:
        depthwise_march_nchw_kernel<3><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 5:
        depthwise_march_nchw_kernel<5><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 7:
        depthwise_march_nchw_kernel<7><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 9:
        depthwise_march_nchw_kernel<9><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 11:
        depthwise_march_nchw_kernel<11><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 12:
        depthwise_march_nchw_kernel<12><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 13:
        depthwise_march_nchw_kernel<13><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 15:
        depthwise_march_nchw_kernel<15><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 17:
        depthwise_march_nchw_kernel<17><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    case 19:
        depthwise_march_nchw_kernel<19><<<grid, block, shmem>>>(x, w, out, N, C, D);
        break;
    default:
        break;
    }
}

// ---------------------------------------------------------------------------
// Register-blocked kernel (NHWC) -- the winner of the K-scaling exploration.
//
// Motivation (from ncu on the tiled/march kernels): they were L1/TEX-pipe bound
// at ~98% with DRAM idle at ~7%. The real wall is the K*K shared/L1 loads PER
// OUTPUT, not DRAM and not FMA. Fix: each thread owns 1 channel, 1 output column,
// and RB_RY output rows; it streams the K kernel columns holding a register column
// window and reuses each loaded value across the K ky-taps -> L1 loads/output drop
// from ~K^2 to ~K*(RB_RY+K-1)/RB_RY. No shared memory (the 48MB L2 absorbs the
// halo/row reuse on Ada). Layout NHWC x[N][D][D][C]; a warp spans 32 channels.
//
// Realized result on L4 (N8 C64 D128, RB_RY=32): f32 stays ~constant ~0.28ms for
// K<=9 (the practical compute-issue crossover), rising to ~0.81ms at K=19; half2
// is ~2x faster. Beyond K~=9-11 the K^2 FMAs dominate -- that is the structural
// limit, not register pressure (verified: halving registers via -DSCATTER does not
// speed it up; it just trades ILP for occupancy).
//
// Compile knobs:
//   -DRB_RY=32     rows/thread (32 is the sweet spot; needs D % RB_RY == 0).
//   -DDCONST=128   bake the spatial dim in at compile time (power-of-2 stride
//                  strength-reduction, -8..-15% in the mid-K issue-bound region).
//   -DSCATTER      interleave load+FMA (168->96 regs, ~same speed): prefer when
//                  fusing this with other work / wanting more L2 headroom.
// ---------------------------------------------------------------------------

#define RB_CT 32 // channels per block-x (one warp), coalesced in NHWC
#ifndef RB_RY
#define RB_RY 32 // output rows per thread
#endif

template <int K, int RY, bool CHECK>
__device__ __forceinline__ void dw_core_f32(const float *__restrict__ x, const float *__restrict__ w,
                                            float *__restrict__ out, int C, int Drt,
                                            int c, int xc, long long plane, int yc0)
{
#ifdef DCONST
    constexpr int D = DCONST; // compile-time spatial dim (power-of-2 stride strength-reduction)
#else
    const int D = Drt;
#endif
    const int r = K / 2;
    float acc[RY];
#pragma unroll
    for (int i = 0; i < RY; ++i)
        acc[i] = 0.f;

    for (int kx = 0; kx < K; ++kx) // not unrolled: keeps one col buffer, caps registers
    {
        const int gx = xc + kx - r;
#ifdef SCATTER
        // Interleaved "scatter": load ONE input row, immediately apply its K ky-taps to
        // acc[], then discard. Peak input liveness ~1 register (vs RY+K-1 for the
        // materialized col window) -> big register-pressure cut, same L1 traffic/reuse.
        float wcol[K];
#pragma unroll
        for (int ky = 0; ky < K; ++ky)
            wcol[ky] = w[(long long)(ky * K + kx) * C + c];
        const bool xin = (gx >= 0 && gx < D);
#pragma unroll
        for (int s = 0; s < RY + K - 1; ++s)
        {
            float v;
            if (CHECK)
            {
                const int gy = yc0 - r + s;
                v = (xin && gy >= 0 && gy < D) ? x[(plane + (long long)gy * D + gx) * C + c] : 0.f;
            }
            else
                v = x[(plane + (long long)(yc0 - r + s) * D + gx) * C + c];
#pragma unroll
            for (int ky = 0; ky < K; ++ky)
            {
                const int ry = s - ky; // compile-time (s,ky unrolled): only valid ry emit FMA
                if (ry >= 0 && ry < RY)
                    acc[ry] += v * wcol[ky];
            }
        }
#else
        // Column window: input rows [yc0-r .. yc0-r+RY+K-2] at (gx, c). Loaded ONCE,
        // reused across all K ky-taps below (K-fold register reuse).
        float col[RY + K - 1];
        if (CHECK)
        {
            const bool xin = (gx >= 0 && gx < D);
#pragma unroll
            for (int s = 0; s < RY + K - 1; ++s)
            {
                const int gy = yc0 - r + s;
                col[s] = (xin && gy >= 0 && gy < D) ? x[(plane + (long long)gy * D + gx) * C + c] : 0.f;
            }
        }
        else
        {
#pragma unroll
            for (int s = 0; s < RY + K - 1; ++s)
                col[s] = x[(plane + (long long)(yc0 - r + s) * D + gx) * C + c];
        }
#pragma unroll
        for (int ky = 0; ky < K; ++ky)
        {
            const float wv = w[(long long)(ky * K + kx) * C + c];
#pragma unroll
            for (int ry = 0; ry < RY; ++ry)
                acc[ry] += col[ry + ky] * wv;
        }
#endif
    }
#pragma unroll
    for (int ry = 0; ry < RY; ++ry)
        out[(plane + (long long)(yc0 + ry) * D + xc) * C + c] = acc[ry];
}

template <int K, int RY>
__global__ void dw_regblk_f32(const float *__restrict__ x, const float *__restrict__ w,
                              float *__restrict__ out, int N, int C, int D)
{
    const int r = K / 2;
    const int c = blockIdx.x * RB_CT + threadIdx.x;       // channel
    const int xc = blockIdx.y * blockDim.y + threadIdx.y; // output column
    const int rowtiles = D / RY;
    const int n = blockIdx.z / rowtiles;
    const int yc0 = (blockIdx.z % rowtiles) * RY;
    const long long plane = (long long)n * D * D;

    // Whole-block interior test (uniform branch, no divergence): skip all bounds
    // checks when the block's tile + halo is fully inside the plane.
    const int xb = blockIdx.y * blockDim.y;
    const bool interior = (xb - r >= 0) && (xb + (int)blockDim.y - 1 + r < D) &&
                          (yc0 - r >= 0) && (yc0 + RY - 1 + r < D);
    if (interior)
        dw_core_f32<K, RY, false>(x, w, out, C, D, c, xc, plane, yc0);
    else
        dw_core_f32<K, RY, true>(x, w, out, C, D, c, xc, plane, yc0);
}

// half2 variant: one thread owns a channel PAIR (half2). Same register/occupancy
// cost as f32 (a half2 window uses the same #registers) but 2x the work per warp,
// and it halves L1/L2 bytes. Accumulate in half2 via __hfma2 for max throughput.
template <int K, int RY, bool CHECK>
__device__ __forceinline__ void dw_core_h2(const half2 *__restrict__ x2, const half2 *__restrict__ w2,
                                           half2 *__restrict__ out2, int Ch, int Drt,
                                           int c, int xc, long long plane, int yc0)
{
#ifdef DCONST
    constexpr int D = DCONST;
#else
    const int D = Drt;
#endif
    const int r = K / 2;
    half2 acc[RY];
#pragma unroll
    for (int i = 0; i < RY; ++i)
        acc[i] = __float2half2_rn(0.f);

    for (int kx = 0; kx < K; ++kx)
    {
        const int gx = xc + kx - r;
#ifdef SCATTER
        half2 wcol[K];
#pragma unroll
        for (int ky = 0; ky < K; ++ky)
            wcol[ky] = w2[(long long)(ky * K + kx) * Ch + c];
        const bool xin = (gx >= 0 && gx < D);
#pragma unroll
        for (int s = 0; s < RY + K - 1; ++s)
        {
            half2 v;
            if (CHECK)
            {
                const int gy = yc0 - r + s;
                v = (xin && gy >= 0 && gy < D) ? x2[(plane + (long long)gy * D + gx) * Ch + c] : __float2half2_rn(0.f);
            }
            else
                v = x2[(plane + (long long)(yc0 - r + s) * D + gx) * Ch + c];
#pragma unroll
            for (int ky = 0; ky < K; ++ky)
            {
                const int ry = s - ky;
                if (ry >= 0 && ry < RY)
                    acc[ry] = __hfma2(v, wcol[ky], acc[ry]);
            }
        }
#else
        half2 col[RY + K - 1];
        if (CHECK)
        {
            const bool xin = (gx >= 0 && gx < D);
#pragma unroll
            for (int s = 0; s < RY + K - 1; ++s)
            {
                const int gy = yc0 - r + s;
                col[s] = (xin && gy >= 0 && gy < D) ? x2[(plane + (long long)gy * D + gx) * Ch + c] : __float2half2_rn(0.f);
            }
        }
        else
        {
#pragma unroll
            for (int s = 0; s < RY + K - 1; ++s)
                col[s] = x2[(plane + (long long)(yc0 - r + s) * D + gx) * Ch + c];
        }
#pragma unroll
        for (int ky = 0; ky < K; ++ky)
        {
            const half2 wv = w2[(long long)(ky * K + kx) * Ch + c];
#pragma unroll
            for (int ry = 0; ry < RY; ++ry)
                acc[ry] = __hfma2(col[ry + ky], wv, acc[ry]);
        }
#endif
    }
#pragma unroll
    for (int ry = 0; ry < RY; ++ry)
        out2[(plane + (long long)(yc0 + ry) * D + xc) * Ch + c] = acc[ry];
}

template <int K, int RY>
__global__ void dw_regblk_h2(const half *__restrict__ x, const half *__restrict__ w,
                             half *__restrict__ out, int N, int C, int D)
{
    const int r = K / 2;
    const int Ch = C / 2;                                 // half2 channels
    const int c = blockIdx.x * RB_CT + threadIdx.x;       // half2-channel index
    const int xc = blockIdx.y * blockDim.y + threadIdx.y; // output column
    const int rowtiles = D / RY;
    const int n = blockIdx.z / rowtiles;
    const int yc0 = (blockIdx.z % rowtiles) * RY;
    const long long plane = (long long)n * D * D;

    const half2 *x2 = reinterpret_cast<const half2 *>(x);
    const half2 *w2 = reinterpret_cast<const half2 *>(w);
    half2 *out2 = reinterpret_cast<half2 *>(out);

    const int xb = blockIdx.y * blockDim.y;
    const bool interior = (xb - r >= 0) && (xb + (int)blockDim.y - 1 + r < D) &&
                          (yc0 - r >= 0) && (yc0 + RY - 1 + r < D);
    if (interior)
        dw_core_h2<K, RY, false>(x2, w2, out2, Ch, D, c, xc, plane, yc0);
    else
        dw_core_h2<K, RY, true>(x2, w2, out2, Ch, D, c, xc, plane, yc0);
}

// Host launchers: dispatch on the compile-time K used by the benchmark configs.
// Weights are expected in (K*K, C) layout (channel-innermost), same as "my" kernels.
template <int RY>
static void launch_regblk_f32(const float *dx, const float *dw, float *dout,
                              int N, int C, int D, int K, int TX)
{
    dim3 block(RB_CT, TX);
    dim3 grid(C / RB_CT, D / TX, N * (D / RY));
    switch (K)
    {
#define RB_CASE(k)                                                    \
    case k:                                                           \
        dw_regblk_f32<k, RY><<<grid, block>>>(dx, dw, dout, N, C, D); \
        break;
        RB_CASE(3)
        RB_CASE(5) RB_CASE(7) RB_CASE(9) RB_CASE(11)
            RB_CASE(13) RB_CASE(15) RB_CASE(17) RB_CASE(19)
#undef RB_CASE
                default : break;
    }
}

template <int RY>
static void launch_regblk_h2(const half *dx, const half *dw, half *dout,
                             int N, int C, int D, int K, int TX)
{
    dim3 block(RB_CT, TX);
    dim3 grid((C / 2) / RB_CT, D / TX, N * (D / RY));
    switch (K)
    {
#define RB_CASE(k)                                                   \
    case k:                                                          \
        dw_regblk_h2<k, RY><<<grid, block>>>(dx, dw, dout, N, C, D); \
        break;
        RB_CASE(3)
        RB_CASE(5) RB_CASE(7) RB_CASE(9) RB_CASE(11)
            RB_CASE(13) RB_CASE(15) RB_CASE(17) RB_CASE(19)
#undef RB_CASE
                default : break;
    }
}

// ---------------------------------------------------------------------------
// Correctness test: compare GPU kernel against a CPU reference implementation.
// ---------------------------------------------------------------------------

static void cpu_depthwise_conv2d(const float *x, const float *w, float *out,
                                 int N, int C, int D, int K)
{
    int R = K / 2;
    for (int n = 0; n < N; ++n)
        for (int oy = 0; oy < D; ++oy)
            for (int ox = 0; ox < D; ++ox)
                for (int c = 0; c < C; ++c)
                {
                    float sum = 0.0f;
                    for (int ky = 0; ky < K; ++ky)
                        for (int kx = 0; kx < K; ++kx)
                        {
                            int iy = oy + ky - R;
                            int ix = ox + kx - R;
                            if (iy >= 0 && iy < D && ix >= 0 && ix < D)
                                sum += x[((long long)n * D * D + iy * D + ix) * C + c] *
                                       w[c * K * K + ky * K + kx];
                        }
                    out[((long long)n * D * D + oy * D + ox) * C + c] = sum;
                }
}

#define CUDA_CHECK(call)                                         \
    do                                                           \
    {                                                            \
        cudaError_t _e = (call);                                 \
        if (_e != cudaSuccess)                                   \
            printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(_e));                      \
    } while (0)

static int ceil_div(int a, int b) { return (a + b - 1) / b; }

// Flat-index helpers for the two layouts we compare.
static inline size_t idx_nhwc(int n, int y, int x, int c, int C, int D)
{
    return (((size_t)n * D + y) * D + x) * C + c;
}
static inline size_t idx_nchw(int n, int c, int y, int x, int C, int D)
{
    return (((size_t)n * C + c) * D + y) * D + x;
}

// Mean per-launch time in ms, measured with CUDA events.
template <typename Fn>
static double time_ms(Fn launch, int warmup, int iters)
{
    for (int i = 0; i < warmup; ++i)
        launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; ++i)
        launch();
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return (double)ms / iters;
}

// Max element-wise error, normalized by the largest reference magnitude.
static double max_rel_err(const std::vector<float> &a, const std::vector<float> &ref)
{
    double max_abs = 0.0, max_ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i)
    {
        max_abs = fmax(max_abs, fabs((double)a[i] - (double)ref[i]));
        max_ref = fmax(max_ref, fabs((double)ref[i]));
    }
    return max_abs / (max_ref + 1e-6);
}

struct BenchResult
{
    int N, C, D, K;
    double ms_my_f32 = 0, ms_my_f16 = 0, ms_ref_f32 = 0, ms_march_f32 = 0;
    double ms_rb_f32 = 0, ms_rb_h2 = 0;
    bool ok_my_f32 = false, ok_my_f16 = false, ok_ref_f32 = false, ok_march_f32 = false;
    bool ok_rb_f32 = false, ok_rb_h2 = false;
    bool ref_supported = true; // false when C*K*K exceeds the constant-memory budget
    bool rb_supported = true;  // false when D%RB_RY or C%RB_CT don't divide evenly
};

static BenchResult run_case(int N, int C, int D, int K, int warmup, int iters)
{
    BenchResult r;
    r.N = N;
    r.C = C;
    r.D = D;
    r.K = K;

    const size_t elems = (size_t)N * C * D * D;
    const size_t wn = (size_t)C * K * K;

    // Host data in NHWC (deterministic), plus the NHWC reference output.
    std::vector<float> hx_nhwc(elems), hw(wn), href_nhwc(elems);
    for (size_t i = 0; i < elems; ++i)
        hx_nhwc[i] = (float)((i * 7 + 3) % 17) / 17.0f - 0.5f;
    for (size_t i = 0; i < wn; ++i)
        hw[i] = (float)((i * 5 + 1) % 13) / 13.0f - 0.5f;
    cpu_depthwise_conv2d(hx_nhwc.data(), hw.data(), href_nhwc.data(), N, C, D, K);

    // Permute weights (C,K,K) -> (K,K,C) for the "my" kernels, which read the
    // channel-innermost layout so warps load contiguous channels. The reference
    // kernel keeps the original (C,K,K).
    std::vector<float> hw_kkc(wn);
    for (int c = 0; c < C; ++c)
        for (int t = 0; t < K * K; ++t)
            hw_kkc[t * C + c] = hw[c * K * K + t];

    // ---------- my kernel, float (NHWC) ----------
    {
        float *dx, *dw, *dout;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, wn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx_nhwc.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw_kkc.data(), wn * sizeof(float), cudaMemcpyHostToDevice));

        auto launch = [=]
        { my_depthwise_conv2d<float>(dx, dw, dout, N, C, D, K); };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hout(elems);
        CUDA_CHECK(cudaMemcpy(hout.data(), dout, elems * sizeof(float), cudaMemcpyDeviceToHost));
        r.ok_my_f32 = max_rel_err(hout, href_nhwc) < 1e-3;
        r.ms_my_f32 = time_ms(launch, warmup, iters);

        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
    }

    // ---------- my kernel, half (NHWC) ----------
    {
        std::vector<__half> hx_h(elems), hw_h(wn);
        for (size_t i = 0; i < elems; ++i)
            hx_h[i] = __float2half(hx_nhwc[i]);
        for (size_t i = 0; i < wn; ++i)
            hw_h[i] = __float2half(hw_kkc[i]);

        __half *dx, *dw, *dout;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dw, wn * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(__half)));
        CUDA_CHECK(cudaMemcpy(dx, hx_h.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw_h.data(), wn * sizeof(__half), cudaMemcpyHostToDevice));

        auto launch = [=]
        { my_depthwise_conv2d<__half>(dx, dw, dout, N, C, D, K); };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> hout_h(elems);
        CUDA_CHECK(cudaMemcpy(hout_h.data(), dout, elems * sizeof(__half), cudaMemcpyDeviceToHost));
        std::vector<float> hout(elems);
        for (size_t i = 0; i < elems; ++i)
            hout[i] = __half2float(hout_h[i]);
        r.ok_my_f16 = max_rel_err(hout, href_nhwc) < 3e-2;
        r.ms_my_f16 = time_ms(launch, warmup, iters);

        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
    }

    // ---------- reference kernel, float (NCHW, batched on the host) ----------
    if (wn <= MAX_WEIGHTS)
    {
        // The reference kernel is NCHW; permute NHWC data (and reference) to match.
        std::vector<float> hx_nchw(elems), href_nchw(elems);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < C; ++c)
                for (int y = 0; y < D; ++y)
                    for (int x = 0; x < D; ++x)
                    {
                        hx_nchw[idx_nchw(n, c, y, x, C, D)] = hx_nhwc[idx_nhwc(n, y, x, c, C, D)];
                        href_nchw[idx_nchw(n, c, y, x, C, D)] = href_nhwc[idx_nhwc(n, y, x, c, C, D)];
                    }

        float *dx, *dout;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx_nchw.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyToSymbol(c_weight, hw.data(), wn * sizeof(float)));

        // Match the reference's owned spatial tile to the "my" kernel's spatial
        // footprint (TILE_Y x TILE_Z = 8 x 4 = 32 outputs/block) so BOTH kernels
        // have identical halo (apron) overlap -- the variable we are isolating.
        // (The block is then 32 threads: unavoidable, since the reference puts a
        //  single channel in the block while "my" kernel puts TILE_X channels in
        //  it, so the two can never have the same thread count for the same tile.)
        const int TH = TILE_Z, TW = TILE_Y; // 4 x 8 spatial tile == 32 outputs
        dim3 block(TW, TH);
        dim3 grid(ceil_div(D, TW), ceil_div(D, TH), N * C);
        const size_t shmem = (size_t)(TH + K - 1) * (TW + K - 1) * sizeof(float);
        auto launch = [=]
        {
            // Batch folded into gridDim.z -> a single launch (matches "my" kernels).
            depthwise_conv2d_kernel<<<grid, block, shmem>>>(dx, dout, N, C, D, D, K);
        };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hout(elems);
        CUDA_CHECK(cudaMemcpy(hout.data(), dout, elems * sizeof(float), cudaMemcpyDeviceToHost));
        r.ok_ref_f32 = max_rel_err(hout, href_nchw) < 1e-3;
        r.ms_ref_f32 = time_ms(launch, warmup, iters);

        cudaFree(dx);
        cudaFree(dout);
    }
    else
    {
        r.ref_supported = false;
    }

    // ---------- whole-channel march kernel, float (NCHW) ----------
    {
        // Permute NHWC -> NCHW for input and reference (weights are already (C,K,K)).
        std::vector<float> hx_nchw(elems), href_nchw(elems);
        for (int n = 0; n < N; ++n)
            for (int c = 0; c < C; ++c)
                for (int y = 0; y < D; ++y)
                    for (int x = 0; x < D; ++x)
                    {
                        hx_nchw[idx_nchw(n, c, y, x, C, D)] = hx_nhwc[idx_nhwc(n, y, x, c, C, D)];
                        href_nchw[idx_nchw(n, c, y, x, C, D)] = href_nhwc[idx_nhwc(n, y, x, c, C, D)];
                    }

        float *dx, *dw, *dout;
        CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dw, wn * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(dx, hx_nchw.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dw, hw.data(), wn * sizeof(float), cudaMemcpyHostToDevice)); // (C,K,K)

        const int TW = D < 256 ? D : 256; // one thread per column (strided if D > 256)
        auto launch = [=]
        { depthwise_march_nchw(dx, dw, dout, N, C, D, K, TW); };
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hout(elems);
        CUDA_CHECK(cudaMemcpy(hout.data(), dout, elems * sizeof(float), cudaMemcpyDeviceToHost));
        r.ok_march_f32 = max_rel_err(hout, href_nchw) < 1e-3;
        r.ms_march_f32 = time_ms(launch, warmup, iters);

        cudaFree(dx);
        cudaFree(dw);
        cudaFree(dout);
    }

    // ---------- register-blocked kernel (NHWC), float + half2 ----------
    // Same NHWC data and (K*K,C) weights as the "my" kernels. Requires the tile to
    // divide the plane evenly (D % RB_RY == 0 and C % RB_CT == 0; half2 also C%64==0).
    if ((D % RB_RY) != 0 || (C % RB_CT) != 0)
    {
        r.rb_supported = false;
    }
    else
    {
        const int TX = 8; // output columns per block (blockDim.y)

        // ---- f32 ----
        {
            float *dx, *dw, *dout;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dw, wn * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(dx, hx_nhwc.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw, hw_kkc.data(), wn * sizeof(float), cudaMemcpyHostToDevice));

            auto launch = [=]
            { launch_regblk_f32<RB_RY>(dx, dw, dout, N, C, D, K, TX); };
            launch();
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hout(elems);
            CUDA_CHECK(cudaMemcpy(hout.data(), dout, elems * sizeof(float), cudaMemcpyDeviceToHost));
            r.ok_rb_f32 = max_rel_err(hout, href_nhwc) < 1e-3;
            r.ms_rb_f32 = time_ms(launch, warmup, iters);

            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dout);
        }

        // ---- half2 ----
        if ((C % 64) == 0)
        {
            std::vector<__half> hx_h(elems), hw_h(wn);
            for (size_t i = 0; i < elems; ++i)
                hx_h[i] = __float2half(hx_nhwc[i]);
            for (size_t i = 0; i < wn; ++i)
                hw_h[i] = __float2half(hw_kkc[i]);

            __half *dx, *dw, *dout;
            CUDA_CHECK(cudaMalloc(&dx, elems * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dw, wn * sizeof(__half)));
            CUDA_CHECK(cudaMalloc(&dout, elems * sizeof(__half)));
            CUDA_CHECK(cudaMemcpy(dx, hx_h.data(), elems * sizeof(__half), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dw, hw_h.data(), wn * sizeof(__half), cudaMemcpyHostToDevice));

            auto launch = [=]
            { launch_regblk_h2<RB_RY>(dx, dw, dout, N, C, D, K, TX); };
            launch();
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__half> hout_h(elems);
            CUDA_CHECK(cudaMemcpy(hout_h.data(), dout, elems * sizeof(__half), cudaMemcpyDeviceToHost));
            std::vector<float> hout(elems);
            for (size_t i = 0; i < elems; ++i)
                hout[i] = __half2float(hout_h[i]);
            r.ok_rb_h2 = max_rel_err(hout, href_nhwc) < 3e-2;
            r.ms_rb_h2 = time_ms(launch, warmup, iters);

            cudaFree(dx);
            cudaFree(dw);
            cudaFree(dout);
        }
    }

    return r;
}

int main(int argc, char **argv)
{
    struct Cfg
    {
        int N, C, D, K;
    };
    // Optional CLI: N C D K [iters] [warmup] runs a single config (handy for ncu).
    std::vector<Cfg> cfgs;
    int warmup = 10, iters = 50;
    if (argc >= 5)
    {
        cfgs.push_back({atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4])});
        if (argc >= 6)
            iters = atoi(argv[5]);
        if (argc >= 7)
            warmup = atoi(argv[6]);
    }
    else
    {
        cfgs = {
            {8, 64, 128, 3},
            {8, 64, 128, 5},
            {8, 64, 128, 7},
            {8, 64, 128, 9},
            {8, 64, 128, 11},
            {8, 64, 128, 13},
            {8, 64, 128, 15},
            {8, 64, 128, 17},
            {8, 64, 128, 19},
        };
    }

    printf("%-13s | %8s %8s %8s %8s %8s %8s | %6s %6s %7s %6s | %9s | %s\n",
           "N,C,D,K", "my_f32", "my_f16", "ref_f32", "march32", "rb_f32", "rb_h2",
           "f16up", "ref/my", "marchup", "rbup", "GB/s(rb)",
           "ok my32/my16/ref/mar/rb32/rbh2");
    printf("-----------------------------------------------------------------------------------------------------------------------------------\n");

    bool all = true;
    for (const auto &cfg : cfgs)
    {
        BenchResult r = run_case(cfg.N, cfg.C, cfg.D, cfg.K, warmup, iters);

        char cfgstr[32];
        snprintf(cfgstr, sizeof(cfgstr), "%d,%d,%d,%d", r.N, r.C, r.D, r.K);

        const double f16up = r.ms_my_f16 > 0 ? r.ms_my_f32 / r.ms_my_f16 : 0.0;
        const double ref_over_my = (r.ref_supported && r.ms_my_f32 > 0) ? r.ms_ref_f32 / r.ms_my_f32 : 0.0;
        const double march_up = r.ms_march_f32 > 0 ? r.ms_my_f32 / r.ms_march_f32 : 0.0;
        const double rb_up = (r.rb_supported && r.ms_rb_f32 > 0) ? r.ms_my_f32 / r.ms_rb_f32 : 0.0;
        // Effective DRAM bandwidth of the register-blocked kernel at the load-once
        // floor: read x once + write out once + read weights.
        const double rb_bytes =
            (2.0 * (double)r.N * r.C * r.D * r.D + (double)r.C * r.K * r.K) * sizeof(float);
        const double rb_gbs = (r.rb_supported && r.ms_rb_f32 > 0) ? rb_bytes / (r.ms_rb_f32 * 1e-3) / 1e9 : 0.0;

        // Format cells that may be unavailable ("n/a") into fixed-width strings.
        char c_ref[10], c_rb32[10], c_rbh2[10], c_refr[8], c_rbr[8];
        if (r.ref_supported)
        {
            snprintf(c_ref, sizeof(c_ref), "%.4f", r.ms_ref_f32);
            snprintf(c_refr, sizeof(c_refr), "%.2fx", ref_over_my);
        }
        else
        {
            snprintf(c_ref, sizeof(c_ref), "n/a");
            snprintf(c_refr, sizeof(c_refr), "n/a");
        }
        if (r.rb_supported)
        {
            snprintf(c_rb32, sizeof(c_rb32), "%.4f", r.ms_rb_f32);
            snprintf(c_rbh2, sizeof(c_rbh2), "%.4f", r.ms_rb_h2);
            snprintf(c_rbr, sizeof(c_rbr), "%.2fx", rb_up);
        }
        else
        {
            snprintf(c_rb32, sizeof(c_rb32), "n/a");
            snprintf(c_rbh2, sizeof(c_rbh2), "n/a");
            snprintf(c_rbr, sizeof(c_rbr), "n/a");
        }

        printf("%-13s | %8.4f %8.4f %8s %8.4f %8s %8s | %5.2fx %6s %6.2fx %6s | %9.1f | %s/%s/%s/%s/%s/%s\n",
               cfgstr, r.ms_my_f32, r.ms_my_f16, c_ref, r.ms_march_f32, c_rb32, c_rbh2,
               f16up, c_refr, march_up, c_rbr, rb_gbs,
               r.ok_my_f32 ? "ok" : "NO", r.ok_my_f16 ? "ok" : "NO",
               r.ref_supported ? (r.ok_ref_f32 ? "ok" : "NO") : "n/a",
               r.ok_march_f32 ? "ok" : "NO",
               r.rb_supported ? (r.ok_rb_f32 ? "ok" : "NO") : "n/a",
               r.rb_supported ? (r.ok_rb_h2 ? "ok" : "NO") : "n/a");

        all &= r.ok_my_f32 && r.ok_my_f16 && (!r.ref_supported || r.ok_ref_f32) && r.ok_march_f32 &&
               (!r.rb_supported || (r.ok_rb_f32 && r.ok_rb_h2));
    }

    printf("\nms = mean per-launch time over %d iters (%d warmup).\n", iters, warmup);
    printf("f16up   = my_f32 / my_f16    (>1 means half is faster).\n");
    printf("ref/my  = ref_f32 / my_f32   (>1 means my kernel is faster than the reference).\n");
    printf("marchup = my_f32 / march32   (>1 means the whole-channel march is faster than my_f32).\n");
    printf("rbup    = my_f32 / rb_f32    (>1 means the register-blocked kernel is faster than my_f32).\n");
    printf("rb_f32/rb_h2 = register-blocked kernel (NHWC, RB_RY=%d rows/thread); rb_h2 is the half2 path.\n", RB_RY);
    printf("GB/s(rb) = effective DRAM traffic of the register-blocked kernel at the load-once floor\n");
    printf("            (x read once + out written once + weights); compare to the L4's ~300 GB/s peak.\n");
    printf("%s\n", all ? "ALL PASS" : "SOME FAILED");
    return all ? 0 : 1;
}