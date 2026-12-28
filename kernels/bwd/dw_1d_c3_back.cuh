#pragma once

#include "../common.cuh"

// Scalar 16-bit backward kernel for C=3 (cannot be paired into half2/bf162).
template <int S, bool TrivialT, bool DoDX, bool DoDW, bool Causal = false,
          typename E, Dw1dActivation Activation = Dw1dActivation::None>
__global__ void
dw1d_back_scalar_c3(const E *__restrict__ x, const E *__restrict__ w,
                    const E *__restrict__ v, float *__restrict__ dW,
                    E *__restrict__ dX, int K, int D, int Dout, int Targ,
                    const E *__restrict__ preactivation = nullptr,
                    float *__restrict__ dbias = nullptr) {
  constexpr int RX = S <= 2 ? RXV : 4;
  extern __shared__ float dwp[];
  const int ch = threadIdx.x;
  const int base = blockIdx.y * blockDim.y * RX;
  const int pos0 = base + threadIdx.y * RX;
  const long long T = TrivialT ? 1 : Targ;
  const long long line = blockIdx.x;
  const long long leadingIdx = line / T;
  const long long trailingIdx = line % T;
  const long long xbase =
      (leadingIdx * (long long)D * T + trailingIdx) * 3 + ch;
  const long long vbase =
      (leadingIdx * (long long)Dout * T + trailingIdx) * 3 + ch;
  const long long pitch = T * 3;
  float biasSum = 0.f;

  if constexpr (DoDW) {
    for (int kx = threadIdx.y; kx < K; kx += blockDim.y)
      dwp[kx * 3 + ch] = 0.f;
    __syncthreads();
  }

#pragma unroll
  for (int rx = 0; rx < RX; ++rx) {
    const int pos = pos0 + rx;
    if constexpr (DoDX) {
      if (pos < D) {
        float acc = 0.f;
        for (int kx = 0; kx < K; ++kx) {
          const int source = pos + dw1d_padding_left(K, Causal) - kx;
          if (source >= 0 && source % S == 0 && source / S < Dout)
            acc = fmaf(
                Dw1dPair<E>::to_f(dw1d_load_grad<Activation>(
                    v, preactivation, vbase + (long long)(source / S) * pitch)),
                Dw1dPair<E>::to_f(w[kx * 3 + ch]), acc);
        }
        dX[xbase + (long long)pos * pitch] = Dw1dPair<E>::from_f(acc);
      }
    }
    if constexpr (DoDW) {
      if (pos < Dout) {
        const float vv = Dw1dPair<E>::to_f(dw1d_load_grad<Activation>(
            v, preactivation, vbase + (long long)pos * pitch));
        if (dbias)
          biasSum += vv;
        for (int kx = 0; kx < K; ++kx) {
          const int source = pos * S + kx - dw1d_padding_left(K, Causal);
          if (source >= 0 && source < D)
            atomicAdd(
                &dwp[kx * 3 + ch],
                vv * Dw1dPair<E>::to_f(x[xbase + (long long)source * pitch]));
        }
      }
    }
  }

  if constexpr (DoDW) {
    if (dbias)
      dwp[(K + threadIdx.y) * 3 + ch] = biasSum;
    __syncthreads();
    for (int kx = threadIdx.y; kx < K; kx += blockDim.y)
      atomicAdd(&dW[kx * 3 + ch], dwp[kx * 3 + ch]);
    if (dbias && threadIdx.y == 0) {
      float partial = 0.f;
      for (int tile = 0; tile < blockDim.y; ++tile)
        partial += dwp[(K + tile) * 3 + ch];
      atomicAdd(&dbias[ch], partial);
    }
  }
}

template <int S, bool DoDX, bool DoDW, bool Causal = false, typename E,
          Dw1dActivation Activation = Dw1dActivation::None>
static void dispatch_back_scalar_c3(int k, const E *x, const E *w, const E *v,
                                    float *dW, E *dX, Dw1dExtents e,
                                    cudaStream_t stream,
                                    const E *preactivation = nullptr,
                                    float *dbias = nullptr) {
  constexpr int RX = dw1d_rx_for_s(S);
  const int extent = DoDX ? e.dwork : e.dout;
  const int dbf = dw1d_dbf(extent, RX);
  const int db = dbf * RX;
  dim3 grid((unsigned)e.lines, (extent + db - 1) / db);
  dim3 block(3, dbf);
  const size_t smem =
      DoDW ? (size_t)(k + (dbias ? dbf : 0)) * 3 * sizeof(float) : 0;
  if (e.t == 1)
    dw1d_back_scalar_c3<S, true, DoDX, DoDW, Causal, E, Activation>
        <<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout,
                                        e.t, preactivation, dbias);
  else
    dw1d_back_scalar_c3<S, false, DoDX, DoDW, Causal, E, Activation>
        <<<grid, block, smem, stream>>>(x, w, v, dW, dX, k, e.dwork, e.dout,
                                        e.t, preactivation, dbias);
}
