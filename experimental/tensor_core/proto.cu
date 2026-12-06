#include "tc3.cuh"
#include "tcdw.cuh"
#include "v2.cuh"
template <typename E, bool Flip, int K>
static void fwd_k(const void *x, const void *w, void *o, int C, int D, long long lines, int T)
{ launch_tc3<K, 128, 8, 16, 1, E, Flip>((const E *)x, (const E *)w, (E *)o, C, D, lines, T); }
template <typename E, int K>
static void dw_k(const void *x, const void *v, float *dw, int C, int D, long long lines, int T)
{ launch_dw_tc<K, 128, 32, E>((const E *)x, (const E *)v, dw, C, D, lines, T); }
#define KS(F) switch (K) { case 3: F(3); break; case 5: F(5); break; case 7: F(7); break; case 9: F(9); break; case 15: F(15); break; case 31: F(31); break; case 63: F(63); break; case 127: F(127); break; default: return -1; }
extern "C" int tc_fwd(int bf, int flip, int K, const void *x, const void *w, void *o, int C, int D, long long lines, int T)
{
#define F1(k) do { if (bf) { if (flip) fwd_k<__nv_bfloat16, true, k>(x, w, o, C, D, lines, T); else fwd_k<__nv_bfloat16, false, k>(x, w, o, C, D, lines, T); } \
    else { if (flip) fwd_k<half, true, k>(x, w, o, C, D, lines, T); else fwd_k<half, false, k>(x, w, o, C, D, lines, T); } } while (0)
    KS(F1) return (int)cudaGetLastError();
}
extern "C" int tc_dw(int bf, int K, const void *x, const void *v, float *dw, int C, int D, long long lines, int T)
{
#define F2(k) do { if (bf) dw_k<__nv_bfloat16, k>(x, v, dw, C, D, lines, T); else dw_k<half, k>(x, v, dw, C, D, lines, T); } while (0)
    KS(F2) return (int)cudaGetLastError();
}
extern "C" int v2_fwd(int K, const float *x, const float *w, float *o, int C, int D, long long lines, int T)
{
#define F3(k) launch_v2<k, 16, 8, 8, float>(x, w, o, C, D, lines, T)
    KS(F3) return (int)cudaGetLastError();
}
