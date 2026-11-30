// Roofline micro-benchmarks for Apple-silicon GPUs (written for the M5 Pro).
//
// Compiled at runtime by roofline.swift (MTLDevice.makeLibrary(source:)), so no
// offline `metal` compiler is needed. Four families:
//
//   bw_*        streaming memory bandwidth (read-only, copy)
//   alu_*       scalar FMA peak of the shader cores (no matrix hardware)
//   sgmm_*      simdgroup_matrix 8x8 peak: the pre-M5 "matrix" path on the shader cores
//   na_peak_*   Metal 4 tensor_ops matmul2d on operands already on-chip: the path that
//               reaches the M5 per-core Neural Accelerators
//   gemm_*      real device-memory GEMM via matmul2d, used for the token sweep (roofline)
//
// Every kernel writes something derived from its result so the compiler cannot
// delete the work.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// ---------------------------------------------------------------- bandwidth

kernel void bw_read(device const float4* src [[buffer(0)]],
                    device float* out        [[buffer(1)]],
                    constant uint& n4        [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint gsz [[threads_per_grid]])
{
    float4 acc0 = 0, acc1 = 0;
    uint i = gid;
    for (; i + gsz < n4; i += 2 * gsz) { acc0 += src[i]; acc1 += src[i + gsz]; }
    if (i < n4) acc0 += src[i];
    float4 a = acc0 + acc1;
    out[gid] = a.x + a.y + a.z + a.w;
}

kernel void bw_copy(device const float4* src [[buffer(0)]],
                    device float4* dst       [[buffer(1)]],
                    constant uint& n4        [[buffer(2)]],
                    uint gid [[thread_position_in_grid]],
                    uint gsz [[threads_per_grid]])
{
    for (uint i = gid; i < n4; i += gsz) dst[i] = src[i];
}

kernel void empty_kernel(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]])
{
    if (gid == 0xFFFFFFFF) out[0] = 1;
}

// ---------------------------------------------------------------- scalar ALU peak
// 16 independent FMA chains per thread; FLOPs = 2 * 4 lanes * 16 chains * iters.

#define ALU_KERNEL(NAME, T, T4)                                                   \
kernel void NAME(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], \
                 uint gid [[thread_position_in_grid]])                            \
{                                                                                 \
    T4 m = T4(T(0.999), T(1.001), T(0.998), T(1.002));                            \
    T4 c = T4(T(1e-3));                                                           \
    T4 x[16];                                                                     \
    for (int j = 0; j < 16; ++j) x[j] = T4(T(gid & 7) * T(1e-3) + T(j) * T(1e-2)); \
    for (uint i = 0; i < iters; ++i) {                                            \
        _Pragma("unroll")                                                         \
        for (int j = 0; j < 16; ++j) x[j] = fma(x[j], m, c);                      \
    }                                                                             \
    T4 s = 0;                                                                     \
    for (int j = 0; j < 16; ++j) s += x[j];                                       \
    out[gid] = float(s.x + s.y + s.z + s.w);                                      \
}
ALU_KERNEL(alu_f32, float, float4)
ALU_KERNEL(alu_f16, half, half4)

// ---------------------------------------------------------------- simdgroup_matrix peak
// 8 independent 8x8x8 MMA chains per simdgroup; FLOPs = 8 * 1024 * iters per simdgroup.

#define SGMM_KERNEL(NAME, TIN, TACC)                                              \
kernel void NAME(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], \
                 uint sgid [[simdgroup_index_in_threadgroup]],                    \
                 uint tgid [[threadgroup_position_in_grid]],                      \
                 uint lane [[thread_index_in_simdgroup]])                         \
{                                                                                 \
    simdgroup_matrix<TIN, 8, 8> a = make_filled_simdgroup_matrix<TIN, 8, 8>(TIN(1e-3)); \
    simdgroup_matrix<TIN, 8, 8> b = make_filled_simdgroup_matrix<TIN, 8, 8>(TIN(2e-3)); \
    simdgroup_matrix<TACC, 8, 8> c[8];                                            \
    for (int j = 0; j < 8; ++j) c[j] = make_filled_simdgroup_matrix<TACC, 8, 8>(TACC(j)); \
    for (uint i = 0; i < iters; ++i) {                                            \
        _Pragma("unroll")                                                         \
        for (int j = 0; j < 8; ++j) simdgroup_multiply_accumulate(c[j], a, b, c[j]); \
    }                                                                             \
    for (int j = 1; j < 8; ++j) simdgroup_multiply_accumulate(c[0], a, b, c[j]);  \
    threadgroup TACC tmp[8 * 64];                                                 \
    simdgroup_store(c[0], tmp + sgid * 64, 8);                                    \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                \
    if (lane == 0) out[tgid * 8 + sgid] = float(tmp[sgid * 64]);                  \
}
SGMM_KERNEL(sgmm_f16_f32acc, half, float)
SGMM_KERNEL(sgmm_f16_f16acc, half, half)
SGMM_KERNEL(sgmm_bf16_f32acc, bfloat, float)

// ---------------------------------------------------------------- Neural Accelerator peak
// matmul2d with A and B resident in threadgroup memory and C in a cooperative
// (register) tensor, run `iters` times in multiply_accumulate mode. No device
// memory traffic inside the loop, so this is the tensor-op compute ceiling.
// FLOPs = 2 * TM * TN * TK * iters per threadgroup.

template <typename TIN, typename TACC, int TM, int TN, int TK, int SG>
inline void na_peak_impl(device float* out, uint iters, uint tid, uint tgid,
                         threadgroup TIN* As, threadgroup TIN* Bs)
{
    for (uint i = tid; i < TM * TK; i += SG * 32) As[i] = TIN(float((i * 7) % 13) * 1e-3f);
    for (uint i = tid; i < TK * TN; i += SG * 32) Bs[i] = TIN(float((i * 5) % 11) * 1e-3f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // extents are innermost-first: A is TM x TK row-major -> (TK, TM)
    auto tA = tensor<threadgroup TIN, extents<int32_t, TK, TM>, tensor_inline>(As, extents<int32_t, TK, TM>());
    auto tB = tensor<threadgroup TIN, extents<int32_t, TN, TK>, tensor_inline>(Bs, extents<int32_t, TN, TK>());

    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<SG>> op;
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TACC>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;

    for (uint i = 0; i < iters; ++i) op.run(tA, tB, cT);

    float s = 0;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) s += float(cT[i]);
    out[tgid * SG * 32 + tid] = s;
}

#define NA_PEAK(NAME, TIN, TACC, TM, TN, TK, SG)                                  \
kernel void NAME(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], \
                 uint tid [[thread_index_in_threadgroup]],                        \
                 uint tgid [[threadgroup_position_in_grid]])                      \
{                                                                                 \
    threadgroup TIN As[TM * TK];                                                  \
    threadgroup TIN Bs[TK * TN];                                                  \
    na_peak_impl<TIN, TACC, TM, TN, TK, SG>(out, iters, tid, tgid, As, Bs);       \
}
NA_PEAK(na_peak_f16_f32acc_32x32x32_sg1, half, float, 32, 32, 32, 1)
NA_PEAK(na_peak_f16_f32acc_64x32x32_sg4, half, float, 64, 32, 32, 4)
NA_PEAK(na_peak_f16_f32acc_64x64x32_sg4, half, float, 64, 64, 32, 4)
NA_PEAK(na_peak_f16_f16acc_64x64x32_sg4, half, half, 64, 64, 32, 4)
NA_PEAK(na_peak_bf16_f32acc_64x64x32_sg4, bfloat, float, 64, 64, 32, 4)
NA_PEAK(na_peak_i8_i32acc_64x64x32_sg4, int8_t, int32_t, 64, 64, 32, 4)

// ---------------------------------------------------------------- device-memory GEMM
// C[M,N] = A[M,K] * B[K,N], all row-major half, via matmul2d. Each threadgroup
// owns a TM x TN output tile; grid = (ceil(N/TN), ceil(M/TM)). Destination is half
// (what a transformer layer writes); accumulation precision is the op's.
// M is the token count T, K = d_in, N = d_out: the shape of one linear layer.

template <int TM, int TN, int SG>
inline void gemm_impl(device half* A, device half* B, device half* C,
                      int M, int N, int K, uint2 tg)
{
    auto gA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(K, M));
    auto gB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(N, K));
    auto gC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(N, M));

    constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent));
    matmul2d<desc, execution_simdgroups<SG>> op;

    int m0 = tg.y * TM, n0 = tg.x * TN;
    if (m0 + TM <= M && n0 + TN <= N) {
        auto tA = gA.template slice<dynamic_extent, TM>(0, m0);
        auto tB = gB.template slice<TN, dynamic_extent>(n0, 0);
        auto tC = gC.template slice<TN, TM>(n0, m0);
        op.run(tA, tB, tC);
    } else {
        auto tA = gA.slice(0, m0);
        auto tB = gB.slice(n0, 0);
        auto tC = gC.slice(n0, m0);
        op.run(tA, tB, tC);
    }
}

#define GEMM(NAME, TM, TN, SG)                                                    \
kernel void NAME(device half* A [[buffer(0)]], device half* B [[buffer(1)]],      \
                 device half* C [[buffer(2)]], constant int4& mnk [[buffer(3)]],  \
                 uint2 tg [[threadgroup_position_in_grid]])                       \
{ gemm_impl<TM, TN, SG>(A, B, C, mnk.x, mnk.y, mnk.z, tg); }
GEMM(gemm_16x64_sg1, 16, 64, 1)
GEMM(gemm_32x64_sg2, 32, 64, 2)
GEMM(gemm_64x32_sg4, 64, 32, 4)
GEMM(gemm_64x64_sg4, 64, 64, 4)
GEMM(gemm_128x64_sg4, 128, 64, 4)
GEMM(gemm_128x128_sg4, 128, 128, 4)
GEMM(gemm_8x128_sg1, 8, 128, 1)

// Plain GEMV-style kernel for T <= 8 on the shader cores (no matrix hardware):
// one simdgroup per output column block; this is the memory-bound reference.
kernel void gemv_rows(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]],
                      device half* C [[buffer(2)]], constant int4& mnk [[buffer(3)]],
                      uint gid [[thread_position_in_grid]])
{
    // each thread owns 4 consecutive output columns n..n+3 for all M rows (M <= 8)
    int M = mnk.x, N = mnk.y, K = mnk.z;
    int n = gid * 4;
    if (n >= N) return;
    float4 acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = 0; k < K; ++k) {
        float4 b = float4(*(device const half4*)(B + (size_t)k * N + n));
        for (int m = 0; m < M; ++m) acc[m] += float(A[m * K + k]) * b;
    }
    for (int m = 0; m < M; ++m) *(device half4*)(C + (size_t)m * N + n) = half4(acc[m]);
}

// ---------------------------------------------------------------- v2 peaks (anti-hoisting)
// sgmm2: the A operand is re-loaded from threadgroup memory each iteration (8 rotating
// tiles), so the compiler cannot hoist the loop-invariant A*B product out of the loop,
// which is what inflated sgmm_* above.

#define SGMM2_KERNEL(NAME, TIN, TACC)                                             \
kernel void NAME(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], \
                 uint sgid [[simdgroup_index_in_threadgroup]],                    \
                 uint tgid [[threadgroup_position_in_grid]],                      \
                 uint tid  [[thread_index_in_threadgroup]],                       \
                 uint lane [[thread_index_in_simdgroup]])                         \
{                                                                                 \
    threadgroup TIN As[8 * 64];                                                   \
    for (uint i = tid; i < 8 * 64; i += 256) As[i] = TIN(float(i % 13) * 1e-3f); \
    threadgroup_barrier(mem_flags::mem_threadgroup);                              \
    simdgroup_matrix<TIN, 8, 8> b = make_filled_simdgroup_matrix<TIN, 8, 8>(TIN(2e-3)); \
    simdgroup_matrix<TACC, 8, 8> c[8];                                            \
    for (int j = 0; j < 8; ++j) c[j] = make_filled_simdgroup_matrix<TACC, 8, 8>(TACC(j)); \
    for (uint i = 0; i < iters; ++i) {                                            \
        simdgroup_matrix<TIN, 8, 8> a;                                            \
        simdgroup_load(a, As + (i & 7) * 64, 8);                                  \
        _Pragma("unroll")                                                         \
        for (int j = 0; j < 8; ++j) simdgroup_multiply_accumulate(c[j], a, b, c[j]); \
    }                                                                             \
    threadgroup TACC tmp[8 * 64];                                                 \
    float s = 0;                                                                  \
    for (int j = 0; j < 8; ++j) {                                                 \
        simdgroup_store(c[j], tmp + sgid * 64, 8);                                \
        simdgroup_barrier(mem_flags::mem_threadgroup);                            \
        s += float(tmp[sgid * 64 + lane]);                                        \
        simdgroup_barrier(mem_flags::mem_threadgroup);                            \
    }                                                                             \
    out[tgid * 256 + tid] = s;                                                    \
}
SGMM2_KERNEL(sgmm2_f16_f32acc, half, float)
SGMM2_KERNEL(sgmm2_f16_f16acc, half, half)

// na_reg: matmul2d with both inputs in cooperative (register) tensors, loaded once,
// so the loop measures only the op itself. FLOPs = 2*TM*TN*TK per run per TG.
template <typename TIN, typename TACC, int TM, int TN, int TK, int SG>
inline void na_reg_impl(device float* out, uint iters, uint tid, uint tgid,
                        threadgroup TIN* As, threadgroup TIN* Bs)
{
    for (uint i = tid; i < TM * TK; i += SG * 32) As[i] = TIN(float((i * 7) % 13) * 1e-3f);
    for (uint i = tid; i < TK * TN; i += SG * 32) Bs[i] = TIN(float((i * 5) % 11) * 1e-3f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto tA = tensor<threadgroup TIN, extents<int32_t, TK, TM>, tensor_inline>(As, extents<int32_t, TK, TM>());
    auto tB = tensor<threadgroup TIN, extents<int32_t, TN, TK>, tensor_inline>(Bs, extents<int32_t, TN, TK>());
    constexpr auto desc = matmul2d_descriptor(TM, TN, TK, false, false, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    static_assert(SG == 1, "cooperative inputs need a single simdgroup");
    matmul2d<desc, execution_simdgroup> op;
    auto cA = op.template get_left_input_cooperative_tensor<TIN, TIN, TACC>();
    auto cB = op.template get_right_input_cooperative_tensor<TIN, TIN, TACC>();
    cA.load(tA); cB.load(tB);
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), TACC>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) cT[i] = 0;
    for (uint i = 0; i < iters; ++i) op.run(cA, cB, cT);
    float s = 0;
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) if (cT.is_valid_element(i)) s += float(cT[i]);
    out[tgid * SG * 32 + tid] = s;
}
#define NA_REG(NAME, TIN, TACC, TM, TN, TK, SG)                                   \
kernel void NAME(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]], \
                 uint tid [[thread_index_in_threadgroup]],                        \
                 uint tgid [[threadgroup_position_in_grid]])                      \
{                                                                                 \
    threadgroup TIN As[TM * TK];                                                  \
    threadgroup TIN Bs[TK * TN];                                                  \
    na_reg_impl<TIN, TACC, TM, TN, TK, SG>(out, iters, tid, tgid, As, Bs);        \
}
NA_REG(na_reg_f16_f32acc_16x32x16_sg1, half, float, 16, 32, 16, 1)
NA_REG(na_reg_f16_f32acc_32x32x32_sg1, half, float, 32, 32, 32, 1)
NA_REG(na_reg_f16_f32acc_16x16x32_sg1, half, float, 16, 16, 32, 1)
NA_REG(na_reg_f16_f32acc_32x32x16_sg1, half, float, 32, 32, 16, 1)
NA_REG(na_reg_f16_f16acc_32x32x32_sg1, half, half, 32, 32, 32, 1)
NA_REG(na_reg_bf16_f32acc_32x32x32_sg1, bfloat, float, 32, 32, 32, 1)
NA_REG(na_reg_i8_i32acc_32x32x32_sg1, int8_t, int32_t, 32, 32, 32, 1)

// scalar-float FMA variant: 32 independent scalar chains
kernel void alu_f32_scalar(device float* out [[buffer(0)]], constant uint& iters [[buffer(1)]],
                           uint gid [[thread_position_in_grid]])
{
    float x[32];
    for (int j = 0; j < 32; ++j) x[j] = float(gid & 7) * 1e-3f + float(j) * 1e-2f;
    float m = 0.999f, c = 1e-3f;
    for (uint i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) x[j] = fma(x[j], m, c);
    }
    float s = 0;
    for (int j = 0; j < 32; ++j) s += x[j];
    out[gid] = s;
}
