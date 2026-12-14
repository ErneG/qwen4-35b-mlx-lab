#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct Dimensions { uint m, k, n; };

// Register operands follow the same 16x32 MMA geometry as MLX's NAX GEMM.
template <typename T, typename Acc, typename O, int TK>
inline void multiply_registers(device T *a, device T *b, device O *c,
                               constant Dimensions &d, uint2 tile, uint simdgroup) {
    constexpr int TM = 16;
    constexpr int TN = 32;
    const uint row = tile.y * 64 + simdgroup / 2 * TM;
    const uint col = tile.x * 64 + simdgroup % 2 * TN;
    const array<int, 2> ab_stride = {1, int(d.k)};
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, TK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm;
    auto left = gemm.template get_left_input_cooperative_tensor<T, T, Acc>();
    auto right = gemm.template get_right_input_cooperative_tensor<T, T, Acc>();
    auto accum = gemm.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(left)>, remove_addrspace_t<decltype(right)>, Acc>();
    using AShape = extents<int, TK, TM>;
    using BShape = extents<int, TK, TN>;
    for (uint half_tile = 0; half_tile < 2; ++half_tile) {
        const uint r = row + half_tile * 32;
        for (auto it = accum.begin(); it != accum.end(); ++it) *it = Acc(0);
        for (uint kk = 0; kk < d.k; kk += TK) {
            tensor<device T, AShape, tensor_inline> at(a + r * d.k + kk, AShape(), ab_stride);
            tensor<device T, BShape, tensor_inline> bt(b + col * d.k + kk, BShape(), ab_stride);
            left.load(at);
            right.load(bt);
            gemm.run(left, right, accum);
        }
        for (auto it = accum.begin(); it != accum.end(); ++it) {
            const auto idx = accum.get_multidimensional_index(it);
            c[(r + idx[1]) * d.n + col + idx[0]] = O(*it);
        }
    }
}

#define REGISTER_KERNEL(name, input, accum, output, tk) \
kernel void name(device input *a [[buffer(0)]], device input *b [[buffer(1)]], \
                 device output *c [[buffer(2)]], constant Dimensions &d [[buffer(3)]], \
                 uint2 tile [[threadgroup_position_in_grid]], \
                 uint simdgroup [[simdgroup_index_in_threadgroup]]) { \
    multiply_registers<input, accum, output, tk>(a, b, c, d, tile, simdgroup); \
}

REGISTER_KERNEL(register_fp16, half, float, half, 16)
REGISTER_KERNEL(register_bf16, bfloat, float, bfloat, 16)
REGISTER_KERNEL(register_int8, int8_t, int32_t, int32_t, 16)

#if __HAVE_METAL_FP8_E4M3_FORMAT_TYPE__
kernel void register_fp8(device uchar *a [[buffer(0)]], device uchar *b [[buffer(1)]],
                         device half *c [[buffer(2)]], constant Dimensions &d [[buffer(3)]],
                         uint2 tile [[threadgroup_position_in_grid]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int TM = 16, TN = 32, TK = 32;
    const uint row = tile.y * 64 + simdgroup / 2 * TM;
    const uint col = tile.x * 64 + simdgroup % 2 * TN;
    const array<int, 2> strides = {1, int(d.k)};
    using AShape = extents<int, TK, TM>;
    using BShape = extents<int, TK, TN>;
    using AT = tensor<device metal_fp8_e4m3_format, AShape, tensor_inline>;
    using BT = tensor<device metal_fp8_e4m3_format, BShape, tensor_inline>;
    constexpr auto desc = matmul2d_descriptor(
        TM, TN, TK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> gemm;
    auto accum = gemm.get_destination_cooperative_tensor<AT, BT, float>();
    for (uint half_tile = 0; half_tile < 2; ++half_tile) {
        const uint r = row + half_tile * 32;
        for (auto it = accum.begin(); it != accum.end(); ++it) *it = 0.0f;
        for (uint kk = 0; kk < d.k; kk += TK) {
            AT at(a + r * d.k + kk, AShape(), strides);
            BT bt(b + col * d.k + kk, BShape(), strides);
            gemm.run(at, bt, accum);
        }
        for (auto it = accum.begin(); it != accum.end(); ++it) {
            const auto idx = accum.get_multidimensional_index(it);
            c[(r + idx[1]) * d.n + col + idx[0]] = half(*it);
        }
    }
}
#endif
