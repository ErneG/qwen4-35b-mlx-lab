#include <arm_sme.h>
#include <stdint.h>

// Inputs are [inner, rows] and [inner, columns]. The output is row-major.
__arm_new("za") __arm_locally_streaming
int sme_matmul_f32(const float *a, const float *b, float *out,
                   uint32_t rows, uint32_t inner, uint32_t columns) {
    const uint32_t lanes = (uint32_t)svcntw();
    const uint32_t width = 2 * lanes;
    if (rows % width || columns % width) {
        return -1;
    }
    const svbool_t all = svptrue_b32();
    for (uint32_t r = 0; r < rows; r += width) {
        for (uint32_t c = 0; c < columns; c += width) {
            svzero_za();
            for (uint32_t k = 0; k < inner; ++k) {
                const float *left = a + k * rows + r;
                const float *right = b + k * columns + c;
                const svfloat32_t a0 = svld1_f32(all, left);
                const svfloat32_t a1 = svld1_f32(all, left + lanes);
                const svfloat32_t b0 = svld1_f32(all, right);
                const svfloat32_t b1 = svld1_f32(all, right + lanes);
                svmopa_za32_f32_m(0, all, all, a0, b0);
                svmopa_za32_f32_m(1, all, all, a0, b1);
                svmopa_za32_f32_m(2, all, all, a1, b0);
                svmopa_za32_f32_m(3, all, all, a1, b1);
            }
            for (uint32_t i = 0; i < lanes; ++i) {
                float *top = out + (r + i) * columns + c;
                float *bottom = top + lanes * columns;
                svst1_hor_za32(0, i, all, top);
                svst1_hor_za32(1, i, all, top + lanes);
                svst1_hor_za32(2, i, all, bottom);
                svst1_hor_za32(3, i, all, bottom + lanes);
            }
        }
    }
    return 0;
}
