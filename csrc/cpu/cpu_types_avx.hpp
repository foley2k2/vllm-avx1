// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#ifndef CPU_TYPES_AVX_HPP
#define CPU_TYPES_AVX_HPP

#include <cstring>
#include <immintrin.h>
#include <torch/all.h>
#include <cmath>
#include "sleef_compat.hpp"

// AVX-only implementation for x86_64 without AVX2 support
// Uses __m128 (128-bit) registers instead of __m256 (256-bit)
// This provides 2x throughput over scalar but is slower than AVX2

namespace vec_op {

#define FORCE_INLINE __attribute__((always_inline)) inline

// Helper: horizontal sum for __m128
FORCE_INLINE float hsum_ps(__m128 v) {
    __m128 tmp = _mm_hadd_ps(v, v);
    tmp = _mm_hadd_ps(tmp, tmp);
    return _mm_csssf32(tmp);
}

// FP32Vec4: 4 floats in one __m128 register
struct FP32Vec4 {
    constexpr static int VEC_ELEM_NUM = 4;
    __m128 reg;
    
    explicit FP32Vec4(const void* ptr) : reg(_mm_loadu_ps((const float*)ptr)) {}
    explicit FP32Vec4(float v) : reg(_mm_set1_ps(v)) {}
    explicit FP32Vec4() : reg(_mm_setzero_ps()) {}
    
    void save(void* ptr) const { _mm_storeu_ps((float*)ptr, reg); }
    
    float reduce_sum() const { return hsum_ps(reg); }
    
    FP32Vec4 exp() const {
        // Approximate exp using polynomial (faster than std::exp)
        // This is a simplified version - real implementation would use Sleef or similar
        __m128 x = reg;
        __m128 one = _mm_set1_ps(1.0f);
        __m128 result = one;
        __m128 term = one;
        
        // Taylor series: e^x = 1 + x + x^2/2! + x^3/3! + ...
        for (int i = 1; i <= 8; ++i) {
            term = _mm_mul_ps(term, _mm_div_ps(x, _mm_set1_ps((float)i)));
            result = _mm_add_ps(result, term);
        }
        return FP32Vec4(result);
    }
    
    FP32Vec4 tanh() const {
        // Approximate tanh using rational approximation
        __m128 x2 = _mm_mul_ps(reg, reg);
        __m128 num = _mm_mul_ps(reg, _mm_set1_ps(3.0f));
        __m128 den = _mm_add_ps(_mm_set1_ps(3.0f), _mm_mul_ps(x2, _mm_set1_ps(1.0f)));
        return FP32Vec4(_mm_div_ps(num, den));
    }
};

// FP32Vec8: 8 floats using two __m128 registers
struct FP32Vec8 {
    constexpr static int VEC_ELEM_NUM = 8;
    __m128 reg_low, reg_high;
    
    explicit FP32Vec8(const void* ptr) {
        reg_low = _mm_loadu_ps((const float*)ptr);
        reg_high = _mm_loadu_ps((const float*)ptr + 4);
    }
    
    explicit FP32Vec8(float v) : reg_low(_mm_set1_ps(v)), reg_high(_mm_set1_ps(v)) {}
    explicit FP32Vec8() : reg_low(_mm_setzero_ps()), reg_high(_mm_setzero_ps()) {}
    
    void save(void* ptr) const {
        _mm_storeu_ps((float*)ptr, reg_low);
        _mm_storeu_ps((float*)ptr + 4, reg_high);
    }
    
    float reduce_sum() const {
        return hsum_ps(reg_low) + hsum_ps(reg_high);
    }
    
    FP32Vec8 exp() const {
        return FP32Vec8(FP32Vec4(reg_low).exp().reg, FP32Vec4(reg_high).exp().reg);
    }
    
    FP32Vec8 tanh() const {
        return FP32Vec8(FP32Vec4(reg_low).tanh().reg, FP32Vec4(reg_high).tanh().reg);
    }
    
    // Dot product with another vector
    float dot(const FP32Vec8& other) const {
        __m128 prod_low = _mm_mul_ps(reg_low, other.reg_low);
        __m128 prod_high = _mm_mul_ps(reg_high, other.reg_high);
        return hsum_ps(prod_low) + hsum_ps(prod_high);
    }
};

// FP32Vec16: 16 floats using four __m128 registers
struct FP32Vec16 {
    constexpr static int VEC_ELEM_NUM = 16;
    __m128 reg[4];
    
    explicit FP32Vec16(const void* ptr) {
        for (int i = 0; i < 4; ++i) {
            reg[i] = _mm_loadu_ps((const float*)ptr + i*4);
        }
    }
    
    explicit FP32Vec16(float v) {
        __m128 val = _mm_set1_ps(v);
        for (int i = 0; i < 4; ++i) reg[i] = val;
    }
    
    explicit FP32Vec16() {
        __m128 zero = _mm_setzero_ps();
        for (int i = 0; i < 4; ++i) reg[i] = zero;
    }
    
    void save(void* ptr) const {
        for (int i = 0; i < 4; ++i) {
            _mm_storeu_ps((float*)ptr + i*4, reg[i]);
        }
    }
    
    float reduce_sum() const {
        float sum = 0.0f;
        for (int i = 0; i < 4; ++i) {
            sum += hsum_ps(reg[i]);
        }
        return sum;
    }
    
    FP32Vec16 exp() const {
        FP32Vec16 result;
        for (int i = 0; i < 4; ++i) {
            result.reg[i] = FP32Vec4(reg[i]).exp().reg;
        }
        return result;
    }
    
    FP32Vec16 tanh() const {
        FP32Vec16 result;
        for (int i = 0; i < 4; ++i) {
            result.reg[i] = FP32Vec4(reg[i]).tanh().reg;
        }
        return result;
    }
    
    // Element-wise operations
    FP32Vec16 operator+(const FP32Vec16& other) const {
        FP32Vec16 result;
        for (int i = 0; i < 4; ++i) {
            result.reg[i] = _mm_add_ps(reg[i], other.reg[i]);
        }
        return result;
    }
    
    FP32Vec16 operator*(const FP32Vec16& other) const {
        FP32Vec16 result;
        for (int i = 0; i < 4; ++i) {
            result.reg[i] = _mm_mul_ps(reg[i], other.reg[i]);
        }
        return result;
    }
};

// FP16Vec8: 8 half-precision floats
struct FP16Vec8 {
    constexpr static int VEC_ELEM_NUM = 8;
    // TODO: Implement using float conversions
    
    explicit FP16Vec8(const void* ptr) {}
    explicit FP16Vec8(const FP32Vec8&) {}
    
    void save(void* ptr) const {}
};

// BF16Vec8, BF16Vec16, BF16Vec32 - similar TODOs
struct BF16Vec8 {
    constexpr static int VEC_ELEM_NUM = 8;
    explicit BF16Vec8(const void* ptr) {}
    explicit BF16Vec8(const FP32Vec8&) {}
    void save(void* ptr) const {}
};

struct BF16Vec16 {
    constexpr static int VEC_ELEM_NUM = 16;
    explicit BF16Vec16(const void* ptr) {}
    explicit BF16Vec16(const FP32Vec16&) {}
    void save(void* ptr) const {}
};

struct BF16Vec32 {
    constexpr static int VEC_ELEM_NUM = 32;
    explicit BF16Vec32(const void* ptr) {}
    explicit BF16Vec32(const uint8_t*, fp8_e4m3_tag) {}
    explicit BF16Vec32(const uint8_t*, fp8_e5m2_tag) {}
    explicit BF16Vec32(BF16Vec8&) {}
    void save(void* ptr) const {}
};

// Tags for FP8 constructors
struct fp8_e4m3_tag {};
struct fp8_e5m2_tag {};

} // namespace vec_op

#endif // CPU_TYPES_AVX_HPP
