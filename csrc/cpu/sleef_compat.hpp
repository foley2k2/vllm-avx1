// SPDX-License-Identifier: Apache-2.0
// Compatibility layer for Sleef functions when AVX2 is not available

#ifndef SLEEF_COMPAT_HPP
#define SLEEF_COMPAT_HPP

#include <cmath>
#include <immintrin.h>

// Provide scalar/AVX-only versions of Sleef functions
// These are slower but functional alternatives

namespace sleef_compat {

// exp for 8 floats (AVX2 version uses Sleef_expf8_u10)
inline void expf8_u10(const float* in, float* out) {
    // Use AVX with polynomial approximation
    __m128 x_low = _mm_loadu_ps(in);
    __m128 x_high = _mm_loadu_ps(in + 4);
    
    // Simple Taylor series approximation (not as accurate as Sleef but functional)
    auto exp_approx = [](__m128 x) -> __m128 {
        __m128 one = _mm_set1_ps(1.0f);
        __m128 result = one;
        __m128 term = one;
        
        for (int i = 1; i <= 6; ++i) {
            term = _mm_mul_ps(term, _mm_div_ps(x, _mm_set1_ps((float)i)));
            result = _mm_add_ps(result, term);
        }
        return result;
    };
    
    _mm_storeu_ps(out, exp_approx(x_low));
    _mm_storeu_ps(out + 4, exp_approx(x_high));
}

// tanh for 16 floats
inline void tanhf16_u10(const float* in, float* out) {
    for (int i = 0; i < 16; ++i) {
        out[i] = std::tanh(in[i]);
    }
}

// erf for 8 floats
inline void erff8_u10(const float* in, float* out) {
    for (int i = 0; i < 8; ++i) {
        out[i] = std::erf(in[i]);
    }
}

} // namespace sleef_compat

#endif // SLEEF_COMPAT_HPP
