#ifndef UCHEN_MATH_PRIMITIVES_H
#define UCHEN_MATH_PRIMITIVES_H

#include <cstdint>
#include <span>

namespace uchen::math {

float DotProduct(std::span<const float> a, std::span<const float> b);

/*
    Multiplies matrix A stored in column-major format by vector B and writes
    the result to C.

    This is tied to the way linear layers are implemented in the Uchen ML.
*/
void MatrixByVector(std::span<const float> a, std::span<const float> b,
                    std::span<float> out);

// Returns the number of SIMD lanes.
// Code outside this header should not use this function. It is only here for
// tests that need to test edge cases.
uint16_t GetLanesForTest();

}  // namespace uchen::math

#endif  // UCHEN_MATH_PRIMITIVES_H