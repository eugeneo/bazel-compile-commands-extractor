#ifndef UCHEN_MATH_PRIMITIVES_H
#define UCHEN_MATH_PRIMITIVES_H

#include <span>

namespace uchen::math {

float DotProduct(std::span<const float> a, std::span<const float> b);

}  // namespace uchen::math

#endif  // UCHEN_MATH_PRIMITIVES_H