#ifndef UCHEN_MULTIPLICATION_H_
#define UCHEN_MULTIPLICATION_H_

#include <cstddef>
#include <type_traits>

#include "uchen/tensor.h"

namespace uchen {

template <typename T1, typename T2, size_t L1, size_t L2>
decltype(std::declval<T1>() * std::declval<T2>()) DotProduct(
    const Tensor<T1, L1>& t1, const Tensor<T2, L2>& t2) {
  decltype(std::declval<T1>() * std::declval<T2>()) result = 0;
  size_t i = 0;
  for (const auto& item : t1) {
    result += item * t2[i++];
  }
  return result;
}

}  // namespace uchen
#endif  // UCHEN_MULTIPLICATION_H_