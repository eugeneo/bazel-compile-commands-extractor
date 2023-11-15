#ifndef UCHEN_MULTIPLICATION_H_
#define UCHEN_MULTIPLICATION_H_

#include <cstddef>
#include <type_traits>

#include "uchen/operations.h"
#include "uchen/tensor.h"

namespace uchen {

template <typename S>
using Item = std::remove_reference_t<decltype(std::declval<S>().item(0))>;

template <typename S1, typename S2>
using MulRes = decltype(std::declval<Item<S1>>() * std::declval<Item<S2>>() +
                        std::declval<Item<S1>>() * std::declval<Item<S2>>());

template <typename S1, typename S2, size_t L1, size_t L2>
MulRes<S1, S2> operator*(const internal::View<S1, L1>& t1,
                         const internal::View<S2, L2>& t2) {
  MulRes<S1, S2> result = 0;
  size_t i = 0;
  for (const auto& item : t1) {
    result += item * t2[i++];
  }
  return result;
}

template <typename S1, typename S2, size_t D1, size_t D2, size_t DC>
Tensor<MulRes<S1, S2>, D1, D2> operator*(const internal::View<S1, D1, DC>& t1,
                                         const internal::View<S2, DC, D2>& t2) {
  auto tr = Transpose(t2);
  Tensor<MulRes<S1, S2>, D1, D2> result;
  for (size_t j = 0; j < D2; ++j) {
    Tensor<Item<S2>, DC> row = tr[j];
    for (size_t i = 0; i < D1; ++i) {
      result[i][j] = t1[i] * row;
    }
  }
  return result;
}

}  // namespace uchen
#endif  // UCHEN_MULTIPLICATION_H_