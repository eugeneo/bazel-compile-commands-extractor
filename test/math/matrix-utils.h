#ifndef UCHEN_TEST_MATH_MATRIX_UTILS_H
#define UCHEN_TEST_MATH_MATRIX_UTILS_H

#include <cstddef>

#include "uchen/math/matrix.h"

namespace uchen::math::testing {

template <size_t R, size_t C, bool RM = true,
          typename L = std::conditional_t<RM, RowMajor, ColumnMajor>>
Matrix<R, C, L, impl::InlineData<R * C>> numbers(int start = 0, int inc = 1) {
  Matrix<R, C, L, impl::InlineData<R * C>> matrix;
  for (size_t r = 0; r < R; ++r) {
    for (size_t c = 0; c < C; ++c) {
      matrix.data(r, c) = (r * C + c) * inc + start;
    }
  }
  return matrix;
}

template <size_t D, bool Dir,
          typename L = std::conditional_t<Dir, RowMajor, ColumnMajor>>
Matrix<D, D, L, impl::InlineData<D * D>> identity() {
  Matrix<D, D, L, impl::InlineData<D * D>> matrix;
  std::span<float> data = matrix.span();
  std::fill(data.begin(), data.end(), 0.f);
  for (size_t i = 0; i < D; ++i) {
    matrix.data(i, i) = 1;
  }
  return matrix;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows * Cols> Pack(
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows * Cols> packed;
  auto it = packed.begin();
  for (const auto& row : weights) {
    std::copy(row.begin(), row.end(), it);
    it += Cols;
  }
  return packed;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows*(Cols + 1)> Pack(
    std::array<float, Rows> biases,
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows*(Cols + 1)> packed;
  std::copy(biases.begin(), biases.end(), packed.begin());
  auto packed_weights = Pack<Rows, Cols>(weights);
  std::copy(packed_weights.begin(), packed_weights.end(),
            packed.begin() + Rows);
  return packed;
}

template <size_t Rows, size_t Cols>
std::array<float, Rows*(Cols)> PackT(
    std::initializer_list<std::array<float, Cols>> weights) {
  std::array<float, Rows*(Cols)> packed;
  size_t col = 0;
  for (const auto& weights_row : weights) {
    for (size_t j = 0; j < weights_row.size(); j++) {
      packed[j * Cols + col] = weights_row[j];
    }
    col += 1;
  }
  return packed;
}

template <typename... Args>
auto JoinArrays(Args... args) {
  std::array<float, (std::tuple_size_v<Args> + ...)> result;
  auto it = result.begin();
  for (const auto& a : {args...}) {
    std::copy(a.begin(), a.end(), it);
    it += a.size();
  }
  return result;
}
}  // namespace uchen::math::testing

#endif  // UCHEN_TEST_MATH_MATRIX_UTILS_H