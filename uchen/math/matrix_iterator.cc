#include "uchen/math/matrix_iterator.h"

#include <cstddef>

namespace uchen::math::details {

MatrixIterator operator+(MatrixIterator it, std::ptrdiff_t dist) {
  return it += dist;
}

MatrixIterator operator+(std::ptrdiff_t dist, MatrixIterator it) {
  return it += dist;
}

MatrixIterator operator-(MatrixIterator it, std::ptrdiff_t dist) {
  return it -= dist;
}

MatrixIterator operator-(std::ptrdiff_t dist, MatrixIterator it) {
  return it -= dist;
}

}  // namespace uchen::math::details