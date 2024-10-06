#include "uchen/math/matrix_iterator.h"

#include <cstddef>
#include <iterator>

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

static_assert(std::random_access_iterator<MatrixIterator>);

}  // namespace uchen::math::details