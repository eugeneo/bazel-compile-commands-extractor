#include "uchen/math/matrix_iterator.h"

#include <cstddef>
#include <iterator>

namespace uchen::math::details {

StridedIterator operator+(StridedIterator it, std::ptrdiff_t dist) {
  return it += dist;
}

StridedIterator operator+(std::ptrdiff_t dist, StridedIterator it) {
  return it += dist;
}

StridedIterator operator-(StridedIterator it, std::ptrdiff_t dist) {
  return it -= dist;
}

StridedIterator operator-(std::ptrdiff_t dist, StridedIterator it) {
  return it -= dist;
}

static_assert(std::random_access_iterator<StridedIterator>);

}  // namespace uchen::math::details