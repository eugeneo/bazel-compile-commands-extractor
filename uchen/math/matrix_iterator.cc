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

bool operator!=(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 != 0;
}

bool operator==(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 == 0;
}

bool operator<(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 < 0;
}

bool operator<=(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 <= 0;
}

bool operator>(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 > 0;
}

bool operator>=(StridedIterator it1, StridedIterator it2) {
  return it1 <=> it2 >= 0;
}

static_assert(std::random_access_iterator<StridedIterator>, "Error");

}  // namespace uchen::math::details