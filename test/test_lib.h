#ifndef UCHEN_TEST_LIB_H
#define UCHEN_TEST_LIB_H

#include <ostream>
#include <valarray>

#include "gmock/gmock.h"

namespace std {

template <typename T>
void PrintTo(const std::valarray<T>& array, std::ostream* os) {
  *os << "[" << array.size() << "]{";
  bool first = true;
  for (auto& v : array) {
    if (!first) {
      *os << ", ";
    }
    *os << v;
    first = false;
  }
  *os << "}";
}

}  // namespace std

namespace uchen::testing {

MATCHER_P(EqValarray, expected, "") {
  if (arg.size() != expected.size()) {
    *result_listener << "size mismatch: " << arg.size()
                     << " != " << expected.size();
    return false;
  }
  for (std::size_t i = 0; i < arg.size(); ++i) {
    if (arg[i] != expected[i]) {
      *result_listener << "value mismatch at index " << i << ": " << arg[i]
                       << " != " << expected[i];
      return false;
    }
  }
  return true;
}

}  // namespace uchen::testing

#endif  // UCHEN_TEST_LIB_H