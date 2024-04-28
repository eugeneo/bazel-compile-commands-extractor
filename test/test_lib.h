#ifndef UCHEN_TEST_LIB_H
#define UCHEN_TEST_LIB_H

#include <memory>
#include <ostream>
#include <utility>
#include <valarray>

#include "gmock/gmock.h"
#include "uchen/parameters.h"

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
    if (arg[i] < expected[i] - 0.005f || arg[i] > expected[i] + 0.005f) {
      *result_listener << "value mismatch at index " << i << ": " << arg[i]
                       << " != " << expected[i];
      return false;
    }
  }
  return true;
}

// Ties lifetimes of the valarray and the Parameters object. Makes it more handy
// to create parameters for use in tests. It is pertinent not to let Parameters
// outlive the valarray.
template <size_t L>
Parameters<L> MakeParametersAndValues(const std::valarray<float>& values) {
  return Parameters<L>(std::make_shared<std::valarray<float>>(values));
}

template <size_t L>
Parameters<L> MakeParametersAndValues(float value) {
  return MakeParametersAndValues<L>(std::valarray<float>(value, L));
}

inline std::vector<float> RearrangeLinear(
    const std::vector<std::vector<float>>& data) {
  std::vector<float> result;
  size_t outputs = data.size();
  for (size_t i = 1; i < outputs; i++) {
    EXPECT_EQ(data[i - 1].size(), data[i].size()) << i;
  }
  result.resize(outputs * data[0].size());
  for (size_t i = 0; i < outputs; ++i) {
    result[i] = data[i].back();
    for (size_t j = 0; j < data[i].size() - 1; ++j) {
      result[(j + 1) * outputs + i] = data[i][j];
    }
  }
  return result;
}

}  // namespace uchen::testing

#endif  // UCHEN_TEST_LIB_H