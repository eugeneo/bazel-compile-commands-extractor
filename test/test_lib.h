#ifndef UCHEN_TEST_LIB_H
#define UCHEN_TEST_LIB_H

#include <memory>
#include <ostream>
#include <utility>
#include <valarray>

#include "gmock/gmock.h"
#include "uchen/core.h"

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

// Ties lifetimes of the valarray and the Parameters object. Makes it more handy
// to create parameters for use in tests. It is pertinent not to let Parameters
// outlive the valarray.
template <size_t L>
auto MakeParametersAndValues(const std::valarray<float>& values) {
  using Par = Parameters<L>;
  auto result = std::make_unique<std::pair<Par, typename Par::store_t>>(
      std::make_pair(Par(nullptr), values));
  result->first = Parameters<L>(&result->second);
  return result;
}

template <size_t L>
auto MakeParametersAndValues(float value) {
  return MakeParametersAndValues<L>(std::valarray<float>(value, L));
}

template <typename Model>
auto MakeModelParametersAndValues(Model* model,
                                  const std::valarray<float>& values) {
  auto result =
      std::make_unique<std::pair<ModelParameters<Model>, std::valarray<float>>>(
          std::make_pair(
              ModelParameters<Model>(
                  model, Parameters<Model::all_parameters_count()>(nullptr)),
              values));
  result->first = ModelParameters(
      model, Parameters<Model::all_parameters_count()>(&result->second));
  return result;
}

template <typename Model>
auto MakeModelParametersAndValues(Model* model, float value) {
  return MakeModelParametersAndValues(
      model, std::valarray<float>(value, model->all_parameters_count()));
}

}  // namespace uchen::testing

#endif  // UCHEN_TEST_LIB_H