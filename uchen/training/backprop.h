#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <type_traits>
#include <valarray>
#include <vector>

#include "uchen/input/text.h"
#include "uchen/layer_traits.h"
#include "uchen/layers.h"
#include "uchen/linear.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/softmax.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen::training {

template <typename I, typename G>
G ComputeGradients(const InputLayer<I>& layer, const I& input,
                   const G& output_gradients,
                   const Parameters<0>& /* parameters */,
                   std::span<float, 0> /* parameter_gradients */,
                   const void* /* area */) {
  return output_gradients;
}

template <typename I, size_t O>
Vector<float, I::elements> ComputeGradients(
    const Linear<I, O>& layer, const I& input,
    const Vector<float, O>& output_gradients,
    const Parameters<LayerTraits<Linear<I, O>, I>::parameter_count>& parameters,
    std::span<float, LayerTraits<Linear<I, O>, I>::parameter_count>
        parameter_gradients,
    const void* /* area */) {
  // Biases
  for (size_t i = 0; i < O; ++i) {
    parameter_gradients[i] = output_gradients[i];
  }
  auto store = std::make_unique<details::ArrayStore<float, I::elements>>(0);
  std::span result = store->data();
  // Weights
  for (size_t i = 0; i < I::elements; ++i) {
    for (size_t j = 0; j < O; j++) {
      parameter_gradients[(i + 1) * O + j] = input[i] * output_gradients[j];
      result[i] += output_gradients[j] * parameters[(i + 1) * O + j];
    }
  }
  return Vector<float, I::elements>(std::move(store));
}

template <typename V>
float ElementGradient(const Relu& /* relu */, const V& v, float loss_gradient) {
  if (v < 0) {
    return 0;
  } else {
    return loss_gradient;
  }
}

template <typename V>
float ElementGradient(const Sigmoid& /* relu */, const V& v,
                      float loss_gradient) {
  return static_cast<float>(v * (1 - v)) * loss_gradient;
}

template <typename I, typename Op>
Vector<float, I::elements> ComputeGradients(
    const ElementWise<I, Op>& layer, const I& input,
    const Vector<float, I::elements>& output_gradients,
    const Parameters<0>& parameters, std::span<float, 0> parameter_gradients,
    const void* /* area */) {
  auto store = details::ArrayStore<float, I::elements>::NewInstance(0);
  std::span span = store->data();
  Op op;
  for (size_t i = 0; i < I::elements; ++i) {
    span[i] = ElementGradient(op, input[i], output_gradients[i]);
  }
  return Vector<float, I::elements>(std::move(store));
}

template <typename C, typename V, size_t S>
Vector<float, S> ComputeGradients(const Categories<C, V, S>& layer,
                                  const Vector<V, S>& input,
                                  const Vector<float, S>& loss_gradient,
                                  const Parameters<0>& /* parameter */,
                                  std::span<float, 0> /* parameter_gradients */,
                                  const void* /* area */) {
  if constexpr (std::is_same_v<V, float>) {
    return input;
  } else {
    auto store = details::ArrayStore<float, S>::NewInstance();
    std::span data = store->data;
    for (size_t i = 0; i < S; i++) {
      data[i] = input[i];
    }
    return Vector<float, S>(std::move(store));
  }
}

}  // namespace uchen::training

#endif  // UCHEN_BACKPROP_H_