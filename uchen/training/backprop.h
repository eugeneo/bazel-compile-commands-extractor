#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iostream>
#include <limits>
#include <ostream>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/log.h"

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

struct Gradients {
  std::valarray<float> input_gradients;
  std::valarray<float> parameter_gradients;
};

template <typename L>
  requires(LayerTraits<L, typename L::input_t>::parameter_count == 0)
class LayerGradientBase {
 public:
  explicit LayerGradientBase(const L* layer, typename L::input_t&& input)
      : layer_(layer), input_(std::move(input)) {}

  typename L::output_t Forward(auto /* interceptor */) const {
    return (*layer_)(input_);
  }

 protected:
  const L* layer_;
  typename L::input_t input_;
};

template <typename Layer>
class LayerGradient : public LayerGradientBase<Layer> {
 public:
  explicit LayerGradient(const Layer* layer, typename Layer::input_t&& input)
      : LayerGradientBase<Layer>(layer, std::move(input)) {}
  explicit LayerGradient(
      const Layer* layer, typename Layer::input_t&& input,
      const Parameters<LayerTraits<
          Layer, typename Layer::input_t>::parameter_count>& /* parameter */)
      : LayerGradientBase<Layer>(layer, std::move(input)) {}

  Gradients Backward(const std::valarray<float>& gradients) const {
    return {.input_gradients = gradients, .parameter_gradients = {}};
  }
};

template <typename V, size_t Os>
class LayerGradient<Linear<V, Os>> {
 public:
  using L = Linear<V, Os>;

  explicit LayerGradient(
      const L* layer, V&& input,
      const Parameters<LayerTraits<L, typename L::input_t>::parameter_count>&
          parameters)
      : layer_(layer), input_(std::move(input)), parameters_(parameters) {}

  typename LayerTraits<L, V>::output_t Forward(auto interceptor) const {
    return (*layer_)(input_, parameters_);
  }

  Gradients Backward(const std::valarray<float>& gradients) const {
    return {.input_gradients = LinearInputGradients(parameters_, gradients),
            .parameter_gradients = LinearParameterGradients(gradients)};
  }

 private:
  std::valarray<float> LinearParameterGradients(
      const std::valarray<float>& gradients) const {
    DCHECK_EQ(gradients.size(), Os) << gradients;
    constexpr size_t Is = V::elements;
    std::valarray<float> parameter_gradients((Is + 1) * Os);
    // Biases
    parameter_gradients[std::slice(0, Os, 1)] = gradients;
    for (size_t i = 0; i < Is; ++i) {
      parameter_gradients[std::slice(Os * (i + 1), Os, 1)] =
          gradients * input_[i];
    }
    return parameter_gradients;
  }

  std::valarray<float> LinearInputGradients(
      const Parameters<(V::elements + 1) * Os>& parameters,
      const std::valarray<float>& output_gradients) const {
    constexpr size_t Is = V::elements;
    DCHECK_EQ(output_gradients.size(), Os);
    std::valarray<float> input_gradients(0.f, Is);
    for (size_t input = 0; input < Is; ++input) {
      for (size_t output = 0; output < Os; ++output) {
        input_gradients[input] +=
            output_gradients[output] * parameters[(input + 1) * Os + output];
      }
    }
    return input_gradients;
  }

  const L* layer_;
  typename L::input_t input_;
  Parameters<LayerTraits<L, typename L::input_t>::parameter_count> parameters_;
};

template <typename V, size_t C>
std::valarray<float> ElementWiseInputsGradient(Relu /* op */,
                                               const Vector<V, C>& input) {
  std::valarray<float> result(C);
  for (size_t i = 0; i < C; i++) {
    result[i] = static_cast<float>(input[i] > 0 ? 1 : 0);
  }
  return result;
}

template <typename V, size_t C>
std::valarray<float> ElementWiseInputsGradient(Sigmoid /* op */,
                                               const Vector<V, C>& input) {
  std::valarray<float> result(C);
  for (size_t i = 0; i < C; ++i) {
    auto v = input[i];
    result[i] = (v == 0 || v == 1)
                    ? std::numeric_limits<float>::min()
                    : static_cast<float>(input[i] * (1 - input[i]));
  }
  return result;
}

template <typename V, typename Op>
class LayerGradient<ElementWise<V, Op>>
    : public LayerGradientBase<ElementWise<V, Op>> {
 public:
  using Base = LayerGradientBase<ElementWise<V, Op>>;

  explicit LayerGradient(const ElementWise<V, Op>* layer, V&& input)
      : Base(layer, std::move(input)) {}

  Gradients Backward(std::valarray<float> gradients) const {
    return {.input_gradients =
                ElementWiseInputsGradient(Op(), Base::input_) * gradients,
            .parameter_gradients = {}};
  }
};

template <typename Category, typename V, size_t S>
class LayerGradient<Categories<Category, V, S>>
    : public LayerGradientBase<Categories<Category, V, S>> {
 public:
  explicit LayerGradient(const Categories<Category, V, S>* layer,
                         typename Categories<Category, V, S>::input_t&& input)
      : LayerGradientBase<Categories<Category, V, S>>(layer, std::move(input)) {
  }

  Gradients Backward(const std::valarray<float>& gradients) const {
    std::valarray<float> v(S);
    float* __restrict it = std::begin(v);
    for (const auto& v :
         LayerGradientBase<Categories<Category, V, S>>::input_) {
      *it++ = v;
    }
    return {.input_gradients = std::move(v), .parameter_gradients = {}};
  }
};

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

}  // namespace std

#endif  // UCHEN_BACKPROP_H_