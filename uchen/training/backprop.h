#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <concepts>
#include <cstddef>
#include <ostream>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/input/text.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/utils.h"

namespace uchen::training {

struct Gradients {
  std::valarray<float> input_gradients;
  std::valarray<float> parameter_gradients;
};

template <typename L>
  requires(L::parameter_count == 0)
class LayerGradientBase {
 public:
  explicit LayerGradientBase(const L* layer, typename L::input_t&& input)
      : layer_(layer), input_(std::move(input)) {}

  typename L::output_t Forward() const { return (*layer_)(input_); }

 protected:
  const L* layer_;
  typename L::input_t input_;
};

template <typename Layer>
class LayerGradient : public LayerGradientBase<Layer> {
 public:
  static constexpr size_t parameter_count = Layer::parameter_count;

  explicit LayerGradient(const Layer* layer, typename Layer::input_t&& input)
      : LayerGradientBase<Layer>(layer, std::move(input)) {}
  explicit LayerGradient(
      const Layer* layer, typename Layer::input_t&& input,
      const Parameters<Layer::parameter_count>& /* parameter */)
      : LayerGradientBase<Layer>(layer, std::move(input)) {}

  Gradients Backward(const std::valarray<float>& gradients) const {
    return {.input_gradients = gradients, .parameter_gradients = {}};
  }
};

template <typename V, size_t Os>
class LayerGradient<Linear<V, Os>> {
 public:
  using L = Linear<V, Os>;

  explicit LayerGradient(const L* layer, typename L::input_t&& input,
                         const Parameters<L::parameter_count>& parameters)
      : layer_(layer), input_(std::move(input)), parameters_(parameters) {}

  typename L::output_t Forward() const {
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
    parameter_gradients[std::slice(Is, Os, Is + 1)] = gradients;
    for (size_t output = 0; output < Os; ++output) {
      parameter_gradients[output * (Is + 1) + Is] =
          gradients[std::slice(output, gradients.size() / Os, Os)].sum();
      for (size_t input = 0; input < Is; ++input) {
        std::valarray<float> g =
            gradients[std::slice(output, gradients.size() / Os, Os)];
        std::valarray<typename V::value_type> is =
            input_[std::slice(input, input_.size() / Is, Is)];
        parameter_gradients[input + output * (Is + 1)] =
            internal::MultiplyWithFloat16Fix(g, is).sum();
      }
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
            output_gradients[output] * parameters[output * (Is + 1) + input];
      }
    }
    return input_gradients;
  }

  const L* layer_;
  typename L::input_t input_;
  Parameters<L::parameter_count> parameters_;
};

template <typename V>
class LayerGradient<Relu<V>> : public LayerGradientBase<Relu<V>> {
 public:
  explicit LayerGradient(const Relu<V>* layer, V&& input)
      : LayerGradientBase<Relu<V>>(layer, std::move(input)) {}

  Gradients Backward(std::valarray<float> gradients) const {
    for (size_t i = 0; i < V::elements; ++i) {
      if (LayerGradientBase<Relu<V>>::input_[i] <= 0) {
        gradients[i] = 0;
      }
    }
    return {.input_gradients = std::move(gradients), .parameter_gradients = {}};
  }
};

template <typename V>
class LayerGradient<internal::ClampLayerDesc::ClampLayer<V>>
    : public LayerGradientBase<internal::ClampLayerDesc::ClampLayer<V>> {
 public:
  using Base = LayerGradientBase<internal::ClampLayerDesc::ClampLayer<V>>;

  explicit LayerGradient(
      const internal::ClampLayerDesc::ClampLayer<V>* layer,
      typename internal::ClampLayerDesc::ClampLayer<V>::input_t&& input)
      : Base(layer, std::move(input)) {}

  Gradients Backward(const std::valarray<float>& gradients) const {
    return {.input_gradients = gradients / Base::layer_->mult(Base::input_),
            .parameter_gradients = {}};
  }
};

template <typename Category, size_t S>
class LayerGradient<Categories<Category, S>>
    : public LayerGradientBase<Categories<Category, S>> {
 public:
  explicit LayerGradient(const Categories<Category, S>* layer,
                         typename Categories<Category, S>::input_t&& input)
      : LayerGradientBase<Categories<Category, S>>(layer, std::move(input)) {}

  Gradients Backward(const std::valarray<float>& gradients) const {
    return {.input_gradients = utils::ToFloatValarray(
                LayerGradientBase<Categories<Category, S>>::input_.array()),
            .parameter_gradients = {}};
  }
};

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

}  // namespace std

#endif  // UCHEN_BACKPROP_H_