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
class LayerGradientBase {
 public:
  explicit LayerGradientBase(const L* layer, typename L::input_t&& input)
      : layer_(layer), input_(std::move(input)) {}

  typename L::output_t Forward(
      const Parameters<L::parameter_count>& parameters) const {
    if constexpr (L::parameter_count == 0) {
      return (*layer_)(input_);
    } else {
      return (*layer_)(input_, parameters);
    }
  }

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

  Gradients Backward(const Parameters<Layer::parameter_count>& parameters,
                     const std::valarray<float>& gradients) const {
    return {.input_gradients = gradients, .parameter_gradients = {}};
  }
};

template <typename V, size_t Is, size_t Os>
class LayerGradient<Linear<V, Is, Os>>
    : public LayerGradientBase<Linear<V, Is, Os>> {
 public:
  using L = Linear<V, Is, Os>;

  explicit LayerGradient(const L* layer, typename L::input_t&& input)
      : LayerGradientBase<Linear<V, Is, Os>>(layer, std::move(input)) {}

  Gradients Backward(const Parameters<Is * Os + Os>& parameters,
                     const std::valarray<float>& gradients) const {
    return {.input_gradients = LinearInputGradients(parameters, gradients),
            .parameter_gradients = LinearParameterGradients(gradients)};
  }

 private:
  std::valarray<float> LinearParameterGradients(
      const std::valarray<float>& gradients) const {
    DCHECK_EQ(gradients.size(), Os) << gradients;
    std::valarray<float> parameter_gradients((Is + 1) * Os);
    // Biases
    parameter_gradients[std::slice(Is, Os, Is + 1)] = gradients;
    for (size_t output = 0; output < Os; ++output) {
      parameter_gradients[output * (Is + 1) + Is] =
          gradients[std::slice(output, gradients.size() / Os, Os)].sum();
      for (size_t input = 0; input < Is; ++input) {
        std::valarray<float> g =
            gradients[std::slice(output, gradients.size() / Os, Os)];
        std::valarray<V> is =
            LayerGradientBase<Linear<V, Is, Os>>::input_[std::slice(
                input, LayerGradientBase<Linear<V, Is, Os>>::input_.size() / Is,
                Is)];
        parameter_gradients[input + output * (Is + 1)] =
            internal::MultiplyWithFloat16Fix(g, is).sum();
      }
    }
    return parameter_gradients;
  }

  std::valarray<float> LinearInputGradients(
      const Parameters<(Is + 1) * Os>& parameters,
      const std::valarray<float>& output_gradients) const {
    DCHECK_GT(output_gradients.size(), 0);
    DCHECK_EQ(output_gradients.size() % Os, 0);
    size_t batches = output_gradients.size() / Os;
    std::valarray<float> input_gradients(batches * Is);
    for (size_t input = 0; input < Is; ++input) {
      for (size_t output = 0; output < Os; ++output) {
        input_gradients[std::slice(input, batches, Is)] +=
            output_gradients[std::slice(output, batches, Os)] *
            parameters[output * (Is + 1) + input];
      }
    }
    return input_gradients;
  }
};

template <typename V, size_t S>
class LayerGradient<Relu<V, S>> : public LayerGradientBase<Relu<V, S>> {
 public:
  explicit LayerGradient(const Relu<V, S>* layer,
                         typename Relu<V, S>::input_t&& input)
      : LayerGradientBase<Relu<V, S>>(layer, std::move(input)) {}

  Gradients Backward(const Parameters<0>& /* parameters */,
                     std::valarray<float> gradients) const {
    for (size_t i = 0; i < S; ++i) {
      if (LayerGradientBase<Relu<V, S>>::input_[i] <= 0) {
        gradients[i] = 0;
      }
    }
    return {.input_gradients = std::move(gradients), .parameter_gradients = {}};
  }
};

template <typename V, size_t Is>
class LayerGradient<layers::internal::ClampLayerDesc::ClampLayer<V, Is>>
    : public LayerGradientBase<
          layers::internal::ClampLayerDesc::ClampLayer<V, Is>> {
 public:
  using Base =
      LayerGradientBase<layers::internal::ClampLayerDesc::ClampLayer<V, Is>>;

  explicit LayerGradient(
      const layers::internal::ClampLayerDesc::ClampLayer<V, Is>* layer,
      typename layers::internal::ClampLayerDesc::ClampLayer<V, Is>::input_t&&
          input)
      : Base(layer, std::move(input)) {}

      Gradients Backward(const Parameters<0>& /* parameters */,
                         const std::valarray<float>& gradients) const {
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

  Gradients Backward(const Parameters<0>& /* parameters */,
                     const std::valarray<float>& gradients) const {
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