#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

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

template <typename V, size_t S>
Gradients ComputeGradients(const Relu<V, S>& layer,
                           const Parameters<0>& /* parameters */,
                           const Vector<V, S>& inputs,
                           std::valarray<float> output_gradients) {
  for (size_t i = 0; i < S; ++i) {
    if (inputs[i] <= 0) {
      output_gradients[i] = 0;
    }
  }
  return {.input_gradients = std::move(output_gradients),
          .parameter_gradients = {}};
}

template <typename V>
Gradients ComputeGradients(const PassthroughLayer<V>& layer,
                           const Parameters<0>& parameters, const V& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename Category, size_t S>
Gradients ComputeGradients(const Categories<Category, S>& layer,
                           const Parameters<0>& parameters,
                           const Vector<double, S>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = utils::ToFloatValarray(inputs.array()),
          .parameter_gradients = {}};
}

template <typename CharacterProcessor>
Gradients ComputeGradients(
    const input::Tokenizer<CharacterProcessor>& layer,
    const Parameters<0>& parameters,
    const typename input::Tokenizer<CharacterProcessor>::input_t& inputs,
    const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <size_t IL, typename TE>
Gradients ComputeGradients(
    const input::Encoder<IL, TE>& layer, const Parameters<0>& parameters,
    const typename input::Encoder<IL, TE>::input_t& inputs,
    const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename V, size_t Is>
Gradients ComputeGradients(
    const layers::internal::ClampLayerDesc::ClampLayer<V, Is>& layer,
    const Parameters<0>& parameters, const Vector<V, Is>& inputs,
    const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients / layer.mult(inputs),
          .parameter_gradients = {}};
}

template <typename Layer>
class LayerGradient {
 public:
  static constexpr size_t parameter_count = Layer::parameter_count;

  explicit LayerGradient(const Layer* layer) : layer_(layer) {}

  typename Layer::output_t Forward(
      const typename Layer::input_t& input,
      const Parameters<Layer::parameter_count>& parameters) const {
    if constexpr (Layer::parameter_count == 0) {
      return (*layer_)(input);
    } else {
      return (*layer_)(input, parameters);
    }
  }

  Gradients Backward(const typename Layer::input_t& input,
                     const Parameters<Layer::parameter_count>& parameters,
                     const std::valarray<float>& gradients) const {
    return ComputeGradients(*layer_, parameters, input, gradients);
  }

 private:
  const Layer* layer_;
};

template <typename V, size_t Is, size_t Os>
class LayerGradient<Linear<V, Is, Os>> {
 public:
  using L = Linear<V, Is, Os>;

  explicit LayerGradient(const L* layer) : layer_(layer) {}

  typename L::output_t Forward(
      const Vector<V, Is>& input,
      const Parameters<Is * Os + Os>& parameters) const {
    return (*layer_)(input, parameters);
  }

  Gradients Backward(const Vector<V, Is>& input,
                     const Parameters<Is * Os + Os>& parameters,
                     const std::valarray<float>& gradients) const {
    return {.input_gradients = LinearInputGradients(parameters, gradients),
            .parameter_gradients = LinearParameterGradients(input, gradients)};
  }

 private:
  std::valarray<float> LinearParameterGradients(
      const Vector<V, Is>& inputs,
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
        std::valarray<V> is = inputs[std::slice(input, inputs.size() / Is, Is)];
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
  const L* layer_;
};

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

}  // namespace std

#endif  // UCHEN_BACKPROP_H_