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

template <typename V, size_t Inputs, size_t Outputs>
std::valarray<float> LinearParameterGradients(
    const Vector<V, Inputs>& inputs, const std::valarray<float>& gradients) {
  DCHECK_EQ(gradients.size(), Outputs) << gradients;
  std::valarray<float> parameter_gradients((Inputs + 1) * Outputs);
  // Biases
  parameter_gradients[std::slice(Inputs, Outputs, Inputs + 1)] = gradients;
  for (size_t output = 0; output < Outputs; ++output) {
    parameter_gradients[output * (Inputs + 1) + Inputs] =
        gradients[std::slice(output, gradients.size() / Outputs, Outputs)]
            .sum();
    for (size_t input = 0; input < Inputs; ++input) {
      std::valarray<float> g =
          gradients[std::slice(output, gradients.size() / Outputs, Outputs)];
      std::valarray<V> is =
          inputs[std::slice(input, inputs.size() / Inputs, Inputs)];
      parameter_gradients[input + output * (Inputs + 1)] =
          internal::MultiplyWithFloat16Fix(g, is).sum();
    }
  }
  return parameter_gradients;
}

template <size_t Inputs, size_t Outputs>
static std::valarray<float> LinearInputGradients(
    const Parameters<(Inputs + 1) * Outputs>& parameters,
    const std::valarray<float>& output_gradients) {
  DCHECK_GT(output_gradients.size(), 0);
  DCHECK_EQ(output_gradients.size() % Outputs, 0);
  size_t batches = output_gradients.size() / Outputs;
  std::valarray<float> input_gradients(batches * Inputs);
  for (size_t input = 0; input < Inputs; ++input) {
    for (size_t output = 0; output < Outputs; ++output) {
      input_gradients[std::slice(input, batches, Inputs)] +=
          output_gradients[std::slice(output, batches, Outputs)] *
          parameters[output * (Inputs + 1) + input];
    }
  }
  return input_gradients;
}

template <typename V, size_t Inputs, size_t Outputs>
Gradients ComputeGradients(const Linear<V, Inputs, Outputs>& layer,
                           const Parameters<(Inputs + 1) * Outputs>& parameters,
                           const Vector<V, Inputs>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = LinearInputGradients<Inputs, Outputs>(
              parameters, output_gradients),
          .parameter_gradients = LinearParameterGradients<V, Inputs, Outputs>(
              inputs, output_gradients)};
}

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

template <typename V, size_t Count>
Gradients ComputeGradients(const InputLayer<V, Count>& layer,
                           const Parameters<0>& parameters,
                           const std::valarray<V>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename V>
Gradients ComputeGradients(const PassthroughLayer<V>& layer,
                           const Parameters<0>& parameters, const V& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename V, typename Category, size_t S>
Gradients ComputeGradients(const Categories<V, Category, S>& layer,
                           const Parameters<0>& parameters,
                           const Vector<V, S>& inputs,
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

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

}  // namespace std

#endif  // UCHEN_BACKPROP_H_