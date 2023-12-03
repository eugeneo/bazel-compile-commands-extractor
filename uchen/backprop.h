#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <valarray>

#include "uchen/model.h"
#include "uchen/v2.h"

namespace uchen {

template <typename L>
struct Backprop {};

template <concepts::Arithmetic V, size_t Inputs, size_t Outputs>
struct Backprop<v2::Linear<V, Inputs, Outputs>> {
  static std::valarray<float> ParameterGradients(
      const std::valarray<V>& inputs, const std::valarray<float>& gradients) {
    DCHECK_GT(inputs.size(), 0);
    DCHECK_EQ(inputs.size() % Inputs, 0);
    DCHECK_EQ(gradients.size(), Outputs * inputs.size() / Inputs);
    std::valarray<float> parameter_gradients((Inputs + 1) * Outputs);
    parameter_gradients[std::slice(Inputs, Outputs, Inputs + 1)] = gradients;
    for (size_t output = 0; output < Outputs; ++output) {
      parameter_gradients[output * (Inputs + 1) + Inputs] =
          gradients[std::slice(output, gradients.size() / Outputs, Outputs)]
              .sum();
      for (size_t input = 0; input < Inputs; ++input) {
        parameter_gradients[input + output * (Inputs + 1)] =
            (inputs[std::slice(input, inputs.size() / Inputs, Inputs)] *
             gradients[std::slice(output, gradients.size() / Outputs, Outputs)])
                .sum();
      }
    }
    return parameter_gradients;
  }

  static std::valarray<V> InputGradients(
      const std::valarray<V>& /* inputs */, const std::valarray<float>& params,
      const std::valarray<V>& output_gradients) {
    v2::LinearParameters<Inputs, Outputs> parameters(&params);
    DCHECK_GT(output_gradients.size(), 0);
    DCHECK_EQ(output_gradients.size() % Outputs, 0);
    size_t batches = output_gradients.size() / Outputs;
    std::valarray<V> input_gradients(batches * Inputs);
    for (size_t input = 0; input < Inputs; ++input) {
      for (size_t output = 0; output < Outputs; ++output) {
        input_gradients[std::slice(input, batches, Inputs)] +=
            output_gradients[std::slice(output, batches, Outputs)] *
            parameters.weight(output, input);
      }
    }
    return input_gradients;
  }
};

template <concepts::Arithmetic V, size_t S>
struct Backprop<v2::Relu<V, S>> {
  static std::valarray<V> InputGradients(std::valarray<V> inputs,
                                         const std::valarray<V>& parameters,
                                         const std::valarray<V>& gradients) {
    return inputs.apply([](const V& input) { return input > 0 ? 1.f : 0; }) *
           gradients;
  }

  static std::valarray<V> ParameterGradients(
      const std::valarray<V>& /* inputs */,
      const std::valarray<V>& /* gradients */) {
    return {};
  }
};

template <concepts::Arithmetic V, size_t Count>
struct Backprop<InputLayer<V, Count>> {
  static std::valarray<V> InputGradients(
      std::valarray<V> inputs, const std::valarray<V>& /* parameters */,
      std::valarray<V> /* gradients */) {
    return inputs.apply([](const V& input) { return V(1); });
  }

  static std::valarray<V> ParameterGradients(
      const std::valarray<V>& /* inputs */,
      const std::valarray<V>& /* gradients */) {
    return {};
  }
};

}  // namespace uchen

#endif  // UCHEN_BACKPROP_H_