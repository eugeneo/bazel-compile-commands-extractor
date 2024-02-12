#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <cstddef>
#include <ostream>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"

namespace uchen::training {

namespace internal {

template <concepts::Arithmetic V>
auto MultiplyWithFloat16Fix(const std::valarray<float>& a,
                            const std::valarray<V>& b) {
  return a * b;
}

// Can't cast _Float16 to float, so we need to do this.
inline std::valarray<float> MultiplyWithFloat16Fix(
    const std::valarray<float>& a, const std::valarray<_Float16>& b) {
  std::valarray<float> b_float(b.size());
  for (size_t i = 0; i < b.size(); ++i) {
    b_float[i] = static_cast<float>(b[i]);
  }
  return a * b_float;
}

}  // namespace internal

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
    const std::valarray<float>& parameters,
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
                           const Vector<V, Inputs>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = LinearInputGradients<Inputs, Outputs>(
              layer.GetParameters(), output_gradients),
          .parameter_gradients = LinearParameterGradients<V, Inputs, Outputs>(
              inputs, output_gradients)};
}

template <typename V, size_t S>
Gradients ComputeGradients(const Relu<V, S>& layer, const Vector<V, S>& inputs,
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
                           const std::valarray<V>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename V>
Gradients ComputeGradients(const PassthroughLayer<V>& layer, const V& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = output_gradients, .parameter_gradients = {}};
}

template <typename V, typename Category, size_t S>
Gradients ComputeGradients(const Categories<V, Category, S>& layer,
                           const Vector<V, S>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {.input_gradients = inputs.array(), .parameter_gradients = {}};
}

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

}  // namespace std

#endif  // UCHEN_BACKPROP_H_