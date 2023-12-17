#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <cstddef>
#include <ostream>
#include <type_traits>
#include <valarray>
#include <vector>

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"

namespace uchen::training {

class Gradients {
 public:
  Gradients(const std::valarray<float>& parameter_gradients,
            const std::valarray<float>& input_gradients)
      : parameter_gradients_(parameter_gradients),
        input_gradients_(input_gradients) {
    // LOG(INFO) << "Create";
  }

  // ~Gradients() { LOG(INFO) << "Destroyed"; }

  std::valarray<float> parameter_gradients() const {
    return parameter_gradients_;
  }

  std::valarray<float> input_gradients() const { return input_gradients_; }

 private:
  std::valarray<float> parameter_gradients_;
  std::valarray<float> input_gradients_;
};

template <size_t I>
  requires(I == 0 || I == 1)
std::valarray<float> get(const Gradients& gradients) {
  if constexpr (I == 0) {
    return gradients.input_gradients();
  } else {
    return gradients.parameter_gradients();
  }
}

template <concepts::Arithmetic V, size_t Inputs, size_t Outputs>
std::valarray<float> LinearParameterGradients(
    const Vector<V, Inputs>& inputs, const std::valarray<float>& gradients) {
  DCHECK_EQ(gradients.size(), Outputs);
  std::valarray<float> parameter_gradients((Inputs + 1) * Outputs);
  parameter_gradients[std::slice(Inputs, Outputs, Inputs + 1)] = gradients;
  for (size_t output = 0; output < Outputs; ++output) {
    // Biases
    parameter_gradients[output * (Inputs + 1) + Inputs] =
        gradients[std::slice(output, gradients.size() / Outputs, Outputs)]
            .sum();
    for (size_t input = 0; input < Inputs; ++input) {
      std::valarray<float> g =
          gradients[std::slice(output, gradients.size() / Outputs, Outputs)];
      std::valarray<float> is =
          inputs[std::slice(input, inputs.size() / Inputs, Inputs)];
      parameter_gradients[input + output * (Inputs + 1)] = (g * is).sum();
    }
  }
  return parameter_gradients;
}

template <concepts::Arithmetic V, size_t Inputs, size_t Outputs>
static std::valarray<V> LinearInputGradients(
    const std::valarray<float>& parameters,
    const std::valarray<V>& output_gradients) {
  DCHECK_GT(output_gradients.size(), 0);
  DCHECK_EQ(output_gradients.size() % Outputs, 0);
  size_t batches = output_gradients.size() / Outputs;
  std::valarray<V> input_gradients(batches * Inputs);
  for (size_t input = 0; input < Inputs; ++input) {
    for (size_t output = 0; output < Outputs; ++output) {
      input_gradients[std::slice(input, batches, Inputs)] +=
          output_gradients[std::slice(output, batches, Outputs)] *
          parameters[output * (Inputs + 1) + input];
    }
  }
  return input_gradients;
}

template <concepts::Arithmetic V, size_t Inputs, size_t Outputs>
Gradients ComputeGradients(const Linear<V, Inputs, Outputs>& layer,
                           const Vector<V, Inputs>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {
      LinearParameterGradients<V, Inputs, Outputs>(inputs, output_gradients),
      LinearInputGradients<V, Inputs, Outputs>(layer.GetParameters(),
                                               output_gradients)};
}

template <concepts::Arithmetic V, size_t S>
Gradients ComputeGradients(const Relu<V, S>& layer, const Vector<V, S>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {{}, inputs.array().apply([](const V& input) {
            return input > 0 ? 1.f : 0;
          }) * output_gradients};
}

template <concepts::Arithmetic V, size_t Count>
Gradients ComputeGradients(const InputLayer<V, Count>& layer,
                           const std::valarray<V>& inputs,
                           const std::valarray<float>& output_gradients) {
  return {{}, inputs.apply([](const V& input) { return V(1); })};
}

template <concepts::Arithmetic V, size_t S, typename Category>
Gradients ComputeGradients(const Softmax<V, S, Category>& layer,
                           const Vector<V, S>& inputs,
                           const std::valarray<float>& output_gradients) {
  std::valarray<V> softmax_outputs = layer(inputs).raw_weights().array();

  std::valarray<float> gradients(0.f, S);
  for (size_t i = 0; i < S; ++i) {
    std::valarray<float> deltas(0.f, S);
    deltas[i] = 1;
    gradients[i] = softmax_outputs[i] *
                   (output_gradients * (deltas - softmax_outputs)).sum();
  }

  return {{}, gradients};
}

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);

template <>
struct tuple_size<uchen::training::Gradients>
    : public std::integral_constant<size_t, 2> {};

template <size_t I>
struct tuple_element<I, uchen::training::Gradients> {
  using type = std::valarray<float>;
};
}  // namespace std

#endif  // UCHEN_BACKPROP_H_