#ifndef UCHEN_BACKPROP_H_
#define UCHEN_BACKPROP_H_

#include <cstddef>
#include <ostream>
#include <valarray>

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"

namespace uchen::training {

class Gradients {
 public:
  Gradients(const std::valarray<float>& parameter_gradients,
            const std::valarray<float>& input_gradients)
      : parameter_gradients_(parameter_gradients),
        input_gradients_(input_gradients) {}

  const std::valarray<float>& parameter_gradients() const {
    return parameter_gradients_;
  }

  const std::valarray<float>& input_gradients() const {
    return input_gradients_;
  }

 private:
  std::valarray<float> parameter_gradients_;
  std::valarray<float> input_gradients_;
};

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
  // Compute softmax outputs
  Vector<float, S> softmax_outputs = layer(inputs).raw_weights();

  // Compute the Jacobian matrix
  std::valarray<float> jacobian(S * S);
  for (size_t i = 0; i < S; ++i) {
    for (size_t j = 0; j < S; ++j) {
      if (i == j) {
        jacobian[i * S + j] = softmax_outputs[i] * (1 - softmax_outputs[j]);
      } else {
        jacobian[i * S + j] = -softmax_outputs[i] * softmax_outputs[j];
      }
    }
  }

  // Compute the gradients
  std::valarray<float> gradients(S);
  for (size_t i = 0; i < S; ++i) {
    for (size_t j = 0; j < S; ++j) {
      gradients[i] += jacobian[i * S + j] * output_gradients[j];
    }
  }

  return {{}, gradients};
}

}  // namespace uchen::training

namespace std {
std::ostream& operator<<(std::ostream& os,
                         const uchen::training::Gradients& gradients);
}

#endif  // UCHEN_BACKPROP_H_