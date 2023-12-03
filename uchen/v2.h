#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <valarray>

#include "absl/log/check.h"

#include "uchen/static_utils.h"

namespace uchen::v2 {

template <size_t Inputs, size_t Outputs>
  requires(Inputs > 0 && Outputs > 0)
class LinearParameters {
 public:
  explicit LinearParameters(const std::valarray<float>* parameters)
      : parameters_(parameters) {
    DCHECK_EQ(parameters->size(), (Inputs + 1) * Outputs);
  }

  float weight(size_t output, size_t input) {
    DCHECK_LT(output, Outputs);
    DCHECK_LE(input, Inputs);
    return (*parameters_)[output * (Inputs + 1) + input];
  }

  float bias(size_t output) {
    DCHECK_LT(output, Outputs);
    return weight(output, Inputs);
  }

 private:
  const std::valarray<float>* parameters_;
};

template <Arithmetic V, size_t Is, size_t Outputs>
  requires(Is > 0 && Outputs > 0)
struct Linear {
  using input_t = std::valarray<V>;
  using output_t = std::valarray<V>;
  constexpr static size_t outputs = Outputs;
  constexpr static size_t parameter_count = (Is + 1) * Outputs;

  static std::valarray<V> Fn(const std::valarray<V>& inputs,
                             const std::valarray<float>& params) {
    LinearParameters<Is, Outputs> parameters(&params);
    DCHECK_EQ(inputs.size() % Is, 0);
    size_t num_batches = inputs.size() / Is;
    DCHECK_GT(num_batches, 0);
    std::valarray<V> outputs(V{}, num_batches * Outputs);
    for (size_t output = 0; output < Outputs; ++output) {
      std::slice output_ind(output, num_batches, Outputs);
      outputs[output_ind] = parameters.bias(output);
      for (size_t input = 0; input < Is; ++input) {
        std::slice input_ind(input, num_batches, Is);
        outputs[output_ind] +=
            inputs[input_ind] * parameters.weight(output, input);
      }
    }
    return outputs;
  }
};

template <Arithmetic V, size_t S>
struct Relu {
  using input_t = std::valarray<V>;
  using output_t = input_t;
  constexpr static size_t outputs = S;
  constexpr static size_t parameter_count = 0;

  static std::valarray<V> Fn(const std::valarray<V>& inputs,
                             const std::valarray<float>& /* parameters */) {
    return inputs.apply([](V x) { return x > 0 ? x : 0; });
  }
};

template <Arithmetic V, size_t Elements>
struct InputLayer {
  using input_t = std::valarray<V>;
  using output_t = input_t;
  constexpr static size_t parameter_count = 0;
  constexpr static size_t outputs = Elements;

  static output_t Fn(const input_t& inputs,
                     const std::valarray<float>& /* parameters */) {
    DCHECK_GT(inputs.size(), 0);
    DCHECK_EQ(inputs.size() % Elements, 0);
    return inputs;
  }
};

template <size_t Outputs>
struct LinearLayerDesc {
  template <concepts::InputLayer IL>
  using stack_t =
      Linear<typename IL::output_t::value_type, IL::outputs, Outputs>;
};

struct ReluLayerDesc {
  template <concepts::InputLayer IL>
  using stack_t = Relu<typename IL::output_t::value_type, IL::outputs>;
};

namespace layers {
template <Arithmetic V, size_t Elements>
constexpr Model<InputLayer<V, Elements>> SimpleInput;

template <size_t Outputs>
constexpr Layer<LinearLayerDesc<Outputs>> Linear;

constexpr Layer<ReluLayerDesc> Relu;

}  // namespace layers

}  // namespace uchen::v2

#endif  // UCHEN_V2_H_
