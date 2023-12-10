#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <initializer_list>
#include <ostream>
#include <valarray>

#include "absl/log/check.h"

#include "uchen/core.h"
#include "uchen/model.h"

namespace uchen {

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

template <concepts::Arithmetic V, size_t Is, size_t Outputs>
  requires(Is > 0 && Outputs > 0)
struct Linear {
  using input_t = Vector<V, Is>;
  using output_t = Vector<V, Outputs>;
  constexpr static size_t outputs = Outputs;
  constexpr static size_t parameter_count = (Is + 1) * Outputs;

  template <concepts::Arithmetic V1, size_t S1>
  static Vector<V1, Outputs> Fn(const Vector<V1, S1>& inputs,
                                const std::valarray<float>& params) {
    LinearParameters<Is, Outputs> parameters(&params);
    Vector<V, Outputs> outputs;
    for (size_t output = 0; output < Outputs; ++output) {
      std::slice output_ind(output, 1, Outputs);
      outputs[output_ind] = parameters.bias(output);
      for (size_t input = 0; input < Is; ++input) {
        std::slice input_ind(input, 1, Is);
        outputs[output_ind] +=
            inputs[input_ind] * parameters.weight(output, input);
      }
    }
    return outputs;
  }
};

template <concepts::Arithmetic V, size_t S>
struct Relu {
  using input_t = Vector<V, S>;
  using output_t = input_t;
  constexpr static size_t outputs = S;
  constexpr static size_t parameter_count = 0;

  template <concepts::Arithmetic V1, size_t C1>
  static Vector<V1, C1> Fn(const Vector<V1, C1>& inputs,
                           const std::valarray<float>& /* parameters */) {
    return inputs.apply([](V1 x) { return x > 0 ? x : 0; });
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

template <size_t Outputs>
constexpr Layer<LinearLayerDesc<Outputs>> Linear;

constexpr Layer<ReluLayerDesc> Relu;

}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_V2_H_
