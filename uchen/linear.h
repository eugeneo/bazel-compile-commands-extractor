#ifndef UCHEN_LINEAR_H_
#define UCHEN_LINEAR_H_

#include <valarray>
#include <vector>

#include "uchen/model.h"
#include "uchen/tensor.h"

namespace uchen {

template <typename Params, typename V, size_t Len>
concept Parrs = requires(Params* parameters, size_t start_index,
                         const Tensor<V, Len>& value) {
                  {
                    parameters->VectorMul(start_index, value)
                    } -> std::convertible_to<V>;
                };

template <Arithmetic V, size_t Len, Parrs<V, Len> Params>
V VectorMul(Params* parameters, size_t start_index,
            const Tensor<V, Len>& value) {
  return parameters->VectorMul(start_index, value);
}

template <Arithmetic V, size_t Len>
V VectorMul(std::vector<V>* parameters, size_t start_index,
            const Tensor<V, Len>& value) {
  DCHECK_GE(parameters->size(), start_index + Len + 1);
  V result = (*parameters)[start_index];
  for (size_t i = 0; i < Len; ++i) {
    result += (*parameters)[start_index + i + 1] * value[i];
  }
  return result;
}

template <Arithmetic V, size_t Len>
V VectorMul(std::valarray<V>* parameters, size_t start_index,
            const Tensor<V, Len>& value) {
  DCHECK_GE(parameters->size(), start_index + Len + 1);
  V result = (*parameters)[start_index];
  for (size_t i = 0; i < Len; ++i) {
    result += (*parameters)[start_index + i + 1] * value[i];
  }
  return result;
}

template <Model M, size_t OutputNeurons = 1>
  requires(OutputNeurons > 0)
class Linear {
 public:
  using Element = typename M::Element;
  using Input = typename M::Output;
  using Output = Tensor<Element, OutputNeurons>;
  using Previous = M;

  static constexpr size_t ParameterCount =
      (M::Output::Dimensions[0] + 1) * OutputNeurons;

  template <typename Ps>
  static Output eval(const Input& input, Ps* parameters) {
    Output result;
    for (size_t i = 0; i < OutputNeurons; ++i) {
      result[i] = VectorMul(
          parameters, M::ParameterCount + (M::Output::Dimensions[0] + 1) * i,
          input);
    }
    return result;
  }
};

template <Model M>
class Linear<M, 1> {
 public:
  using Element = typename M::Element;
  using Input = typename M::Output;
  using Output = Element;
  using Previous = M;

  static constexpr size_t ParameterCount =
      M::ParameterCount + M::Output::Dimensions[0] + 1;

  template <typename Ps>
  static Output eval(const Input& input, Ps* parameters) {
    return VectorMul(parameters, M::ParameterCount, M::eval(input, parameters));
  }
};

}  // namespace uchen

#endif  // UCHEN_LINEAR_H_