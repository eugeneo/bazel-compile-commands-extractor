#ifndef UCHEN_LINEAR_H_
#define UCHEN_LINEAR_H_

#include "uchen/model.h"

namespace uchen {

template <typename V, Model<V> M, size_t OutputNeurons = 1>
  requires(OutputNeurons > 0)
class Linear {
 public:
  using Input = typename M::Input;
  static constexpr size_t ParameterCount =
      (M::Output::Dimensions[0] + 1) * OutputNeurons;
  using Output = Tensor<V, OutputNeurons>;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    std::span<P> span = parameters.template first<M::ParameterCount>();
    Output result;
    for (size_t i = 0; i < OutputNeurons; ++i) {
      result[i] = parameters[OutputNeurons * M::Output::Dimensions[0] + i];
      for (size_t j = 0; j < M::Output::Dimensions[0]; ++j) {
        result[i] += input[j] * span[j + i * M::Output::Dimensions[0]];
      }
    }
    return result;
  }
};

template <typename V, Model<V> M>
class Linear<V, M, 1> {
 public:
  using Input = typename M::Input;
  using Output = V;
  static constexpr size_t ParameterCount =
      M::ParameterCount + M::Output::Dimensions[0] + 1;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    typename M::Output v = M::eval(input, parameters);
    V result = parameters[M::ParameterCount + M::Output::Dimensions[0]];
    for (size_t i = 0; i < M::Output::Dimensions[0]; ++i) {
      result += v[i] * parameters[M::ParameterCount + i];
    }
    return result;
  }
};

}  // namespace uchen

#endif  // UCHEN_LINEAR_H_