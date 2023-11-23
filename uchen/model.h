#ifndef UCHEN_MODEL_H_
#define UCHEN_MODEL_H_

#include "uchen/tensor.h"

namespace uchen {

template <typename V>
concept Arithmetic = std::is_arithmetic_v<V>;

template <typename M, typename V>
concept Model =
    requires(M m) {
      typename M::Output;
      typename M::Input;
      {
        M::eval(std::declval<typename M::Input>(), std::declval<std::span<V>>())
        } -> std::convertible_to<typename M::Output>;
      std::is_arithmetic_v<decltype(M::ParameterCount)>;
    };

template <typename S, size_t Dim>
class InputLayer {
 public:
  using Input = Tensor<S, Dim>;
  using Output = Tensor<S, Dim>;
  constexpr static size_t ParameterCount = 0;

  static Tensor<S, Dim> eval(const Tensor<S, Dim>& input,
                             std::span<S> parameters) {
    return std::move(input);
  }
};

}  // namespace uchen

#endif  // UCHEN_MODEL_H_