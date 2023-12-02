#ifndef UCHEN_CORE_H_
#define UCHEN_CORE_H_

#include <type_traits>
#include <valarray>

#include "uchen/v2.h"

namespace uchen::v2 {

template <typename L>
concept Layer = requires(L /* l */) {
                  typename L::input_t;
                  std::is_arithmetic_v<decltype(L::parameter_count_v)>;
                };

namespace internal {
template <size_t SkipParams, Layer T, Layer... Ts>
auto Fold(auto&& inputs, const std::valarray<float>& parameters) {
  auto result = T::Fn(
      inputs, parameters[std::slice(SkipParams, T::parameter_count_v, 1)]);
  if constexpr (sizeof...(Ts) > 0) {
    return Fold<SkipParams + T::parameter_count_v, Ts...>(result, parameters);
  } else {
    return result;
  }
}

}  // namespace internal

template <Layer L, Layer... Ls>
class Model {
 public:
  auto operator()(std::add_rvalue_reference_t<typename L::input_t> input,
                  const std::valarray<float>& parameters) const {
    return internal::Fold<0, L, Ls...>(input, parameters);
  }
  // template <typename T2>
  // constexpr auto operator|(Layer<T2> layer) const {
  //   return Layer<typename T2::template Wrapped<T>>();
  // }

  // auto operator()(const auto& input, auto* parameters) const {
  //   if constexpr (internal::IsInput<T>::value) {
  //     return M::eval(input, parameters);
  //   } else {
  //     auto&& parent = Layer<typename M::Previous>()(input, parameters);
  //     return M::eval(parent, parameters);
  //   }
  // }

  // using M = T;
};

namespace layer {
template <Arithmetic V, size_t Inputs>
constexpr Model<Input<V, Inputs>> InputLayer;
}

// template <size_t N>
// struct LinearLayer {
//   template <typename T>
//   using Wrapped = ::uchen::Linear<T, N>;
// };

// struct ReluLayer {
//   template <typename T>
//   using Wrapped = ::uchen::Relu<T>;
// };

// template <typename T, size_t N>
// constexpr Layer<InputLayer<T, N>> TensorInput;
// template <size_t N>
// constexpr Layer<LinearLayer<N>> Linear;
// constexpr Layer<ReluLayer> Relu;

};  // namespace uchen::v2

#endif  // UCHEN_CORE_H_