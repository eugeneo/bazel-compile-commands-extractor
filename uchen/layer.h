#ifndef UCHEN_LAYER_H_
#define UCHEN_LAYER_H_

#include <stddef.h>

#include "uchen/linear.h"
#include "uchen/model.h"
#include "uchen/nonlinear.h"

namespace uchen::layer {

template <typename L>
struct InputLayerTag {
  constexpr static bool IsInput = false;
};

template <typename T, size_t S>
struct InputLayerTag<InputLayer<T, S>> {
  constexpr static bool IsInput = true;
};

template <typename T>
class Layer {
 public:
  template <typename T2>
  constexpr auto operator|(Layer<T2> layer) const {
    return Layer<typename T2::template Wrapped<T>>();
  }

  auto operator()(const auto& input, auto* parameters) const {
    if constexpr (InputLayerTag<T>::IsInput) {
      return M::eval(input, parameters);
    } else {
      auto parent = Layer<typename M::Previous>()(input, parameters);
      return M::eval(parent, parameters);
    }
  }

  using M = T;
};

template <size_t N>
struct LinearLayer {
  template <typename T>
  using Wrapped = ::uchen::Linear<T, N>;
};

struct ReluLayer {
  template <typename T>
  using Wrapped = ::uchen::Relu<T>;
};

template <typename T, size_t N>
constexpr Layer<InputLayer<T, N>> TensorInput;
template <size_t N>
constexpr Layer<LinearLayer<N>> Linear;
constexpr Layer<ReluLayer> Relu;
}  // namespace uchen::layer

#endif  // UCHEN_LAYER_H_