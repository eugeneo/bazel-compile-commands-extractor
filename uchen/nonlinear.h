#ifndef UCHEN_NONLINEAR_H
#define UCHEN_NONLINEAR_H

#include <span>

#include "uchen/model.h"

namespace uchen {

template <Model M>
class Relu {
 public:
  using Input = typename M::Output;
  using Output = typename M::Output;
  using Element = typename M::Element;
  using Previous = M;
  static constexpr size_t ParameterCount = M::ParameterCount;

  template <typename Ps>
  static Output eval(Input input, Ps* parameters) {
    for (auto& n : input) {
      if (n < 0) {
        n = 0;
      }
    }
    return input;
  }
};

}  // namespace uchen

#endif  // UCHEN_NONLINEAR_H