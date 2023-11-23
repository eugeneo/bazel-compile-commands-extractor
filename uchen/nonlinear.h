#ifndef UCHEN_NONLINEAR_H
#define UCHEN_NONLINEAR_H

#include <span>

#include "uchen/model.h"

namespace uchen {

template <typename V, Model<V> M>
class Relu {
 public:
  using Input = typename M::Input;
  using Output = typename M::Output;
  static constexpr size_t ParameterCount = M::ParameterCount;

  template <typename P>
  static Output eval(const Input& input, std::span<P> parameters) {
    Output result = M::eval(input, parameters);
    for (auto& n : result) {
      if (n < 0) {
        n = 0;
      }
    }
    return result;
  }
};

}  // namespace uchen

#endif  // UCHEN_NONLINEAR_H