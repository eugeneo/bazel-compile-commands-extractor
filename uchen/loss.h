#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <concepts>
#include <cstddef>
#include <valarray>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/model.h"

namespace uchen {

template <concepts::Arithmetic T>
struct SquaredLoss {
  template <concepts::Arithmetic T1, size_t C>
  float operator()(const Vector<T1, C>& y, const Vector<T1, C>& y_hat) {
    return pow(y.array() - y_hat.array(), 2).sum() / y.size();
  }

  template <concepts::Arithmetic T1, size_t C>
  std::valarray<T1> gradient(const Vector<T1, C>& y,
                             const Vector<T1, C>& y_hat) {
    return (y_hat.array() - y.array()) * 2.f / C;
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H