#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <concepts>

#include "uchen/model.h"

namespace uchen {

struct SquaredLoss {
  template <Arithmetic T>
  static T apply(T y, T y_hat) {
    return (y - y_hat) * (y - y_hat);
  }

  template <Arithmetic T>
  static auto gradient(T y, T y_hat) {
    return y_hat - y;
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H