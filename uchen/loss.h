#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <concepts>
#include <valarray>

#include "uchen/model.h"

namespace uchen {

template <concepts::Arithmetic T>
struct SquaredLoss {
  static T apply(const std::valarray<T>& y, const std::valarray<T>& y_hat) {
    return pow(y - y_hat, 2).sum() / y.size();
  }

  static std::valarray<T> gradient(const std::valarray<T>& y,
                                   const std::valarray<T>& y_hat) {
    return (y_hat - y) * 2 / y.size();
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H