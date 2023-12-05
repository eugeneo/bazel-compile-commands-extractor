#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <concepts>
#include <valarray>

#include "absl/log/log.h"

#include "uchen/model.h"

namespace uchen {

// std::string ToString(const std::valarray<float>& v) {
//   std::string s;
//   for (auto& p : v) {
//     if (!s.empty()) {
//       s += ", ";
//     }
//     s += std::to_string(p);
//   }
//   return s;
// }

template <concepts::Arithmetic T>
struct SquaredLoss {
  float operator()(const std::valarray<T>& y, const std::valarray<T>& y_hat) {
    return pow(y - y_hat, 2).sum() / y.size();
  }

  std::valarray<T> gradient(const std::valarray<T>& y,
                            const std::valarray<T>& y_hat) {
    return (y_hat - y) * 2.f / y.size();
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H