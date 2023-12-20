#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <valarray>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/utils.h"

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

struct CrossEntropy {
  template <concepts::Arithmetic V, typename Cat, size_t S,
            std::equality_comparable_with<Cat> Arg>
  float operator()(const SoftmaxResult<V, Cat, S>& y, const Arg& y_hat) {
    // SSE instructions for vector multiplication are cool, but brute force here
    // is more efficient.
    for (const auto& [category, weight] : y.MatchDetails()) {
      if (category == y_hat) {
        // Weight should never be zero. But is there truly anyone we can trust
        // in this world?
        return -std::log(weight == 0 ? std::numeric_limits<V>::min() : weight);
      }
    }
    DLOG(FATAL) << "No matching category in softmax result " << y;
  }

  template <concepts::Arithmetic V, typename Cat, size_t S,
            std::equality_comparable_with<Cat> Arg>
  std::valarray<float> gradient(const SoftmaxResult<V, Cat, S>& y,
                                const Arg& y_hat) {
    std::valarray<float> result{0, S};
    size_t i = 0;
    for (const auto& [category, weight] : y.MatchDetails()) {
      result[i++] = (category == y_hat ? 1 : 0) - (1 / weight);
    }
    return result;
    // return (y_hat.array() - y.array()) /
    //        NonZero(y_hat.array() * (1 - y_hat.array()));
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H