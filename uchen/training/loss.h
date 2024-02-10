#ifndef UCHEN_LOSS_H
#define UCHEN_LOSS_H

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#include <valarray>

#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/utils.h"

namespace uchen {

struct SquaredLoss {
  template <typename T, size_t C>
  float operator()(const Vector<T, C>& y, const Vector<T, C>& y_hat) const {
    auto diff = y.array() - y_hat.array();
    // std::pow is not defined for _Float16. This is fine.
    return (diff * diff).sum() / y.size();
  }

  template <typename T, size_t C>
  std::valarray<float> gradient(const Vector<T, C>& y,
                                const Vector<T, C>& y_hat) const {
    auto result = (y_hat.array() - y.array()) * 2.f / C;
    // _Float16...
    if constexpr (!std::is_arithmetic_v<T>) {
      std::valarray<float> output(0.f, C);
      for (size_t i = 0; i < C; ++i) {
        output[i] = result[i];
      }
      return output;
    } else {
      return result;
    }
  }
};

struct CrossEntropy {
  template <typename V, typename Cat, size_t S,
            std::equality_comparable_with<Cat> Arg>
  float operator()(const CategoricalResult<V, Cat, S>& y, const Arg& y_hat) {
    size_t i = -1;
    // SSE instructions for vector multiplication are cool, but brute force here
    // is more efficient.
    for (const auto& [category, weight] : y.MatchDetails()) {
      ++i;
      if (category == y_hat) {
        V v = y.Softmax()[i];
        // Weight should never be zero. But is there truly anyone we can trust
        // in this world?
        return -std::log(v == 0 ? std::numeric_limits<V>::min() : v);
      }
    }
    DLOG(FATAL) << "No matching category in softmax result " << y;
    return 0.f;
  }

  template <typename V, typename Cat, size_t S,
            std::equality_comparable_with<Cat> Arg>
  std::valarray<float> gradient(const CategoricalResult<V, Cat, S>& y,
                                const Arg& y_hat) {
    // std::valarray<float> result(S);
    // size_t i = 0;
    // auto softmax = Softmax(y);
    // for (const auto& [category, weight] : y.MatchDetails()) {
    //   result[i++] = weight - (category == y_hat ? 1.f : 0);
    // }
    std::valarray<V> one_hot(V{0}, S);
    one_hot[y.IndexOf(y_hat)] = 1;
    return y.Softmax() - one_hot;
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H