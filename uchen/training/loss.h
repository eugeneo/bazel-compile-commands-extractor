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

#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/softmax.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen {

template <typename T, size_t C>
struct SquaredLoss {
  using target_t = Vector<T, C>;

  float operator()(const Vector<T, C>& y, const Vector<T, C>& y_hat) const {
    auto* __restrict ita = y.data();
    auto* __restrict itt = y_hat.data();
    double sum = 0;
    for (size_t i = 0; i < C; ++i) {
      double v = *ita++ - *itt++;
      sum += v * v;
    }
    return sum / C;
  }

  std::valarray<float> gradient(const Vector<T, C>& y,
                                const Vector<T, C>& y_hat) const {
    auto* __restrict ita = y.data();
    auto* __restrict itt = y_hat.data();
    std::valarray<float> result(C);
    for (size_t i = 0; i < C; ++i) {
      result[i] = 2 * (*ita++ - *itt++);
    }
    return result;
  }
};

template <typename C>
struct CrossEntropy {
  using target_t = C;

  template <size_t S>
  float operator()(const CategoricalResult<C, S>& y, const C& y_hat) const {
    size_t i = -1;
    // SSE instructions for vector multiplication are cool, but brute force here
    // is more efficient.
    for (const auto& [category, weight] : y.MatchDetails()) {
      ++i;
      if (category == y_hat) {
        double v = y.Softmax()[i];
        // Weight should never be zero. But is there truly anyone we can trust
        // in this world?
        return -std::log(v == 0 ? std::numeric_limits<float>::min() : v);
      }
    }
    DLOG(FATAL) << "No matching category in softmax result " << y;
    return 0.f;
  }

  template <typename Cat, size_t S>
  std::valarray<float> gradient(const CategoricalResult<Cat, S>& y,
                                const C& y_hat) {
    std::valarray<float> one_hot(0.f, S);
    one_hot[y.IndexOf(y_hat)] = 1;
    return y.Softmax() - one_hot;
  }
};

}  // namespace uchen

#endif  // UCHEN_LOSS_H