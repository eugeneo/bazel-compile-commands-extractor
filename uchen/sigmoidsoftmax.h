#ifndef UCHEN_SOFTMAX_H
#define UCHEN_SOFTMAX_H

#include <array>
#include <concepts>
#include <cstddef>
#include <valarray>

#include "gtest/gtest.h"
#include "uchen/core.h"
#include "uchen/linear.h"
#include "uchen/model.h"

namespace uchen {

template <concepts::Arithmetic V, size_t S>
struct Sigmoid {
  using input_t = V;
  using output_t = V;
  constexpr static size_t outputs = S;
  constexpr static size_t parameter_count = 0;

  static std::valarray<V> Fn(const std::valarray<V>& input,
                             const std::valarray<float>& /* parameters */) {
    return 1 / (1 + std::exp(-input));
  }
};

template <concepts::Arithmetic V, typename Category, size_t S>
  requires(S > 0)
class SoftmaxResult {
 public:
  SoftmaxResult(const Vector<V, S>& results,
                const std::array<Category, S>& categories) {
    for (size_t i = 0; i < S; i++) {
      result_.emplace_back(categories[i], results[i]);
    }
    std::sort(
        result_.begin(), result_.end(),
        [](const std::pair<Category, V>& a, const std::pair<Category, V>& b) {
          return std::less()(b.second, a.second);
        });
  }

  bool operator==(const Category& c) const { return best_match() == c; }

  std::vector<std::pair<Category, V>> details() const { return result_; }

  Category best_match() const { return result_.front().first; }

 private:
  std::vector<std::pair<Category, V>> result_;
};

template <concepts::Arithmetic V, typename Category, size_t S>
std::ostream& operator<<(std::ostream& ostream,
                         const SoftmaxResult<V, Category, S>& softmax) {
  ostream << "SoftMax{";
  bool first = true;
  for (const auto& [c, v] : softmax.details()) {
    if (!first) {
      ostream << ", ";
    }
    ostream << c << ": " << v;
    first = false;
  }
  ostream << "}";
  return ostream;
}

template <concepts::Arithmetic V, size_t Inputs, size_t S, typename Category>
  requires(Inputs > 0 && S > 0)
class Softmax {
 public:
  using Linear = Linear<V, Inputs, S>;
  using input_t = typename Linear::input_t;
  using output_t = SoftmaxResult<V, Category, S>;
  constexpr static size_t parameter_count = Linear::parameter_count;

  explicit Softmax(const std::array<Category, S>& categories)
      : categories_(categories) {}

  SoftmaxResult<V, Category, S> operator()(input_t&& inputs) const {
    std::valarray exps =
        std::exp(linear_layer_(std::forward<input_t>(inputs)).array());
    return {Vector<V, S>(exps / exps.sum()), categories_};
  }

  void SetParameters(const std::valarray<float>& parameters) {
    linear_layer_.SetParameters(parameters);
  }

  std::valarray<float> GetParameters() const {
    return linear_layer_.GetParameters();
  }

 private:
  Linear linear_layer_;
  std::array<Category, S> categories_;
};

namespace layers {
template <typename Category, size_t S>
class SoftmaxLayerDesc {
 public:
  SoftmaxLayerDesc(const std::array<Category, S>& categories)
      : categories_(categories) {}

  template <typename Layer>
  constexpr Softmax<typename Layer::output_t::value_type,
                    Layer::output_t::elements, S, Category>
  stack(const Layer& /* layer */) const {
    return Softmax<typename Layer::output_t::value_type,
                   Layer::output_t::elements, S, Category>(categories_);
  }

 private:
  std::array<Category, S> categories_;
};

template <typename Category, size_t S>
constexpr Layer<SoftmaxLayerDesc<Category, S>> Softmax(
    const std::array<Category, S>& categories) {
  return Layer<SoftmaxLayerDesc<Category, S>>(SoftmaxLayerDesc(categories));
}
}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_SOFTMAX_H