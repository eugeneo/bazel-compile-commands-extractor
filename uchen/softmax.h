#ifndef UCHEN_SOFTMAX_H
#define UCHEN_SOFTMAX_H

#include <stddef.h>

#include <array>
#include <memory>
#include <valarray>

#include "absl/log/check.h"
#include "absl/log/log.h"

#include "uchen/layer_traits.h"
#include "uchen/linear.h"
#include "uchen/vector.h"

namespace uchen {

template <typename Category, size_t S>
  requires(S > 0)
class CategoricalResult {
 public:
  using category_t = Category;
  static constexpr size_t elements = S;

  CategoricalResult() = default;

  CategoricalResult(const std::array<Category, S>& categories,
                    Vector<double, S> weights)
      : categories_(categories), weights_(std::move(weights)) {
    size_t best_index = -1;
    double best_weight = std::numeric_limits<double>::lowest();
    for (size_t i = 0; i < S; ++i) {
      if (best_weight < weights_[i]) {
        best_weight = weights_[i];
        best_index = i;
      }
    }
    best_ = best_index;
  }

  bool operator==(const Category& c) const { return best_match() == c; }
  bool operator==(const CategoricalResult& c) const {
    return best_match() == c.best_match();
  }

  std::array<std::pair<Category, double>, S> MatchDetails() const {
    std::array<std::pair<Category, double>, S> details;
    for (size_t i = 0; i < S; ++i) {
      details[i] = {categories_[i], weights_[i]};
    }
    return details;
  }

  Category best_match() const {
    DCHECK_GE(best_, 0);
    return categories_[best_];
  }

  Vector<double, S> raw_weights() const { return weights_; }
  std::array<Category, S> categories() const { return categories_; }

  Vector<float, S> Softmax() const {
    // Double because the numbers can get big.
    std::array<double, S> exps;
    std::span span = weights_.data();
    double sum = 0;
    for (size_t i = 0; i < S; ++i) {
      exps[i] = std::exp(span[i]);
      sum += exps[i];
    }
    for (size_t i = 0; i < S; ++i) {
      exps[i] /= sum;
    }
    // Now the range is [0, 1], double is overkill. Typecast is fine, there will
    // be a limited number of categories.
    auto result = details::ArrayStore<float, S>::NewInstance();
    auto data = result->data();
    for (size_t i = 0; i < S; ++i) {
      data[i] = exps[i];
    }
    return Vector<float, S>(std::move(result));
  }

  template <std::equality_comparable_with<Category> C>
  size_t IndexOf(const C& category) const {
    for (size_t i = 0; i < categories_.size(); i++) {
      if (categories_[i] == category) {
        return i;
      }
    }
    DLOG(FATAL) << "Category " << category << " not found";
    return -1;
  }

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const CategoricalResult& category) {
    if constexpr (std::is_arithmetic_v<Category>) {
      absl::Format(&sink, "C(%d){", category.best_match());
    } else {
      absl::Format(&sink, "C(%v){", category.best_match());
    }
    Vector softmax = category.Softmax();
    for (size_t i = 0; i < S; ++i) {
      if constexpr (std::is_arithmetic_v<Category>) {
        absl::Format(&sink, "%d: %2.2f", category.categories_[i], softmax[i]);
      } else {
        absl::Format(&sink, "%v: %2.2f", category.categories_[i], softmax[i]);
      }
      if (i < S - 1) {
        absl::Format(&sink, ", ");
      }
    }
    absl::Format(&sink, " }");
  }

  friend void PrintTo(const CategoricalResult& result, std::ostream* os) {
    *os << absl::StrFormat("%v", result);
  }

 private:
  std::array<Category, S> categories_;
  Vector<double, S> weights_;
  size_t best_;
};

template <typename Category, size_t S>
CategoricalResult<Category, S> Emancipate(
    const CategoricalResult<Category, S>& result) {
  return CategoricalResult<Category, S>(result.categories(),
                                        result.raw_weights().Emancipate());
}

template <typename Category, typename V, size_t S>
  requires(S > 0)
class Categories {
 public:
  using input_t = Vector<V, S>;
  using output_t = CategoricalResult<Category, S>;
  constexpr static size_t parameter_count = 0;

  constexpr explicit Categories(const std::array<Category, S>& categories)
      : categories_(categories) {
    DCHECK_EQ(categories_.size(), S);
  }

  CategoricalResult<Category, S> operator()(const input_t& inputs) const {
    DCHECK_EQ(inputs.size(), S);
    auto store = std::make_unique<details::ArrayStore<double, S>>(0);
    for (size_t i = 0; i < S; ++i) {
      store->data()[i] = inputs[i];
    }
    return CategoricalResult<Category, S>(categories_,
                                          Vector<double, S>(std::move(store)));
  }

  constexpr std::span<const Category, S> categories() const {
    return categories_;
  }

 private:
  std::array<Category, S> categories_;
};

template <typename Cat, typename ET, size_t C>
struct LayerTraits<Categories<Cat, ET, C>, Vector<ET, C>>
    : public LayerTraitFields<CategoricalResult<Cat, C>> {};

template <typename Category, size_t S>
class SoftmaxLayerDesc {
 public:
  constexpr SoftmaxLayerDesc(const std::array<Category, S>& categories)
      : categories_(categories) {}

  template <typename Layer>
  constexpr Categories<Category, typename Layer::output_t::value_type, S> stack(
      const Layer& /* layer */) const {
    return Categories<Category, typename Layer::output_t::value_type, S>(
        categories_);
  }

 private:
  std::array<Category, S> categories_;
};

namespace layers {

template <typename Category, size_t S>
constexpr auto Categories(const std::array<Category, S>& categories) {
  return layers::Linear<S> |
         Layer<SoftmaxLayerDesc<Category, S>>(SoftmaxLayerDesc(categories));
}

}  // namespace layers
}  // namespace uchen

#endif  // UCHEN_SOFTMAX_H