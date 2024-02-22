#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <array>
#include <cmath>
#include <concepts>
#include <initializer_list>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/check.h"
#include "absl/strings/str_join.h"

#include "uchen/core.h"
#include "uchen/model.h"
#include "uchen/utils.h"

namespace uchen {

template <typename V, size_t Is, size_t Outputs>
  requires(Is > 0 && Outputs > 0)
class Linear {
 public:
  using input_t = Vector<V, Is>;
  using output_t = Vector<V, Outputs>;
  constexpr static size_t parameter_count = (Is + 1) * Outputs;

  Vector<V, Outputs> operator()(
      const Vector<V, Is>& inputs,
      const Parameters<parameter_count>& parameters) const {
    Vector<V, Outputs> outputs;
    for (size_t output = 0; output < Outputs; ++output) {
      outputs[output] =
          parameters[output * (Is + 1) + Is] +
          internal::MultiplyWithFloat16Fix(
              parameters[std::slice(output * (Is + 1), Is, 1)], inputs.array())
              .sum();
    }
    return outputs;
  }
};

template <typename V>
struct PassthroughLayer {
  using input_t = V;
  using output_t = V;
  constexpr static size_t parameter_count = 0;

  V operator()(const V& inputs) const { return inputs; }
};

template <typename V, size_t S>
struct Relu {
  using input_t = Vector<V, S>;
  using output_t = input_t;
  constexpr static size_t parameter_count = 0;

  output_t operator()(const input_t& inputs) const {
    return inputs.apply([](V x) { return x > 0 ? x : 0; });
  }
};

template <concepts::Arithmetic V, typename Category, size_t S>
  requires(S > 0)
class CategoricalResult {
 public:
  using category_t = Category;

  CategoricalResult() = default;

  CategoricalResult(const std::array<Category, S>& categories,
                    const Vector<V, S>& weights)
      : categories_(categories), weights_(Fix(weights)) {
    size_t best_index = -1;
    V best_weight = std::numeric_limits<V>::lowest();
    for (size_t i = 0; i < S; ++i) {
      if (best_weight < weights_[i]) {
        best_weight = weights[i];
        best_index = i;
      }
    }
    best_ = best_index;
  }

  bool operator==(const Category& c) const { return best_match() == c; }
  bool operator==(const CategoricalResult& c) const {
    return best_match() == c.best_match();
  }

  std::array<std::pair<Category, V>, S> MatchDetails() const {
    std::array<std::pair<Category, V>, S> details;
    for (size_t i = 0; i < S; ++i) {
      details[i] = {categories_[i], weights_[i]};
    }
    return details;
  }

  Category best_match() const {
    DCHECK_GE(best_, 0);
    return categories_[best_];
  }

  Vector<V, S> raw_weights() const { return weights_; }

  std::valarray<float> Softmax() const {
    // Double because the numbers can get big.
    std::valarray<double> exps(S);
    for (size_t i = 0; i < S; ++i) {
      exps[i] = std::exp(static_cast<double>(weights_[i]));
    }
    std::valarray<double> double_result = exps / exps.sum();
    // Now the range is [0, 1], double is overkill. Typecast is fine, there will
    // be a limited number of categories.
    std::valarray<float> result(S);
    for (size_t i = 0; i < S; ++i) {
      result[i] = double_result[i];
    }
    return result;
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
    absl::Format(&sink, "C(%v){", category.best_match());
    std::valarray softmax = category.Softmax();
    for (size_t i = 0; i < S; ++i) {
      absl::Format(&sink, "%v: %2.2f", category.categories_[i], softmax[i]);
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
  static Vector<V, S> Fix(Vector<V, S> vec) {
    return vec.apply([](const V a) {
      return std::isnan(a) ? std::numeric_limits<V>::max() : a;
    });
  }

  std::array<Category, S> categories_;
  Vector<V, S> weights_;
  size_t best_;
};

template <concepts::Arithmetic V, typename Category, size_t S>
  requires(S > 0)
class Categories {
 public:
  using input_t = Vector<V, S>;
  using output_t = CategoricalResult<V, Category, S>;
  constexpr static size_t parameter_count = 0;

  constexpr explicit Categories(const std::array<Category, S>& categories)
      : categories_(categories) {
    DCHECK_EQ(categories_.size(), S);
  }

  CategoricalResult<V, Category, S> operator()(const input_t& inputs) const {
    DCHECK_EQ(inputs.size(), S);
    return CategoricalResult<V, Category, S>({categories_, inputs});
  }

  constexpr std::span<const Category, S> categories() const {
    return categories_;
  }

 private:
  std::array<Category, S> categories_;
};

template <typename V, size_t Elements>
struct InputLayer {
  using input_t = std::valarray<V>;
  using output_t = Vector<V, Elements>;
  constexpr static size_t parameter_count = 0;

  constexpr InputLayer() {}

  output_t operator()(const input_t& inputs) const {
    return Vector<V, Elements>(inputs);
  }
};

template <size_t Rs, typename Model>
class MappedModel {
 public:
  using input_t = typename Model::input_t::template repeated_t<Rs>;
  using output_t = typename Model::output_t::template repeated_t<Rs>;
  using model_t = Model;
  constexpr static size_t parameter_count = Model::all_parameters_count();

  explicit constexpr MappedModel(Model model) : model_(std::move(model)) {}

  output_t operator()(const input_t& inputs,
                      const Parameters<parameter_count>& parameters) const {
    output_t outputs;
    auto split_inputs = inputs.template split<Rs>();
    auto split_outputs = outputs.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      split_outputs[i] =
          model_(std::move(split_inputs[i]), {&model_, parameters.array()});
    }
    return outputs;
  }

  const Model& model() const { return model_; }

 private:
  Model model_;
};

namespace layers {

template <typename V>
constexpr Model<PassthroughLayer<V>> Passthrough;

namespace descriptors {

template <size_t C, typename... Ds>
class MappedLayerDesc {
 public:
  constexpr explicit MappedLayerDesc(const Layer<Ds...>& model)
      : model_(model) {}

  template <typename IL>
  constexpr auto stack(const IL& il) const {
    auto nested =
        Passthrough<typename IL::output_t::template split_t<C>> | model_;
    return MappedModel<C, decltype(nested)>(std::move(nested));
  }

 private:
  Layer<Ds...> model_;
};

template <size_t Outputs>
struct LinearLayerDesc {
  template <concepts::InputLayer IL>
  constexpr auto stack(const IL& /* il */) const {
    return Linear<typename IL::output_t::value_type, LayerTraits<IL>::outputs,
                  Outputs>();
  }
};

struct ReluLayerDesc {
  template <concepts::InputLayer IL>
  constexpr auto stack(const IL& /* il */) const {
    return Relu<typename IL::output_t::value_type, LayerTraits<IL>::outputs>();
  }
};

template <typename Category, size_t S>
class SoftmaxLayerDesc {
 public:
  constexpr SoftmaxLayerDesc(const std::array<Category, S>& categories)
      : categories_(categories) {}

  template <typename Layer>
  constexpr Categories<typename Layer::output_t::value_type, Category, S> stack(
      const Layer& /* layer */) const {
    return Categories<typename Layer::output_t::value_type, Category, S>(
        categories_);
  }

 private:
  std::array<Category, S> categories_;
};

}  // namespace descriptors

// Not sure these need to be exposed.
namespace internal {

struct ClampLayerDesc {
  template <concepts::InputLayer IL>
  constexpr auto stack(const IL& /* il */) const {
    return ClampLayer<typename IL::output_t::value_type,
                      LayerTraits<IL>::outputs>();
  }

  template <typename V, size_t S>
  class ClampLayer {
   public:
    using input_t = Vector<V, S>;
    using output_t = Vector<double, S>;
    constexpr static size_t parameter_count = 0;

    output_t operator()(const input_t& inputs) const {
      output_t result;
      const float div = mult(inputs);
      for (size_t i = 0; i < S; ++i) {
        result[i] = static_cast<double>(inputs[i]) / div;
      }
      return result;
    }

    float mult(const input_t& inputs) const {
      static const float upper_bound =
          std::log(std::numeric_limits<double>::max() / S);
      return std::max(inputs.array().max() / upper_bound, 1.f);
    }
  };
};

constexpr Layer<ClampLayerDesc> ClampLayer;

}  // namespace internal

template <size_t C, typename... Ds>
constexpr Layer<descriptors::MappedLayerDesc<C, Ds...>> Mapped(
    Layer<Ds...> model) {
  return Layer<descriptors::MappedLayerDesc<C, Ds...>>(
      descriptors::MappedLayerDesc<C, Ds...>(model));
}

template <typename V, size_t Elements>
constexpr Model SimpleInput{std::make_tuple(InputLayer<V, Elements>())};

template <size_t Outputs>
constexpr Layer<descriptors::LinearLayerDesc<Outputs>> Linear;

constexpr Layer<descriptors::ReluLayerDesc> Relu;

template <typename Category, size_t S>
constexpr auto Categories(const std::array<Category, S>& categories) {
  return layers::Linear<S> | internal::ClampLayer |
         Layer<descriptors::SoftmaxLayerDesc<Category, S>>(
             descriptors::SoftmaxLayerDesc(categories));
}

}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_V2_H_
