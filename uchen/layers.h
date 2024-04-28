#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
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

#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen {

template <typename V>
struct InputLayer {
  using input_t = V;
  using output_t = V;
  constexpr static size_t parameter_count = 0;

  V operator()(const V& inputs) const { return inputs; }
};

template <typename V, size_t HiddenState>
using WithHiddenState = std::pair<V, Vector<float, HiddenState>>;

struct Relu {
  auto operator()(auto x) { return x > 0 ? x : 0; }
};

struct Sigmoid {
  auto operator()(auto x) { return 1 / (1 + std::exp(-x)); }
};

template <typename V, typename Op>
struct ElementWise {
  using input_t = V;
  using output_t = input_t;
  constexpr static size_t parameter_count = 0;

  output_t operator()(const input_t& inputs) const {
    auto store = inputs.store()->NewStore(input_t::elements);
    typename input_t::value_type* __restrict it = store->data();
    Op op;
    for (size_t i = 0; i < V::elements; ++i) {
      it[i] = op(inputs[i]);
    }
    return output_t(std::move(store));
  }
};

template <typename Input, size_t Outputs>
  requires(Outputs > 0)
struct Linear {
  using input_t = Input;
  using output_t = Vector<typename Input::value_type, Outputs>;

  output_t operator()(
      const input_t& inputs,
      const Parameters<(Input::elements + 1) * Outputs>& parameters) const {
    auto store = inputs.store()->NewStore(Outputs);
    Mul<input_t::elements>(inputs.data(), parameters.data(), store->data());
    return output_t(std::move(store));
  }

 private:
  template <size_t Is>
  void Mul(const typename input_t::value_type* __restrict inputs,
           const float* __restrict p,
           typename input_t::value_type* __restrict outputs) const {
    for (size_t i = 0; i < Outputs; ++i) {
      outputs[i] = (*p++);
    }
    for (size_t i = 0; i < Is; ++i) {
      for (size_t j = 0; j < Outputs; ++j) {
        outputs[j] += (*p++) * inputs[i];
      }
    }
  }
};

// Not sure these need to be exposed.
namespace internal {

template <typename T>
struct result_type {
  using type = typename T::value_type;
};

template <typename Stream>
using result_t = typename result_type<Stream>::type;

template <typename I, typename M, size_t HiddenState,
          typename NonLinearity = ElementWise<
              Vector<typename result_t<I>::value_type, HiddenState>, Relu>>
class RnnLayer {
 public:
  using input_t = I;
  using output_t = typename M::output_t;
  static constexpr size_t parameter_count =
      M::all_parameters_count() +
      Model<Linear<typename M::output_t, HiddenState>,
            NonLinearity>::all_parameters_count();

  constexpr RnnLayer(const M& model) : model_(model) {}

  output_t operator()(const input_t& input,
                      const Parameters<parameter_count>& parameters) const {
    Vector<typename M::input_t::value_type, HiddenState> state(0);
    output_t result(0);
    constexpr size_t par_count = M::all_parameters_count();
    bool first = true;
    ModelParameters mm_params(&model_,
                              parameters.template starting<0, par_count>());
    ModelParameters hh_params(&hh_model_,
                              parameters.template starting<par_count>());
    for (const auto& token : input) {
      if (!first) {
        state = hh_model_(std::move(result), hh_params);
      }
      first = false;
      result = model_(token.Join(state), mm_params);
    }
    return result;
  }

  const M* model() const { return &model_; }
  const auto* hh_model() const { return &hh_model_; }

 private:
  const M model_;
  Model<Linear<output_t, HiddenState>, NonLinearity> hh_model_;
};
}  // namespace internal

template <typename Category, size_t S>
  requires(S > 0)
class CategoricalResult {
 public:
  using category_t = Category;

  CategoricalResult() = default;

  CategoricalResult(const std::array<Category, S>& categories,
                    const Vector<double, S>& weights)
      : categories_(categories), weights_(weights) {
    size_t best_index = -1;
    double best_weight = std::numeric_limits<double>::lowest();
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

  std::valarray<float> Softmax() const {
    // Double because the numbers can get big.
    std::valarray<double> exps =
        std::exp(std::valarray(weights_.data(), weights_.size()));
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
    if constexpr (std::is_arithmetic_v<Category>) {
      absl::Format(&sink, "C(%d){", category.best_match());
    } else {
      absl::Format(&sink, "C(%v){", category.best_match());
    }
    std::valarray softmax = category.Softmax();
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
    std::valarray<double> v(0.0, S);
    for (size_t i = 0; i < S; ++i) {
      v[i] = inputs[i];
    }
    return CategoricalResult<Category, S>(categories_, Vector<double, S>(v));
  }

  constexpr std::span<const Category, S> categories() const {
    return categories_;
  }

 private:
  std::array<Category, S> categories_;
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
    auto store = inputs.store()->NewStore(output_t::elements);
    auto* __restrict it = store->data();
    auto split_inputs = inputs.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      for (const auto& v : model_(split_inputs[i], {&model_, parameters})) {
        *it++ = v;
      }
    }
    return output_t(std::move(store));
  }

  const Model& model() const { return model_; }

 private:
  Model model_;
};

namespace layers {

namespace descriptors {

template <size_t C, typename... Ds>
class MappedLayerDesc {
 public:
  constexpr explicit MappedLayerDesc(const Layer<Ds...>& model)
      : model_(model) {}

  template <typename IL>
  constexpr auto stack(const IL& il) const {
    auto nested =
        Model<InputLayer<typename IL::output_t::template split_t<C>>>() |
        model_;
    return MappedModel<C, decltype(nested)>(std::move(nested));
  }

 private:
  Layer<Ds...> model_;
};

template <size_t Outputs>
struct LinearLayerDesc {
  template <typename Model>
  constexpr auto stack(const Model& /* il */) const {
    return Linear<typename Model::output_t, Outputs>();
  }
};

template <typename Op>
struct ElementWiseDesc {
  template <typename Model>
  constexpr auto stack(const Model& /* il */) const {
    return ElementWise<typename Model::output_t, Op>();
  }
};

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

}  // namespace descriptors

template <typename V>
inline constexpr Model<InputLayer<V>> Input;

template <size_t Outputs>
inline constexpr Layer<descriptors::LinearLayerDesc<Outputs>> Linear;

inline constexpr Layer<descriptors::ElementWiseDesc<Relu>> Relu;
inline constexpr Layer<descriptors::ElementWiseDesc<Sigmoid>> Sigmoid;

template <size_t C, typename... Ds>
constexpr Layer<descriptors::MappedLayerDesc<C, Ds...>> Mapped(
    Layer<Ds...> model) {
  return Layer<descriptors::MappedLayerDesc<C, Ds...>>(
      descriptors::MappedLayerDesc<C, Ds...>(model));
}

template <typename Category, size_t S>
constexpr auto Categories(const std::array<Category, S>& categories) {
  return layers::Linear<S> | Layer<descriptors::SoftmaxLayerDesc<Category, S>>(
                                 descriptors::SoftmaxLayerDesc(categories));
}

template <typename In, size_t HiddenState>
constexpr auto Rnn(const auto& nested) {
  using I = typename internal::result_t<In>::template resize<HiddenState>;
  auto m = Input<I> | nested;
  return Model<internal::RnnLayer<In, decltype(m), HiddenState>>(
      internal::RnnLayer<In, decltype(m), HiddenState>(m));
}

}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_V2_H_
