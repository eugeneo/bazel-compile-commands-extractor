#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <array>
#include <concepts>
#include <initializer_list>
#include <limits>
#include <ostream>
#include <span>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/check.h"

#include "uchen/core.h"
#include "uchen/model.h"

namespace uchen {

template <size_t Inputs, size_t Outputs>
  requires(Inputs > 0 && Outputs > 0)
class LinearParameters {
 public:
  LinearParameters() : parameters_(0.f, (Inputs + 1) * Outputs) {}

  float weight(size_t output, size_t input) const {
    DCHECK_LT(output, Outputs);
    DCHECK_LE(input, Inputs);
    return parameters_[output * (Inputs + 1) + input];
  }

  float bias(size_t output) const {
    DCHECK_LT(output, Outputs);
    return weight(output, Inputs);
  }

  void SetParameterValues(std::valarray<float> parameters) {
    DCHECK_EQ(parameters.size(), (Inputs + 1) * Outputs);
    parameters_ = parameters;
  }

  std::valarray<float> values() const { return parameters_; }

 private:
  std::valarray<float> parameters_;
};

template <typename V, size_t Is, size_t Outputs>
  requires(Is > 0 && Outputs > 0)
class Linear {
 public:
  using input_t = Vector<V, Is>;
  using output_t = Vector<V, Outputs>;
  constexpr static size_t parameter_count = (Is + 1) * Outputs;

  Vector<V, Outputs> operator()(const Vector<V, Is>& inputs) const {
    Vector<V, Outputs> outputs;
    for (size_t output = 0; output < Outputs; ++output) {
      std::slice output_ind(output, 1, Outputs);
      outputs[output_ind] = parameters_.bias(output);
      for (size_t input = 0; input < Is; ++input) {
        std::slice input_ind(input, 1, Is);
        outputs[output_ind] +=
            inputs[input_ind] * parameters_.weight(output, input);
      }
    }
    return outputs;
  }

  void SetParameters(const std::valarray<float>& parameters) {
    parameters_.SetParameterValues(parameters);
  }

  std::valarray<float> GetParameters() const { return parameters_.values(); }

 private:
  LinearParameters<Is, Outputs> parameters_;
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
  CategoricalResult(std::initializer_list<std::pair<Category, V>> init) {
    size_t best_index = -1;
    V best_weight = std::numeric_limits<V>::lowest();
    size_t i = 0;
    for (auto pair : init) {
      Category c = pair.first;
      V w = pair.second;
      categories_[i] = c;
      weights_[i] = w;
      if (w > best_weight) {
        best_index = i;
        best_weight = w;
      }
      ++i;
    }
    best_ = best_index;
  }

  CategoricalResult(const std::array<Category, S>& categories,
                    const Vector<V, S>& weights)
      : categories_(categories), weights_(weights) {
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

  std::valarray<V> Softmax() const {
    std::valarray<float> exps = std::exp(weights_.array());
    return (exps / exps.sum());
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

 private:
  std::array<Category, S> categories_;
  Vector<V, S> weights_;
  size_t best_;
};

template <concepts::Arithmetic V, typename Category, size_t S>
std::ostream& operator<<(std::ostream& ostream,
                         const CategoricalResult<V, Category, S>& softmax) {
  ostream << "SoftMax{";
  bool first = true;
  for (const auto& [c, v] : softmax.MatchDetails()) {
    if (!first) {
      ostream << ", ";
    }
    ostream << c << ": " << v;
    first = false;
  }
  ostream << "}";
  return ostream;
}

template <concepts::Arithmetic V, typename Category, size_t S>
  requires(S > 0)
class Categories {
 public:
  using input_t = Vector<V, S>;
  using output_t = CategoricalResult<V, Category, S>;
  constexpr static size_t parameter_count = 0;

  explicit Categories(const std::array<Category, S>& categories)
      : categories_(categories) {
    DCHECK_EQ(categories_.size(), S);
  }

  CategoricalResult<V, Category, S> operator()(const input_t& inputs) const {
    DCHECK_EQ(inputs.size(), S);
    return CategoricalResult<V, Category, S>({categories_, inputs});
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

  explicit MappedModel(Model model) : model_(std::move(model)) {}

  output_t operator()(const input_t& inputs) const {
    output_t outputs;
    auto split_inputs = inputs.template split<Rs>();
    auto split_outputs = outputs.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      split_outputs[i] = model_(std::move(split_inputs[i]));
    }
    return outputs;
  }

  void SetParameters(const std::valarray<float>& parameters) {
    model_.SetParameters(parameters);
  }

  std::valarray<float> GetParameters() const { return model_.GetParameters(); }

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
  SoftmaxLayerDesc(const std::array<Category, S>& categories)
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
  return layers::Linear<S> | Layer<descriptors::SoftmaxLayerDesc<Category, S>>(
                                 descriptors::SoftmaxLayerDesc(categories));
}

}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_V2_H_
