#ifndef UCHEN_V2_H_
#define UCHEN_V2_H_

#include <stddef.h>

#include <array>
#include <initializer_list>
#include <limits>
#include <ostream>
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

template <concepts::Arithmetic V, size_t Is, size_t Outputs>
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

template <concepts::Arithmetic V, size_t S>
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
class SoftmaxResult {
 public:
  SoftmaxResult(const Vector<V, S>& results,
                const std::array<Category, S>& categories)
      : categories_(categories), weights_(results) {}

  bool operator==(const Category& c) const { return best_match() == c; }

  std::vector<std::pair<Category, V>> MatchDetails() const {
    std::vector<std::pair<Category, V>> result;
    for (size_t i = 0; i < S; i++) {
      result.emplace_back(categories_[i], weights_[i]);
    }
    return result;
  }

  Category best_match() const {
    size_t max_ind = -1;
    V max = std::numeric_limits<V>::min();
    // Brute force. How many categories might there be?
    for (size_t i = 0; i < weights_.size(); i++) {
      if (weights_[i] > max) {
        max = weights_[i];
        max_ind = i;
      }
    }
    return categories_[max_ind];
  }

  Vector<V, S> raw_weights() const { return weights_; }

 private:
  std::array<Category, S> categories_;
  Vector<V, S> weights_;
};

template <concepts::Arithmetic V, typename Category, size_t S>
std::ostream& operator<<(std::ostream& ostream,
                         const SoftmaxResult<V, Category, S>& softmax) {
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

template <concepts::Arithmetic V, size_t S, typename Category>
  requires(S > 0)
class Softmax {
 public:
  using input_t = Vector<V, S>;
  using output_t = SoftmaxResult<V, Category, S>;
  constexpr static size_t parameter_count = 0;

  template <typename... Cs>
    requires(sizeof...(Cs) == S)
  Softmax(const Cs&... c) : Softmax(std::array<Category, S>{c...}) {}

  explicit Softmax(const std::array<Category, S>& categories)
      : categories_(categories) {
    DCHECK_EQ(categories_.size(), S);
  }

  SoftmaxResult<V, Category, S> operator()(const input_t& inputs) const {
    DCHECK_EQ(inputs.size(), S);
    std::valarray exps = std::exp(inputs.array());
    return {Vector<V, S>(exps / exps.sum()), categories_};
  }

 private:
  std::array<Category, S> categories_;
};

template <concepts::Arithmetic V, size_t Elements>
struct InputLayer {
  using input_t = std::valarray<V>;
  using output_t = Vector<V, Elements>;
  constexpr static size_t parameter_count = 0;

  constexpr InputLayer() {}

  output_t operator()(const input_t& inputs) const {
    return Vector<V, Elements>(inputs);
  }
};

namespace layers {

namespace descriptors {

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
  constexpr Softmax<typename Layer::output_t::value_type, S, Category> stack(
      const Layer& /* layer */) const {
    return Softmax<typename Layer::output_t::value_type, S, Category>(
        categories_);
  }

 private:
  std::array<Category, S> categories_;
};

}  // namespace descriptors

template <concepts::Arithmetic V, size_t Elements>
constexpr Model SimpleInput{std::make_tuple(InputLayer<V, Elements>())};

template <size_t Outputs>
constexpr Layer<descriptors::LinearLayerDesc<Outputs>> Linear;

constexpr Layer<descriptors::ReluLayerDesc> Relu;

template <typename Category, size_t S>
constexpr auto Softmax(const std::array<Category, S>& categories) {
  return layers::Linear<S> | Layer<descriptors::SoftmaxLayerDesc<Category, S>>(
                                 descriptors::SoftmaxLayerDesc(categories));
}

}  // namespace layers

}  // namespace uchen

#endif  // UCHEN_V2_H_
