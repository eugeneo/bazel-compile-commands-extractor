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

#include "uchen/layer_traits.h"
#include "uchen/memory.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen {

// This should not exist!
template <typename V>
struct InputLayer {
  using input_t = V;
  using output_t = V;

  V operator()(const V& inputs) const { return inputs; }
};

template <typename V>
struct LayerTraits<InputLayer<V>, V> : public LayerTraitFields<V> {};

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

  output_t operator()(const input_t& inputs,
                      memory::LayerContext<ContextForVector<output_t>>*
                          context = nullptr) const {
    auto store = NewVectorStore(context);
    std::span<typename V::value_type, V::elements> span = store->get()->data;
    typename input_t::value_type* __restrict it = span.data();
    Op op;
    for (size_t i = 0; i < V::elements; ++i) {
      it[i] = op(inputs[i]);
    }
    return output_t(span, std::move(store));
  }
};

template <typename V, typename Op>
struct LayerTraits<ElementWise<V, Op>, V> : public VectorOutputLayer<V> {};

template <size_t Rs, typename Model>
class MappedModel {
 public:
  using input_t = typename Model::input_t::template repeated_t<Rs>;
  using output_t = typename Model::output_t::template repeated_t<Rs>;
  using model_t = Model;
  constexpr static size_t parameter_count = Model::all_parameters_count();

  explicit constexpr MappedModel(Model model) : model_(std::move(model)) {}

  output_t operator()(
      const input_t& inputs, const Parameters<parameter_count>& parameters,
      memory::LayerContext<ContextForVector<output_t>>* context) const {
    auto store = NewVectorStore(context);
    auto* __restrict it = store->get()->data.data();
    auto split_inputs = inputs.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      for (const auto& v : model_(split_inputs[i], {&model_, parameters})) {
        *it++ = v;
      }
    }
    return output_t(store->get()->data, std::move(store));
  }

  const Model& model() const { return model_; }

 private:
  Model model_;
};

template <size_t Rs, typename M>
struct LayerTraits<MappedModel<Rs, M>,
                   typename M::input_t::template repeated_t<Rs>>
    : public VectorOutputLayer<typename M::output_t::template repeated_t<Rs>,
                               M::all_parameters_count()> {};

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

template <typename Op>
struct ElementWiseDesc {
  template <typename Model>
  constexpr auto stack(const Model& /* il */) const {
    return ElementWise<typename Model::output_t, Op>();
  }
};

}  // namespace descriptors

template <typename V>
inline constexpr Model<InputLayer<V>> Input;

inline constexpr Layer<descriptors::ElementWiseDesc<Relu>> Relu;
inline constexpr Layer<descriptors::ElementWiseDesc<Sigmoid>> Sigmoid;

template <size_t C, typename... Ds>
constexpr Layer<descriptors::MappedLayerDesc<C, Ds...>> Mapped(
    Layer<Ds...> model) {
  return Layer<descriptors::MappedLayerDesc<C, Ds...>>(
      descriptors::MappedLayerDesc<C, Ds...>(model));
}

}  // namespace layers
}  // namespace uchen

#endif  // UCHEN_V2_H_
