#ifndef UCHEN_RNN_H
#define UCHEN_RNN_H

#include <stddef.h>

#include <iterator>
#include <type_traits>

#include "uchen/layer_traits.h"
#include "uchen/layers.h"
#include "uchen/linear.h"
#include "uchen/memory.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/vector.h"

namespace uchen {

// Not sure these need to be exposed.
namespace internal {

template <typename T>
struct result_type {
  using type = typename T::value_type;
};

template <typename Stream>
using result_t = typename result_type<Stream>::type;

template <typename I, typename M, size_t HiddenState, typename NonLinearity>
constexpr size_t RnnParameters() {
  return M::all_parameters_count() +
         Model<Linear<typename M::output_t, HiddenState>,
               NonLinearity>::all_parameters_count();
}

}  // namespace internal

template <
    typename I, typename M, size_t HiddenState,
    typename NonLinearity = ElementWise<
        Vector<typename internal::result_t<I>::value_type, HiddenState>, Relu>>
class RnnLayer {
 public:
  using input_t = I;
  using output_t = typename M::output_t;
  static constexpr size_t parameter_count =
      internal::RnnParameters<I, M, HiddenState, NonLinearity>();
  template <typename In>
  using VectorWithHiddenState =
      Vector<typename M::output_t::value_type,
             HiddenState + std::remove_reference_t<
                               decltype(*std::declval<I>().begin())>::elements>;

  constexpr RnnLayer(const M& model) : model_(model) {}

  output_t operator()(
      const input_t& input, const Parameters<parameter_count>& parameters,
      memory::LayerContext<ContextForVector<VectorWithHiddenState<I>>>* context)
      const {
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
      auto store = NewVectorStore(context);
      result = model_(token.Join(state, store->get()->data, std::move(store)),
                      mm_params);
    }
    return result;
  }

  const M* model() const { return &model_; }
  const auto* hh_model() const { return &hh_model_; }

 private:
  const M model_;
  Model<Linear<output_t, HiddenState>, NonLinearity> hh_model_;
};

template <typename I, typename M, size_t HiddenState, typename NonLinearity>
struct LayerTraits<RnnLayer<I, M, HiddenState, NonLinearity>, I>
    : public LayerTraitFields<
          typename M::output_t,
          internal::RnnParameters<I, M, HiddenState, NonLinearity>(),
          ContextForVector<typename RnnLayer<I, M, HiddenState, NonLinearity>::
                               template VectorWithHiddenState<I>>> {};

namespace layers {
template <typename In, size_t HiddenState>
constexpr auto Rnn(const auto& nested) {
  using I = typename internal::result_t<In>::template resize<HiddenState>;
  auto m = Input<I> | nested;
  return Model<RnnLayer<In, decltype(m), HiddenState>>(
      RnnLayer<In, decltype(m), HiddenState>(m));
}

}  // namespace layers

}  // namespace uchen
#endif  // UCHEN_RNN_H