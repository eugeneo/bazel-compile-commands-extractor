#ifndef UCHEN_TRAINING_RNN_H
#define UCHEN_TRAINING_RNN_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>

#include "uchen/memory.h"
#include "uchen/rnn.h"
#include "uchen/training/backprop.h"
#include "uchen/training/model_gradients.h"

namespace uchen::training {

namespace impl {
template <typename E, size_t C>
class NonOwningStore final : public memory::DeletableHandle<std::array<E, C>> {
 public:
  explicit NonOwningStore(std::array<E, C>* array) : array_(array) {}
  const std::array<E, C>* operator->() const { return array_; }
  std::array<E, C>* operator->() { return array_; }
  const std::array<E, C>& get() const { return *array_; }
  std::array<E, C>& get() { return *array_; }
  const std::array<E, C>& operator*() const { return *array_; }
  std::array<E, C>& operator*() { return *array_; }

 private:
  std::array<E, C>* array_;
};

template <typename E, size_t C>
std::unique_ptr<NonOwningStore<E, C>> CreateNonOwning(std::array<E, C>* array) {
  return std::make_unique<NonOwningStore<E, C>>(array);
}
}  // namespace impl

template <typename Input, typename Model, size_t HiddenState>
class LayerGradient<typename ::uchen::RnnLayer<Input, Model, HiddenState>> {
 public:
  using layer_t = typename ::uchen::RnnLayer<Input, Model, HiddenState>;

  LayerGradient(const layer_t* layer, typename layer_t::input_t&& input,
                Parameters<layer_t::parameter_count> parameters)
      : layer_(layer), input_(std::move(input)), parameters_(parameters) {}

  typename layer_t::output_t Forward(auto interceptor) {
    ModelGradientCalculator nested_calc(layer_->model());
    ModelGradientCalculator hh_calc(layer_->hh_model());
    constexpr size_t params = std::remove_pointer_t<
        decltype(layer_->model())>::all_parameters_count();
    Vector<typename layer_t::output_t::value_type, HiddenState> state(0);
    typename layer_t::output_t result(0);
    bool first = true;  // No need to go through hh model on all iterations
    ModelParameters mm_params(layer_->model(),
                              parameters_.template starting<0, params>());
    ModelParameters hh_params(layer_->hh_model(),
                              parameters_.template starting<params>());
    for (const auto& token : input_) {
      if (!first) {
        auto interc =
            InterceptorForNestedModel(interceptor, layer_->hh_model());
        if constexpr (!internal::IsNoopInterceptor<decltype(interc)>) {
          interc->SetLayerContext(layer_);
        }
        auto state_hhcalc = hh_calc.ForwardPass(std::move(result), hh_params,
                                                std::move(interc));
        state = std::move(state_hhcalc.first);
        hh_calcs.emplace_back(std::move(state_hhcalc.second));
      }
      first = false;
      auto interc = InterceptorForNestedModel(interceptor, layer_->hh_model());
      if constexpr (!internal::IsNoopInterceptor<decltype(interc)>) {
        interc->SetLayerContext(layer_);
      }
      auto store = NewVectorStore<ContextForVector<Vector<
          typename decltype(state)::value_type,
          HiddenState +
              std::remove_reference_t<decltype(*input_.begin())>::elements>>>(
          nullptr);
      auto result_calc = nested_calc.ForwardPass(
          token.Join(state, store->get()->data, std::move(store)), mm_params,
          std::move(interc));
      result = std::move(result_calc.first);
      mm_calcs.emplace_back(std::move(result_calc.second));
    }
    return result;
  }

  Gradients Backward(std::valarray<float> output_gradients) {
    std::valarray<float> parameter_gradients(0.f, layer_t::parameter_count);
    size_t mm_pars = layer_->model()->all_parameters_count();
    for (int i = mm_calcs.size() - 1; i >= 0; i--) {
      Gradients grad = mm_calcs[i](std::move(output_gradients));
      parameter_gradients[std::slice(0, mm_pars, 1)] +=
          grad.parameter_gradients;
      if (i > 0) {
        grad = hh_calcs[i - 1](grad.input_gradients[std::slice(
            grad.input_gradients.size() - HiddenState, HiddenState, 1)]);
        output_gradients = std::move(grad.input_gradients);
        parameter_gradients[std::slice(
            mm_pars, layer_->hh_model()->all_parameters_count(), 1)] +=
            std::move(grad.parameter_gradients);
      }
    }
    // Input gradients don't seem to make sense right now.
    return {.input_gradients = {}, .parameter_gradients = parameter_gradients};
  }

 private:
  const layer_t* layer_;
  typename layer_t::input_t input_;
  Parameters<layer_t::parameter_count> parameters_;
  std::vector<internal::calculator_t> mm_calcs;
  std::vector<internal::calculator_t> hh_calcs;
};

}  // namespace uchen::training

#endif  // UCHEN_TRAINING_RNN_H