#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/check.h"
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/model.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training {

template <typename I>
struct Intercept {
  static std::nullptr_t InterceptorForModel(std::nullptr_t /* interceptor */,
                                            const auto* /* model */) {
    return nullptr;
  }
};

namespace internal {

template <typename T>
struct InterceptorTraits {
  static constexpr bool is_noop = false;
};

template <>
struct InterceptorTraits<std::nullptr_t> {
  static constexpr bool is_noop = true;
};

template <typename I>
constexpr bool IsNoopInterceptor = InterceptorTraits<I>::is_noop;

using calculator_t =
    absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>;

template <typename I>
auto InterceptorForNestedModel(I interceptor, const auto* model) {
  if constexpr (IsNoopInterceptor<I>) {
    return nullptr;
  } else {
    return interceptor->ForNestedModel(model);
  }
}

}  // namespace internal

template <typename Model>
class ModelGradientCalculator;

template <size_t Rs, typename NM>
class LayerGradient<MappedModel<Rs, NM>> {
 public:
  using layer_t = MappedModel<Rs, NM>;

  explicit LayerGradient(const layer_t* layer,
                         typename layer_t::input_t&& input,
                         const Parameters<layer_t::parameter_count>& parameters)
      : layer_(layer), input_(input), parameters_(parameters) {}

  typename layer_t::output_t Forward() {
    ModelGradientCalculator calc(&layer_->model());
    std::vector inputs = input_.template split<Rs>();
    typename layer_t::output_t result;
    std::vector outputs = result.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      std::tie(outputs[i], backpasses_[i]) = calc.ForwardPass(
          input_[i], ModelParameters(&layer_->model(), parameters_.array()));
    }
    return result;
  }

  Gradients Backward(const std::valarray<float>& gradients) {
    DCHECK_EQ(gradients.size() % Rs, 0);
    std::valarray<float> input_gradients;
    std::valarray<float> parameter_gradients(0.f, layer_->parameter_count);
    size_t outputs = gradients.size() / Rs;
    for (size_t i = 0; i < Rs; ++i) {
      auto g = backpasses_[i](gradients[std::slice(i * outputs, outputs, 1)]);
      size_t inputs = g.input_gradients.size();
      if (input_gradients.size() == 0) {
        input_gradients.resize(inputs * Rs);
      }
      input_gradients[std::slice(inputs * i, inputs, 1)] += g.input_gradients;
      parameter_gradients += g.parameter_gradients;
    }
    return {.input_gradients = input_gradients,
            .parameter_gradients = parameter_gradients};
  }

 private:
  const layer_t* layer_;
  std::array<internal::calculator_t, Rs> backpasses_;
  typename layer_t::input_t input_;
  Parameters<layer_t::parameter_count> parameters_;
};

template <typename Input, typename Model, size_t HiddenState>
class LayerGradient<
    typename ::uchen::internal::RnnLayer<Input, Model, HiddenState>> {
 public:
  using layer_t =
      typename ::uchen::internal::RnnLayer<Input, Model, HiddenState>;

  LayerGradient(const layer_t* layer, typename layer_t::input_t&& input,
                Parameters<layer_t::parameter_count> parameters)
      : layer_(layer), input_(std::move(input)), parameters_(parameters) {}

  typename layer_t::output_t Forward(auto interceptor) {
    ModelGradientCalculator nested_calc(layer_->model());
    ModelGradientCalculator hh_calc(layer_->hh_model());
    constexpr size_t params = std::remove_pointer_t<
        decltype(layer_->model())>::all_parameters_count();
    Vector<typename layer_t::output_t::value_type, HiddenState> state;
    typename layer_t::output_t result;
    bool first = true;  // No need to go through hh model on all iterations
    ModelParameters mm_params(layer_->model(),
                              parameters_.template starting<0, params>());
    ModelParameters hh_params(layer_->hh_model(),
                              parameters_.template starting<params>());
    for (const auto& token : input_) {
      if (!first) {
        auto interc = internal::InterceptorForNestedModel(interceptor,
                                                          layer_->hh_model());
        if constexpr (!internal::IsNoopInterceptor<decltype(interc)>) {
          interc->SetLayerContext(layer_);
        }
        auto state_hhcalc = hh_calc.ForwardPass(std::move(result), hh_params,
                                                std::move(interc));
        state = std::move(state_hhcalc.first);
        hh_calcs.emplace_back(std::move(state_hhcalc.second));
      }
      first = false;
      auto interc =
          internal::InterceptorForNestedModel(interceptor, layer_->hh_model());
      if constexpr (!internal::IsNoopInterceptor<decltype(interc)>) {
        interc->SetLayerContext(layer_);
      }
      auto result_calc = nested_calc.ForwardPass(token.Join(state), mm_params,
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

namespace internal {

using Backpropagator =
    absl::AnyInvocable<std::valarray<float>(const std::valarray<float>&)>;
std::valarray<float> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::valarray<float> parameters, float learning_rate);

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>>
        backward_passes);

template <typename T>
struct LossFunction {};

template <typename V, size_t C>
struct LossFunction<Vector<V, C>> {
  using fn_t = SquaredLoss<V, C>;
};

template <typename C, size_t S>
struct LossFunction<CategoricalResult<C, S>> {
  using fn_t = CrossEntropy<C>;
};

}  // namespace internal

template <typename Model>
class ModelGradientCalculator {
 public:
  explicit ModelGradientCalculator(const Model* model) : model_(model) {}

  template <typename Interceptor>
  std::pair<typename Model::output_t, internal::calculator_t> ForwardPass(
      typename Model::input_t input, const ModelParameters<Model>& parameters,
      Interceptor interceptor) {
    // Parameters should outlive the invocable we return.
    auto retained_parameters =
        std::make_unique<ModelParameters<Model>>(parameters);
    std::array<absl::AnyInvocable<Gradients(std::valarray<float> && gradients)>,
               Model::kLayers>
        backpasses;
    auto result = EvaluateLayer<0>(std::move(input), *retained_parameters,
                                   &backpasses, interceptor);
    return std::make_pair(
        result,
        [bp = std::move(backpasses), pars = std::move(retained_parameters),
         interceptor](std::valarray<float>&& gradients) mutable {
          (void)interceptor;
          auto loss = std::forward<std::valarray<float>>(gradients);
          auto result =
              internal::BackPass(loss, Model::all_parameters_count(), bp);
          if constexpr (!internal::IsNoopInterceptor<Interceptor>) {
            interceptor->OnBackwardPassDone(result, loss);
          }
          return result;
        });
  }

 private:
  template <size_t LI>
  auto MakeLayerGradient(typename Model::template L<LI>::input_t&& input,
                         const ModelParameters<Model>& parameters) {
    using L = typename Model::template L<LI>;
    if constexpr (L::parameter_count == 0) {
      return LayerGradient(&model_->template layer<LI>(), std::move(input));
    } else {
      return LayerGradient(&model_->template layer<LI>(), std::move(input),
                           parameters.template layer_parameters<LI>());
    }
  }

  template <size_t LI>
  typename Model::output_t EvaluateLayer(
      typename Model::template L<LI>::input_t&& input,
      const ModelParameters<Model>& parameters,
      std::array<
          absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>,
          Model::kLayers>* out_backpasses,
      auto interceptor) {
    using L = typename Model::template L<LI>;
    LayerGradient<L> gradient =
        MakeLayerGradient<LI>(std::move(input), parameters);
    typename Model::output_t output;
    typename L::output_t intermediate = gradient.Forward(interceptor);
    if constexpr (!internal::IsNoopInterceptor<decltype(interceptor)>) {
      interceptor->OnLayerForwardPass(
          LI, parameters.template layer_parameters<LI>(), intermediate);
    }

    if constexpr (LI == Model::kLayers - 1) {
      output = std::move(intermediate);
    } else {
      output = EvaluateLayer<LI + 1>(std::move(intermediate), parameters,
                                     out_backpasses, interceptor);
    }
    (*out_backpasses)[LI] = ([layer = std::move(gradient), interceptor](
                                 std::valarray<float>&& gradients) mutable {
      // Compiler meh
      (void)interceptor;
      auto result = layer.Backward(gradients);
      if constexpr (!internal::IsNoopInterceptor<decltype(interceptor)>) {
        interceptor->OnLayerBackwardPass(LI, result);
      }
      return result;
    });
    return output;
  }

  const Model* model_;
};

template <typename Model>
class GradientDescent {
 public:
  using LF = typename internal::LossFunction<typename Model::output_t>::fn_t;
  using Sample =
      std::pair<const typename Model::input_t, const typename LF::target_t>;

  GradientDescent(const Model* model, std::span<Sample> data_set,
                  std::span<Sample> validation_data_set, size_t batch_size,
                  auto interceptor)
      : model_(model),
        validation_data_set_(validation_data_set.begin(),
                             validation_data_set.end()) {
    DCHECK_EQ(data_set.empty(), false);
    std::vector<internal::Backpropagator> processors;
    for (const auto& [input, target] : data_set) {
      processors.emplace_back(
          [=, input = input, target = target,
           loss_fn = loss_fn_](const std::valarray<float>& parameters) mutable {
            auto intercept =
                internal::InterceptorForNestedModel(interceptor, model);
            if constexpr (!internal::IsNoopInterceptor<decltype(intercept)>) {
              intercept->SetRunContext(input, target);
            }
            ModelGradientCalculator evaluator(model);
            auto [result, gradient_fn] = evaluator.ForwardPass(
                input, ModelParameters(model, parameters), intercept);
            std::valarray<float> loss_gradients =
                loss_fn.gradient(result, target);
            if constexpr (!internal::IsNoopInterceptor<decltype(intercept)>) {
              intercept->OnForwardPassDone(&loss_fn, result, target,
                                           loss_gradients);
            }
            return gradient_fn(std::move(loss_gradients)).parameter_gradients;
          });
    }
    processors_ = utils::SplitInBatches(std::move(processors), batch_size);
  }

  GradientDescent(const Model* model, std::span<Sample> data_set,
                  std::span<Sample> validation_data_set, size_t batch_size)
      : GradientDescent(model, data_set, validation_data_set, batch_size,
                        nullptr) {}

  float Step(float learning_rate) {
    parameters_ =
        internal::DoGeneration(processors_, parameters_.array(), learning_rate);
    ++generation_;
    float loss_ = 0;
    for (const auto& [input, target] : validation_data_set_) {
      auto result = (*model_)(input, parameters_);
      float l = loss_fn_(result, target);
      loss_ += l;
    }
    if (!validation_data_set_.empty()) {
      loss_ = (loss_ / validation_data_set_.size());
    }
    return loss_;
  }

  void set_parameters(const ModelParameters<Model>& parameters) {
    parameters_ = parameters;
  }

  const ModelParameters<Model>& parameters() const { return parameters_; }

  size_t generation() const { return generation_; }

  float loss() const { return loss_; }

  std::optional<std::string> Diag() {}

 private:
  const Model* model_;
  LF loss_fn_;
  std::vector<Sample> validation_data_set_;
  std::vector<std::vector<internal::Backpropagator>> processors_;
  ModelParameters<Model> parameters_;
  float loss_ = std::numeric_limits<float>::infinity();
  size_t generation_ = 0;
};

}  // namespace uchen::training

#endif  // UCHEN_GRAD_H