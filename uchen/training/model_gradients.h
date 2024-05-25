#ifndef UCHEN_TRAINING_MODEL_GRADIENTS_H
#define UCHEN_TRAINING_MODEL_GRADIENTS_H

#include <valarray>

#include "absl/functional/any_invocable.h"

#include "uchen/layer_traits.h"
#include "uchen/parameters.h"
#include "uchen/training/backprop.h"

namespace uchen::training {

namespace internal {

using calculator_t =
    absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>;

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

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>>
        backward_passes);

}  // namespace internal

template <typename I>
auto InterceptorForNestedModel(I interceptor, const auto* model) {
  if constexpr (internal::IsNoopInterceptor<I>) {
    return nullptr;
  } else {
    return interceptor->ForNestedModel(model);
  }
}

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
        std::move(result),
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
    if constexpr (Model::template Traits<LI>::needs_parameters) {
      return LayerGradient(&model_->template layer<LI>(), std::move(input),
                           parameters.template layer_parameters<LI>());
    } else {
      return LayerGradient(&model_->template layer<LI>(), std::move(input));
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
    typename Model::template Traits<LI>::output_t intermediate =
        gradient.Forward(interceptor);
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

}  // namespace uchen::training

#endif  // UCHEN_TRAINING_MODEL_GRADIENTS_H