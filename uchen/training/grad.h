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

#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/training/model_gradients.h"
#include "uchen/utils.h"

namespace uchen::training {

template <typename I>
struct Intercept {
  static std::nullptr_t InterceptorForModel(std::nullptr_t /* interceptor */,
                                            const auto* /* model */) {
    return nullptr;
  }
};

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

namespace internal {

using Backpropagator =
    absl::AnyInvocable<std::valarray<float>(const std::span<const float>&)>;
std::shared_ptr<const std::vector<float>> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::span<const float> parameters, float learning_rate,
    absl::AnyInvocable<void(const std::valarray<float>& gradiends)>);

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
                             validation_data_set.end()),
        parameters_(model) {
    DCHECK_EQ(data_set.empty(), false);
    std::vector<internal::Backpropagator> processors;
    for (const auto& [input, target] : data_set) {
      processors.emplace_back(
          [=, input = input, target = target,
           loss_fn = loss_fn_](std::span<const float> parameters) mutable {
            auto intercept = InterceptorForNestedModel(interceptor, model);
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

  float Step(
      float learning_rate,
      absl::AnyInvocable<void(const std::valarray<float>&)> on_gradient =
          [](const auto& /* ignored */) {}) {
    parameters_ = ModelParameters(
        model_, internal::DoGeneration(processors_, parameters_.data(),
                                       learning_rate, std::move(on_gradient)));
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