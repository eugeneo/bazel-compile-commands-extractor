#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>
#include <cstddef>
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
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/model.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training {

template <typename Layer>
class LayerGradient {
 public:
  static constexpr size_t parameter_count = Layer::parameter_count;

  explicit LayerGradient(const Layer* layer) : layer_(layer) {}

  typename Layer::output_t Forward(
      const typename Layer::input_t& input,
      const Parameters<Layer::parameter_count>& parameters) const {
    if constexpr (Layer::parameter_count == 0) {
      return (*layer_)(input);
    } else {
      return (*layer_)(input, parameters);
    }
  }

  Gradients Backward(const typename Layer::input_t& input,
                     const Parameters<Layer::parameter_count>& parameters,
                     const std::valarray<float>& gradients) const {
    return ComputeGradients(*layer_, parameters, input, gradients);
  }

 private:
  const Layer* layer_;
};

template <typename Model>
class ModelGradientCalculator;

template <size_t Rs, typename NM>
class LayerGradient<MappedModel<Rs, NM>> {
 public:
  using layer_t = MappedModel<Rs, NM>;

  explicit LayerGradient(const layer_t* layer) : layer_(layer) {}

  typename layer_t::output_t Forward(
      const typename layer_t::input_t& input,
      const Parameters<NM::all_parameters_count()>& parameters) {
    ModelGradientCalculator calc(&layer_->model());
    std::vector inputs = input.template split<Rs>();
    typename layer_t::output_t result;
    std::vector outputs = result.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      auto [output, gradient_fn] = calc.ForwardPass(
          inputs[i], ModelParameters(&layer_->model(), parameters.array()));
      outputs[i] = std::move(output);
      backpasses_[i] = std::move(gradient_fn);
    }
    return result;
  }

  Gradients Backward(
      const typename layer_t::input_t& input,
      const Parameters<NM::all_parameters_count()>& /*parameters*/,
      const std::valarray<float>& gradients) {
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
  std::array<
      typename ModelGradientCalculator<typename layer_t::model_t>::calculator_t,
      Rs>
      backpasses_;
};

namespace internal {

struct BackpropagationResult {
  std::valarray<float> gradients;
  float loss;
};

using Backpropagator =
    absl::AnyInvocable<BackpropagationResult(const std::valarray<float>&)>;

std::valarray<float> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::valarray<float> parameters, float learning_rate);

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<
        absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>>
        backward_passes);

}  // namespace internal

template <typename Model>
class ModelGradientCalculator {
 public:
  using calculator_t =
      absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>;

  explicit ModelGradientCalculator(const Model* model) : model_(model) {}

  std::pair<typename Model::output_t, calculator_t> ForwardPass(
      const typename Model::input_t& input,
      const ModelParameters<Model>& parameters) {
    std::array<
        absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>,
        Model::kLayers>
        backpasses;
    auto result = EvaluateLayer<0>(input, parameters, &backpasses);
    return std::make_pair(result,
                          [bp = std::move(backpasses)](
                              const std::valarray<float>& gradients) mutable {
                            return internal::BackPass(
                                gradients, Model::all_parameters_count(), bp);
                          });
  }

 private:
  template <size_t LI>
  typename Model::output_t EvaluateLayer(
      const typename Model::template L<LI>::input_t& input,
      const ModelParameters<Model>& parameters,
      std::array<
          absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>,
          Model::kLayers>* out_backpasses) {
    using L = typename Model::template L<LI>;
    LayerGradient<L> gradient(&std::get<LI>(model_->layers()));
    typename Model::output_t output;
    if constexpr (LI == Model::kLayers - 1) {
      output =
          gradient.Forward(input, parameters.template layer_parameters<LI>());
    } else {
      output = EvaluateLayer<LI + 1>(
          gradient.Forward(input, parameters.template layer_parameters<LI>()),
          parameters, out_backpasses);
    }
    (*out_backpasses)[LI] =
        ([layer = std::move(gradient), parameters,
          input](const std::valarray<float>& gradients) mutable {
          return layer.Backward(
              input, parameters.template layer_parameters<LI>(), gradients);
        });
    return output;
  }

  const Model* model_;
};

template <typename Model, typename LF>
class GradientDescent {
 private:
  template <typename LossFn>
  struct TargetType {
    using target_t = typename Model::output_t;
  };

  template <typename LossFn>
    requires requires { typename LossFn::target_t; }
  struct TargetType<LossFn> {
    using target_t = typename LossFn::target_t;
  };

 public:
  GradientDescent(
      Model* model, LF* loss_fn,
      const std::vector<std::pair<typename Model::input_t,
                                  typename TargetType<LF>::target_t>>& data_set,
      const std::vector<std::pair<typename Model::input_t,
                                  typename TargetType<LF>::target_t>>&
          validation_data_set,
      size_t batch_size)
      : model_(model),
        loss_fn_(loss_fn),
        validation_data_set_(validation_data_set) {
    DCHECK_EQ(data_set.empty(), false);
    std::vector<internal::Backpropagator> processors;
    for (const auto& [input, target] : data_set) {
      processors.emplace_back(
          [=, input = input,
           target = target](const std::valarray<float>& parameters) mutable {
            ModelGradientCalculator<Model> evaluator(model);
            auto [result, gradient_fn] = evaluator.ForwardPass(
                input, ModelParameters(model, parameters));
            auto loss_gradient = loss_fn->gradient(result, target);
            return internal::BackpropagationResult{
                .gradients = gradient_fn(loss_gradient).parameter_gradients,
                .loss = (*loss_fn)(result, target),
            };
          });
    }
    processors_ = utils::SplitInBatches(std::move(processors), batch_size);
  }

  float Step(float learning_rate) {
    parameters_ = DoGeneration(processors_, parameters_.array(), learning_rate);
    generation_++;
    return loss();
  }

  void set_parameters(const ModelParameters<Model>& parameters) {
    parameters_ = parameters;
  }

  const ModelParameters<Model>& parameters() const { return parameters_; }

  size_t generation() const { return generation_; }

  float loss() const {
    float loss = 0;
    for (const auto& [input, target] : validation_data_set_) {
      auto result = (*model_)(input, parameters_);
      float l = (*loss_fn_)(result, target);
      loss += l;
    }
    return loss / validation_data_set_.size();
  }

 private:
  Model* model_;
  LF* loss_fn_;
  std::vector<
      std::pair<typename Model::input_t, typename TargetType<LF>::target_t>>
      validation_data_set_;
  std::vector<std::vector<internal::Backpropagator>> processors_;
  ModelParameters<Model> parameters_;
  float loss_ = std::numeric_limits<float>::max();
  size_t generation_ = 0;
};

}  // namespace uchen::training

#endif  // UCHEN_GRAD_H