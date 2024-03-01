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

template <typename Model>
class ModelGradientCalculator;

template <size_t Rs, typename NM>
class LayerGradient<MappedModel<Rs, NM>> {
 public:
  using layer_t = MappedModel<Rs, NM>;

  explicit LayerGradient(const layer_t* layer,
                         typename layer_t::input_t&& input)
      : layer_(layer), input_(input) {}

  typename layer_t::output_t Forward(
      const Parameters<NM::all_parameters_count()>& parameters) {
    ModelGradientCalculator calc(&layer_->model());
    std::vector inputs = input_.template split<Rs>();
    typename layer_t::output_t result;
    std::vector outputs = result.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      auto [output, gradient_fn] = calc.ForwardPass(
          input_[i], ModelParameters(&layer_->model(), parameters.array()));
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
  typename layer_t::input_t input_;
};

namespace internal {

using Backpropagator =
    absl::AnyInvocable<std::valarray<float>(const std::valarray<float>&)>;
std::valarray<float> DoGeneration(
    std::span<std::vector<Backpropagator>> processors,
    std::valarray<float> parameters, float learning_rate);

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<
        absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>>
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
  using calculator_t =
      absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>;

  explicit ModelGradientCalculator(const Model* model) : model_(model) {}

  std::pair<typename Model::output_t, calculator_t> ForwardPass(
      typename Model::input_t input, const ModelParameters<Model>& parameters) {
    std::array<
        absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>,
        Model::kLayers>
        backpasses;
    auto result = EvaluateLayer<0>(std::move(input), parameters, &backpasses);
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
      typename Model::template L<LI>::input_t&& input,
      const ModelParameters<Model>& parameters,
      std::array<
          absl::AnyInvocable<Gradients(const std::valarray<float>& gradients)>,
          Model::kLayers>* out_backpasses) {
    using L = typename Model::template L<LI>;
    LayerGradient<L> gradient(&std::get<LI>(model_->layers()),
                              std::move(input));
    typename Model::output_t output;
    if constexpr (LI == Model::kLayers - 1) {
      output = gradient.Forward(parameters.template layer_parameters<LI>());
    } else {
      output = EvaluateLayer<LI + 1>(
          gradient.Forward(parameters.template layer_parameters<LI>()),
          parameters, out_backpasses);
    }
    // This branch gives pretty big performance gains.
    if constexpr (L::parameter_count == 0) {
      (*out_backpasses)[LI] =
          ([layer = std::move(gradient)](
               const std::valarray<float>& gradients) mutable {
            return layer.Backward(gradients);
          });
    } else {
      (*out_backpasses)[LI] =
          ([layer = std::move(gradient),
            parameters](const std::valarray<float>& gradients) mutable {
            return layer.Backward(parameters.template layer_parameters<LI>(),
                                  gradients);
          });
    }
    return output;
  }

  const Model* model_;
};

template <typename Model>
class GradientDescent {
 public:
  using LF = typename internal::LossFunction<typename Model::output_t>::fn_t;

  GradientDescent(
      Model* model,
      const std::vector<
          std::pair<typename Model::input_t, typename LF::target_t>>& data_set,
      const std::vector<std::pair<typename Model::input_t,
                                  typename LF::target_t>>& validation_data_set,
      size_t batch_size)
      : model_(model), validation_data_set_(validation_data_set) {
    DCHECK_EQ(data_set.empty(), false);
    std::vector<internal::Backpropagator> processors;
    for (const auto& [input, target] : data_set) {
      processors.emplace_back(
          [=, input = input, target = target,
           loss_fn = loss_fn_](const std::valarray<float>& parameters) mutable {
            ModelGradientCalculator<Model> evaluator(model);
            auto [result, gradient_fn] = evaluator.ForwardPass(
                input, ModelParameters(model, parameters));
            auto loss_gradient = loss_fn.gradient(result, target);
            return gradient_fn(loss_gradient).parameter_gradients;
          });
    }
    processors_ = utils::SplitInBatches(std::move(processors), batch_size);
  }

  float Step(float learning_rate) {
    parameters_ =
        internal::DoGeneration(processors_, parameters_.array(), learning_rate);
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
      float l = loss_fn_(result, target);
      loss += l;
    }
    return loss / validation_data_set_.size();
  }

 private:
  Model* model_;
  LF loss_fn_;
  std::vector<std::pair<typename Model::input_t, typename LF::target_t>>
      validation_data_set_;
  std::vector<std::vector<internal::Backpropagator>> processors_;
  ModelParameters<Model> parameters_;
  float loss_ = std::numeric_limits<float>::max();
  size_t generation_ = 0;
};

}  // namespace uchen::training

#endif  // UCHEN_GRAD_H