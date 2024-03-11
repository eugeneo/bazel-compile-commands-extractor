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
#include "absl/log/log.h"

#include "uchen/core.h"
#include "uchen/model.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training {

namespace internal {
using calculator_t =
    absl::AnyInvocable<Gradients(std::valarray<float>&& gradients)>;
}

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

  typename layer_t::output_t Forward() {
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
    while (auto token = input_.Next()) {
      if (!first) {
        auto state_hhcalc = hh_calc.ForwardPass(std::move(result), hh_params);
        state = std::move(state_hhcalc.first);
        hh_calcs.emplace_back(std::move(state_hhcalc.second));
      }
      first = false;
      auto result_calc = nested_calc.ForwardPass(token->Join(state), mm_params);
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

  std::pair<typename Model::output_t, internal::calculator_t> ForwardPass(
      typename Model::input_t input, const ModelParameters<Model>& parameters) {
    // Parameters should outlive the invocable we return.
    auto retained_parameters =
        std::make_unique<ModelParameters<Model>>(parameters);
    std::array<absl::AnyInvocable<Gradients(std::valarray<float> && gradients)>,
               Model::kLayers>
        backpasses;
    auto result =
        EvaluateLayer<0>(std::move(input), *retained_parameters, &backpasses);
    return std::make_pair(
        result,
        [bp = std::move(backpasses), pars = std::move(retained_parameters)](
            std::valarray<float>&& gradients) mutable {
          return internal::BackPass(gradients, Model::all_parameters_count(),
                                    bp);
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
          Model::kLayers>* out_backpasses) {
    using L = typename Model::template L<LI>;
    LayerGradient<L> gradient =
        MakeLayerGradient<LI>(std::move(input), parameters);
    typename Model::output_t output;
    if constexpr (LI == Model::kLayers - 1) {
      output = gradient.Forward();
    } else {
      output =
          EvaluateLayer<LI + 1>(gradient.Forward(), parameters, out_backpasses);
    }
    // This branch gives pretty big performance gains.
    if constexpr (L::parameter_count == 0) {
      (*out_backpasses)[LI] = ([layer = std::move(gradient)](
                                   std::valarray<float>&& gradients) mutable {
        return layer.Backward(gradients);
      });
    } else {
      (*out_backpasses)[LI] = ([layer = std::move(gradient)](
                                   std::valarray<float>&& gradients) mutable {
        return layer.Backward(gradients);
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
      const Model* model,
      std::vector<std::pair<typename Model::input_t, typename LF::target_t>>
          data_set,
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
            return gradient_fn(loss_fn.gradient(result, target))
                .parameter_gradients;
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
  const Model* model_;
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