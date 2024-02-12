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

class GradientDescent;

template <typename Layer>
class LayerGradient {
 public:
  explicit LayerGradient(const Layer* layer) : layer_(layer) {}

  typename Layer::output_t Forward(const typename Layer::input_t& input) const {
    return (*layer_)(input);
  }

  Gradients Backward(const typename Layer::input_t& input,
                     const std::valarray<float>& gradients) const {
    return ComputeGradients(*layer_, input, gradients);
  }

 private:
  const Layer* layer_;
};

namespace internal {

Gradients BackPass(
    std::valarray<float> output_gradients, size_t parameter_count,
    std::span<absl::AnyInvocable<Gradients(const std::valarray<float>&)>>
        backward_passes);

class Training {
 public:
  class Iterator {
   public:
    Iterator(int iteration, float target_loss, float learning_rate,
             GradientDescent* gd);

    bool operator==(const Iterator& rhs) const;
    bool operator!=(const Iterator& rhs) const { return !(*this == rhs); }
    Iterator& operator++();
    Iterator& operator++(int) { return ++(*this); }
    std::pair<float, size_t> value() { return *(*this); }
    std::pair<float, size_t> operator*();

   private:
    bool needs_step_ = true;
    int iteration_;
    float target_loss_;
    float learning_rate_;
    float loss_ = std::numeric_limits<float>::max();
    GradientDescent* gd_;
  };

  Training(float target_loss, float learning_rate, GradientDescent* gd)
      : target_loss_(target_loss), learning_rate_(learning_rate), gd_(gd) {}

  Iterator begin() const {
    return Iterator(0, target_loss_, learning_rate_, gd_);
  }
  Iterator end() const {
    return Iterator(-1, target_loss_, learning_rate_, gd_);
  }

 private:
  float target_loss_;
  float learning_rate_;
  GradientDescent* gd_;
};

}  // namespace internal

template <typename Model>
class ModelGradientCalculator {
 public:
  using calculator_t =
      absl::AnyInvocable<Gradients(const std::valarray<float>&)>;

  explicit ModelGradientCalculator(const Model* model) : model_(model) {}

  std::pair<typename Model::output_t, calculator_t> ForwardPass(
      const typename Model::input_t& input) {
    std::array<absl::AnyInvocable<Gradients(const std::valarray<float>&)>,
               Model::kLayers>
        backpasses;
    auto result = EvaluateLayer<0>(input, &backpasses);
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
      std::array<absl::AnyInvocable<Gradients(const std::valarray<float>&)>,
                 Model::kLayers>* out_backpasses) {
    LayerGradient<typename Model::template L<LI>> gradient(
        &std::get<LI>(model_->layers()));
    typename Model::output_t output;
    if constexpr (LI == Model::kLayers - 1) {
      output = gradient.Forward(input);
    } else {
      output = EvaluateLayer<LI + 1>(gradient.Forward(input), out_backpasses);
    }
    (*out_backpasses)[LI] = ([layer = std::move(gradient),
                              input](const std::valarray<float>& gradients) {
      return layer.Backward(input, gradients);
    });
    return output;
  }

  const Model* model_;
};

class GradientDescent {
 public:
  template <typename Model, typename LossFn>
  GradientDescent(
      Model* model, LossFn* loss_fn,
      std::vector<std::pair<typename Model::input_t, typename Model::output_t>>
          data_set,
      size_t batch_size)
      : model_(model) {
    DCHECK_EQ(data_set.empty(), false);
    std::vector<absl::AnyInvocable<BackpropagationResult()>> processors;
    for (const auto& [input, target] : data_set) {
      processors.emplace_back([=, input = input, target = target]() mutable {
        ModelGradientCalculator<Model> evaluator(model);
        auto [result, gradient_fn] = evaluator.ForwardPass(input);
        auto loss_gradient = loss_fn->gradient(result, target);
        return BackpropagationResult{
            .gradients = gradient_fn(loss_gradient).parameter_gradients,
            .loss = (*loss_fn)(result, target),
        };
      });
    }
    processors_ = utils::SplitInBatches(std::move(processors), batch_size);
  }

  internal::Training Train(float target_loss, float learning_rate) {
    return {target_loss, learning_rate, this};
  }

  float Generation(float learning_rate);

 private:
  struct BackpropagationResult {
    std::valarray<float> gradients;
    float loss;
  };
  BaseModel* model_;
  std::vector<std::vector<absl::AnyInvocable<BackpropagationResult()>>>
      processors_;
};

}  // namespace uchen::training

#endif  // UCHEN_GRAD_H