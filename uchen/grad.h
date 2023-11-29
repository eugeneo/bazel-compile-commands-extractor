#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>
#include <limits>
#include <utility>
#include <valarray>

#include "uchen/layer.h"
#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/model.h"
#include "uchen/nonlinear.h"

namespace uchen {

namespace internal {

template <Model M>
struct Backprop {
  void operator()(auto gradient, std::span<float> gradients, size_t index) {
    M::backprop(gradient, gradients, index);
  }
};

template <typename T, size_t S>
struct Backprop<InputLayer<T, S>> {
  void operator()(auto gradient, std::span<float> gradients, size_t index) {}
};

template <typename T>
struct Backprop<Linear<T, 1>> {
  void operator()(auto gradient, std::span<float> gradients) {
    using L = Linear<T, 1>;
    using Prev = typename L::Previous;
    gradients[Prev::ParameterCount] *= gradient;
    for (size_t i = 0; i < Prev::Output::Dimensions[0]; ++i) {
      gradients[Prev::ParameterCount + i + 1] *= gradient;
      Backprop<Prev>().operator()(gradient, gradients, i);
    }
  }
};

template <Arithmetic V>
class ParameterStore {
 public:
  explicit ParameterStore(size_t len) : values_(len), gradients_(len){};

  void ResetGradients() {
    std::for_each(gradients_.begin(), gradients_.end(),
                  [](float& g) { g = 0; });
  }

  template <size_t Len>
  V VectorMul(size_t start_index, const Tensor<V, Len>& value) {
    gradients_[start_index] += 1;
    for (size_t i = 0; i < Len; ++i) {
      gradients_[start_index + i + 1] += value[i];
    }
    V result = values_[start_index];
    for (size_t i = 0; i < Len; ++i) {
      result += values_[start_index + i + 1] * value[i];
    }
    return result;
  }

  void SetValues(std::span<const V> values) {
    DCHECK_EQ(values.size(), values_.size());
    std::copy(values.begin(), values.end(), std::begin(values_));
  }

  void Update(float learning_rate) {
    for (size_t i = 0; i < values_.size(); ++i) {
      values_[i] += learning_rate * gradients_[i];
    }
  }

  V value(size_t i) const { return values_[i]; }

  std::span<float> gradients() { return gradients_; }
  std::span<const float> gradients() const { return gradients_; }

 private:
  std::valarray<V> values_;
  std::vector<float> gradients_;
};

template <typename M, bool Input = false>
void BackpropLayer(layer::Layer<M> model, auto gradient,
                   std::span<float> gradients) {
  ::uchen::internal::Backprop<M>().operator()(gradient, gradients);
}

template <typename M, size_t Dim>
auto LayerBackpropagation(layer::Layer<Linear<M, Dim>> /* layer */,
                          auto gradient, std::span<float> parameter_gradients) {
  if constexpr (Dim == 1) {
    parameter_gradients[M::ParameterCount] *= gradient;
    for (size_t i = 0; i < M::Output::Dimensions[0]; ++i) {
      parameter_gradients[M::ParameterCount + i + 1] *= gradient;
#error Completely broken. Need to think!
    }
    return 0.f;
  }
  // using L = Linear<M, Dim>;
  // using Prev = typename L::Previous;
  // auto prev_gradient = gradient * parameter_gradients[Prev::ParameterCount];
  // parameter_gradients[Prev::ParameterCount] *=
  //     LayerBackpropagation(layer::Layer<Prev>(), gradient,
  //                          parameter_gradients).value(0);
  // return prev_gradient;
}

template <typename M>
auto DoBackpropagation(layer::Layer<M> model, auto gradients,
                       std::span<float> parameter_gradients) {
  auto backpropagate =
      LayerBackpropagation(model, gradients, parameter_gradients);
  if constexpr (!layer::internal::IsInput<M>::value) {
    return DoBackpropagation(layer::Layer<typename M::Previous>(),
                             backpropagate, parameter_gradients);
  }
}

}  // namespace internal

namespace loss {

template <typename Fn>
class LossFn {
 public:
  auto operator()(const auto& output, const auto& target) const {
    return Fn::apply(output, target);
  }

  auto gradient(const auto& output, const auto& target) const {
    return Fn::gradient(output, target);
  }
};

template <typename V>
constexpr LossFn<::uchen::SquaredLoss<V>> SquaredLoss;
}  // namespace loss

template <typename Model, typename LossFn>
class GradientDescent {
 public:
  class TrainingTracker {
   public:
    class Iterator {
     public:
      Iterator(int iteration, float target_loss, GradientDescent* gd)
          : iteration_(iteration), target_loss_(target_loss), gd_(gd) {
        loss_ = gd_->Step();
      }

      bool operator==(const Iterator& rhs) const {
        if (rhs.iteration_ == -1) {
          return loss_ < target_loss_ || iteration_ == -1;
        }
        return iteration_ == rhs.iteration_;
      }

      bool operator!=(const Iterator& rhs) const { return !(*this == rhs); }

      Iterator& operator++() {
        loss_ = gd_->Step();
        ++iteration_;
        return *this;
      }

      std::pair<float, size_t> operator*() const {
        return std::make_pair(loss_, iteration_);
      }

     private:
      int iteration_;
      float target_loss_;
      float loss_ = std::numeric_limits<float>::max();
      GradientDescent* gd_;
    };

    TrainingTracker(float target_loss, GradientDescent* gd)
        : target_loss_(target_loss), gd_(gd) {}

    Iterator begin() const { return Iterator(0, target_loss_, gd_); }
    Iterator end() const { return Iterator(-1, target_loss_, gd_); }

   private:
    float target_loss_;
    GradientDescent* gd_;
  };

  GradientDescent(Model m, LossFn loss_fn, float learning_rate)
      : model_(m),
        parameters_(Model::M::ParameterCount),
        loss_fn_(loss_fn),
        learning_rate_(learning_rate) {}

  void SetTrainingData(
      std::vector<
          std::pair<typename Model::M::ModelInput, typename Model::M::Output>>
          batch) {
    batch_ = std::move(batch);
  }

  std::valarray<float> ParameterValues() const {
    std::valarray<float> result(Model::M::ParameterCount);
    for (size_t i = 0; i < Model::M::ParameterCount; ++i) {
      result[i] = parameters_.value(i);
    }
    return result;
  }

  TrainingTracker Train(float target_loss) {
    return TrainingTracker(target_loss, this);
  }

 private:
  float Step() {
    std::valarray<float> losses(batch_.size());
    size_t i = 0;

    std::vector<int> a;
    std::begin(a);

    for (const auto& [input, target] : batch_) {
      parameters_.ResetGradients();
      auto output = model_(input, &parameters_);
      losses[i++] = loss_fn_(output, target);
      auto gradient = loss_fn_.gradient(output, target);
      // internal::BackpropLayer(model_, gradient, parameters_.gradients());
      internal::DoBackpropagation(model_, gradient, parameters_.gradients());
      parameters_.Update(learning_rate_);
    }
    return (losses * losses).sum() / batch_.size();
  }

  Model model_;
  std::vector<
      std::pair<typename Model::M::ModelInput, typename Model::M::Output>>
      batch_;
  internal::ParameterStore<float> parameters_;
  LossFn loss_fn_;
  float learning_rate_;
};
}  // namespace uchen

#endif  // UCHEN_GRAD_H