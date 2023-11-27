#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>
#include <utility>
#include <valarray>

#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/model.h"

namespace uchen {

namespace internal {

template <typename V, Model<V> M>
struct Backprop {
  void operator()(auto gradient, std::span<float> gradients, size_t index) {
    M::backprop(gradient, gradients, index);
  }
};

template <typename Tensor>
struct Backprop<Tensor,
                InputLayer<typename Tensor::ValueType, Tensor::Dimensions[0]>> {
  void operator()(auto gradient, std::span<float> gradients, size_t index) {}
};

template <typename V, typename T>
struct Backprop<V, Linear<V, T, 1>> {
  void operator()(auto gradient, std::span<float> gradients) {
    using L = Linear<V, T, 1>;
    using Prev = typename L::Previous;
    gradients[Prev::ParameterCount] *= gradient;
    for (size_t i = 0; i < Prev::Output::Dimensions[0]; ++i) {
      gradients[Prev::ParameterCount + i + 1] *= gradient;
      Backprop<typename L::Input, Prev>().operator()(gradient, gradients, i);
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

}  // namespace internal

namespace layers {

template <typename T>
class Layer {
 public:
  template <typename T2>
  constexpr auto operator^(Layer<T2> layer) const {
    return Layer<typename T2::template Wraped<T>>();
  }

  auto operator()(const auto& input, auto* parameters) const {
    return M::eval(input, parameters);
  }

  using M = T;
};

struct LinearLayer {
  template <typename T>
  using Wraped = ::uchen::Linear<typename T::Element, T>;
};

template <typename T, size_t N>
constexpr Layer<InputLayer<T, N>> InputLayer;
constexpr Layer<LinearLayer> Linear;

template <typename M>
void Backprop(Layer<M> model, auto gradient, std::span<float> gradients) {
  internal::Backprop<typename M::Output, M>().operator()(gradient, gradients);
}

}  // namespace layers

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

template <typename Model>
class GradientDescent {
 public:
  GradientDescent(Model m,
                  std::initializer_list<std::pair<typename Model::M::Input,
                                                  typename Model::M::Output>>
                      batch)
      : model_(m), batch_(batch), parameters_(Model::M::ParameterCount) {}

  template <typename LossFn>
  auto Step(LossFn lossFn, float learning_rate) {
    std::valarray<float> losses(batch_.size());
    size_t i = 0;

    std::vector<int> a;
    std::begin(a);

    for (const auto& [input, target] : batch_) {
      parameters_.ResetGradients();
      auto output = model_(input, &parameters_);
      losses[i++] = lossFn(output, target);
      auto gradient = lossFn.gradient(output, target);
      Backprop(model_, gradient, parameters_.gradients());
      // internal::Backprop<V, M>().operator()(gradient,
      // parameters_.gradients());
      parameters_.Update(learning_rate);
    }
    return (losses * losses).sum() / batch_.size();
  }

  std::valarray<float> ParameterValues() const {
    std::valarray<float> result(Model::M::ParameterCount);
    for (size_t i = 0; i < Model::M::ParameterCount; ++i) {
      result[i] = parameters_.value(i);
    }
    return result;
  }

 private:
  Model model_;
  std::vector<std::pair<typename Model::M::Input, typename Model::M::Output>>
      batch_;
  internal::ParameterStore<float> parameters_;
};
}  // namespace uchen

#endif  // UCHEN_GRAD_H