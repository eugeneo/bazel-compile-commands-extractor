#ifndef UCHEN_GRAD_H
#define UCHEN_GRAD_H

#include <algorithm>

#include "uchen/linear.h"
#include "uchen/model.h"

namespace uchen {
namespace internal {

template <typename V, Model<V> M>
struct Backprop {
  void operator()(float gradient, std::span<float> gradients, size_t index) {
    M::backprop(gradient, gradients, index);
  }
};

template <typename Tensor>
struct Backprop<Tensor,
                InputLayer<typename Tensor::ValueType, Tensor::Dimensions[0]>> {
  void operator()(float gradient, std::span<float> gradients, size_t index) {}
};

template <typename V, typename T>
struct Backprop<V, Linear<V, T, 1>> {
  void operator()(float gradient, std::span<float> gradients) {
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

template <typename Fn, typename V, typename O>
concept LossFunction = requires(Fn fn) {
                         {
                           Fn::apply(std::declval<O>(), std::declval<O>())
                           } -> std::convertible_to<V>;
                       };

template <Arithmetic V, Model<V> M, LossFunction<V, typename M::Output> L>
class GradientDescent {
 public:
  GradientDescent(std::initializer_list<std::pair<typename M::Input, V>> batch)
      : batch_(batch), parameters_(M::ParameterCount) {}

  V Step(float learning_rate) {
    V loss = V{0};
    for (const auto& [input, target] : batch_) {
      parameters_.ResetGradients();
      auto output = M::eval(input, &parameters_);
      loss = L::apply(output, target);
      internal::Backprop<V, M>().operator()(L::gradient(output, target),
                                            parameters_.gradients());
      parameters_.Update(learning_rate);
    }
    return loss;
  }

  void SetParameterValues(std::span<const V, M::ParameterCount> values) {
    parameters_.SetValues(values);
  }

  std::valarray<V> ParameterValues() const {
    std::valarray<V> result(M::ParameterCount);
    for (size_t i = 0; i < M::ParameterCount; ++i) {
      result[i] = parameters_.value(i);
    }
    return result;
  }

  void Explain() {
    for (size_t i = 0; i < M::ParameterCount; ++i) {
      LOG(INFO) << "Parameter " << i << ": " << parameters_.value(i)
                << " gradient: " << parameters_.gradients()[i];
    }
  }

 private:
  std::vector<std::pair<typename M::Input, V>> batch_;
  internal::ParameterStore<V> parameters_;
};
}  // namespace uchen

#endif  // UCHEN_GRAD_H