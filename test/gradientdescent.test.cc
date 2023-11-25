#include <cstddef>
#include <limits>
#include <numeric>
#include <valarray>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "test/uchen_test_lib.h"
#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/model.h"
#include "uchen/multiplication.h"
#include "uchen/nonlinear.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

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
    std::vector<float> zeroes(values_.size());
    std::swap(gradients_, zeroes);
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
      Backprop<V, M>().operator()(L::gradient(output, target),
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
  ParameterStore<V> parameters_;
};

// TEST(GradientDescentTest, LinearRegression) {
//   using m3 = Linear<float, Relu<float, Linear<float, InputLayer<float, 3>,
//   2>>>; static_assert(std::is_same_v<m3::Output, float>);
//   GradientDescent<float, m3, SquaredLoss> gd(
//       {{MakeTensor<float, 3>({2, -3, 4}), 10}});
//   gd.SetParameterValues(
//       std::array<float, 11>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
//   constexpr float target_loss = 0.1;
//   constexpr float learning_rate = 0.01;
//   constexpr size_t max_iterations = 5;
//   size_t iteration = 0;
//   for (float loss = FLT_MAX; loss > target_loss;
//        loss = gd.Step(learning_rate)) {
//     ASSERT_LT(++iteration, max_iterations);
//     gd.Explain();
//   }
// }

TEST(GradientDescentTest, TwoXPlusOne) {
  using m1 = Linear<float, InputLayer<float, 1>>;
  GradientDescent<float, m1, SquaredLoss> gd(
      {{MakeTensor<float, 1>({2}), 5}, {MakeTensor<float, 1>({10}), 21}});
  gd.SetParameterValues(std::array<float, 2>({0, 0}));
  constexpr float target_loss = 0.0001;
  constexpr float learning_rate = 0.01;
  constexpr size_t max_iterations = 500;
  size_t iteration = 0;
  for (float loss = std::numeric_limits<float>::max(); loss > target_loss;
       loss = gd.Step(learning_rate)) {
    ASSERT_LT(++iteration, max_iterations);
  }
  std::valarray<float> parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 1, 0.1);
  EXPECT_NEAR(parameters[1], 2, 0.05);
  float r = m1::eval(MakeTensor<float, 1>({7}), &parameters);
  EXPECT_NEAR(r, 15, 0.05);
}

TEST(GradientDescentTest, TwentyMinus5x) {
  using m1 = Linear<float, InputLayer<float, 1>>;
  GradientDescent<float, m1, SquaredLoss> gd({{MakeTensor<float, 1>({2}), 10},
                                              {MakeTensor<float, 1>({1}), 15},
                                              {MakeTensor<float, 1>({4}), 0}});
  constexpr float target_loss = 0.0001;
  constexpr float learning_rate = 0.1;
  constexpr size_t max_iterations = 500;
  size_t iteration = 0;
  for (float loss = std::numeric_limits<float>::max(); loss > target_loss;
       loss = gd.Step(learning_rate)) {
    ASSERT_LT(++iteration, max_iterations);
  }
  std::valarray<float> parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 20, 0.05);
  EXPECT_NEAR(parameters[1], -5, 0.05);
  float r = m1::eval(MakeTensor<float, 1>({7}), &parameters);
  EXPECT_NEAR(r, -15, 0.05);
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}