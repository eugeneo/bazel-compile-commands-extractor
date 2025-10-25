#include <array>
#include <cstddef>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/convolution.h"
#include "uchen/layers.h"
#include "uchen/parameters.h"
#include "uchen/training/adam.h"
#include "uchen/training/kaiming_he.h"
#include "uchen/training/loss.h"
#include "uchen/training/training.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

template <typename T>
auto GenerateLinearSeq(T start, T end, T step, T k, T b) {
  std::vector<std::pair<Vector<T, 1>, Vector<T, 1>>> result;
  for (T i = start; i < end; i++) {
    auto y = k * (i * step) + b;
    result.emplace_back(Vector<T, 1>{i}, Vector<T, 1>{y});
  }
  return result;
}

TEST(GradientDescentTest, LinearRegression) {
  auto model = layers::Input<Vector<float, 1>> | layers::Linear<2> |
               layers::Relu | layers::Linear<1>;
  auto inputs = GenerateLinearSeq<float>(-10, 0, 1, -0.5, 0);
  auto second_half = GenerateLinearSeq<float>(0, 10, 1, 1.5, 0);
  std::copy(second_half.begin(), second_half.end(), std::back_inserter(inputs));
  EXPECT_EQ(model.all_parameters_count(), 7);
  std::vector validation = {inputs.front(), inputs.back()};
  Training training(&model, {&model, {0, 0, -5, 5, 0, 0, 0}});
  TrainingData<Vector<float, 1>, Vector<float, 1>> data(inputs.begin(),
                                                        inputs.end());
  for (size_t generation = 1; training.Loss(data) > 0.0001; ++generation) {
    training = training.Generation(data, 0.001);
    ASSERT_LT(generation, 500);
  }
  ModelParameters parameters = training.parameters();
  EXPECT_NEAR(model({-20}, parameters)[0], 10, 0.15);
  EXPECT_NEAR(model({0}, parameters)[0], 0, 0.2);
  EXPECT_NEAR(model({20}, parameters)[0], 30, 1.1);
}

TEST(GradientDescentTest, TwoXPlusOne) {
  Model model = layers::Input<Vector<float, 1>> | layers::Linear<1>;
  TrainingData<Vector<float, 1>, Vector<float, 1>> training = {
      {{-2}, {-3}},
      {{2}, {5}},
  };
  TrainingData<Vector<float, 1>, Vector<float, 1>> validation = {
      {{{5}, {11}}},
  };
  Training t(&model, {&model, {0, -20}});
  for (size_t generation = 1; t.Loss(validation) > 0.0001; ++generation) {
    ASSERT_LT(generation, 500);
    generation += 1;
    t = t.Generation(training, .1);
  }
  ModelParameters parameter = t.parameters();
  EXPECT_NEAR(model({7}, parameter)[0], 15, 0.08);
  EXPECT_NEAR(model({10}, parameter)[0], 21, 0.08);
}

TEST(GradientDescentTest, ConvolutionWithAdam) {
  using Arg = convolution::ConvolutionInput<4, 3, 3>;
  Model model = layers::Input<Arg> |
                convolution::Conv2d<4, 3, 3, 0, 0, convolution::Flatten<>>;
  std::array<float, Arg::elements> input1 alignas(16 * sizeof(float));
  input1.fill(0.f);
  input1[0] = 1.f;
  input1[1] = 2.f;
  std::array<float, Arg::elements> input2 alignas(16 * sizeof(float));
  input2.fill(0.f);
  input2[0] = 1.f;
  input2[1] = -2.f;
  TrainingData<Arg, Vector<float, 4>> training = {
      {Arg(std::span<float, Arg::elements>(input1.data(), Arg::elements),
           nullptr),
       Vector<float, 4>{10, 3, 0, -2}},
      {Arg(std::span<float, Arg::elements>(input2.data(), Arg::elements),
           nullptr),
       Vector<float, 4>{0.f, 3, 0, -2}},
  };
  ModelParameters parameters = KaimingHeInitializedParameters(&model, 42);
  Training r{&model, parameters, SquaredLoss<float, 4>(),
             AdamOptimizer(&model)};
  size_t generation = 1;
  for (; r.Loss(training) > 0.1e-5f; ++generation) {
    ASSERT_LT(generation, 150);
    r = r.Generation(training, 0.5);
  }
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}