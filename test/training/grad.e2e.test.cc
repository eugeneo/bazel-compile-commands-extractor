#include "uchen/training/grad.h"

#include <cmath>
#include <coroutine>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <valarray>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "uchen/layers.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training::testing {

namespace {

template <typename T>
auto GenerateLinearSeq(T start, T end, T step, T k, T b) {
  std::vector<std::pair<std::valarray<T>, Vector<T, 1>>> result;
  for (T i = start; i < end; i++) {
    auto y = k * (i * step) + b;
    result.emplace_back(std::valarray<T>{i}, Vector<T, 1>{y});
  }
  return result;
}

TEST(GradientDescentTest, LinearRegression) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<2> |
               layers::Relu | layers::Linear<1>;
  model.SetParameters({-5, 0, 5, 0, 0, 0, 0});
  auto inputs = GenerateLinearSeq<float>(-10, 0, 1, -0.5, 0);
  auto second_half = GenerateLinearSeq<float>(0, 10, 1, 1.5, 0);
  std::copy(second_half.begin(), second_half.end(), std::back_inserter(inputs));
  EXPECT_EQ(model.parameters_count(), 7);
  std::random_device rd;
  std::default_random_engine re(rd());
  std::uniform_real_distribution<float> dist(-10, 10);
  SquaredLoss loss_fn;
  GradientDescent gd(&model, &loss_fn, inputs, 1);
  for (auto [loss, iteration] : gd.Train(0.0001, 0.0001)) {
    ASSERT_FALSE(std::isnan(loss));
    ASSERT_LT(iteration, 500);
  }
  EXPECT_NEAR(model({-20})[0], 10, 0.15);
  EXPECT_NEAR(model({0})[0], 0, 0.2);
  EXPECT_NEAR(model({20})[0], 30, 1.1);
}

TEST(GradientDescentTest, TwoXPlusOneStochastic) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  SquaredLoss loss_fn;
  GradientDescent gd(&model, &loss_fn, {{{-2}, {-3}}, {{2}, {5}}}, 2);
  for (auto [loss, iteration] : gd.Train(0.001, 0.01)) {
    ASSERT_LT(iteration, 500);
    ASSERT_FALSE(std::isnan(loss));
    ASSERT_FALSE(std::isinf(loss));
  }
  auto parameters = model.GetParameters();
  EXPECT_NEAR(parameters[0], 2, 0.05);
  EXPECT_NEAR(parameters[1], 1, 0.25);
  auto r = model({7});
  EXPECT_NEAR(r[0], 15, 0.08);
}

TEST(GradientDescentTest, TwentyMinus5x) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  SquaredLoss loss_fn;
  GradientDescent gd(
      &model, &loss_fn,
      {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10}, {-30}}},
      1);
  for (auto [loss, iteration] : gd.Train(0.001, 0.0075)) {
    ASSERT_LT(iteration, 1000) << loss;
  }
  auto parameters = model.GetParameters();
  EXPECT_NEAR(parameters[0], -5, 0.01);
  EXPECT_NEAR(parameters[1], 20, 0.035);
  EXPECT_NEAR(model({7})[0], -15, 0.04);
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}