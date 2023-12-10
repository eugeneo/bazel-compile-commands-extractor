#include "uchen/grad.h"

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
#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/utils.h"

namespace uchen::testing {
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
  auto inputs = GenerateLinearSeq<float>(-10, 0, 1, -0.5, 0);
  auto second_half = GenerateLinearSeq<float>(0, 10, 1, 1.5, 0);
  std::copy(second_half.begin(), second_half.end(), std::back_inserter(inputs));
  EXPECT_EQ(model.all_parameters_count(), 7);
  std::random_device rd;
  std::default_random_engine re(rd());
  std::uniform_real_distribution<float> dist(-10, 10);
  GradientDescent<decltype(model), SquaredLoss<float>> gd(
      model, SquaredLoss<float>(), 0.0001);
  gd.SetTrainingData(inputs);
  gd.SeedParameters({-5, 0, 5, 0, 0, 0, 0});
  for (auto [loss, iteration] : gd.Train(0.0001, 1)) {
    ASSERT_FALSE(std::isnan(loss));
    ASSERT_LT(iteration, 500);
  }
  EXPECT_NEAR(model({-20}, gd.ParameterValues())[0], 10, 0.1);
  EXPECT_NEAR(model({0}, gd.ParameterValues())[0], 0, 0.2);
  EXPECT_NEAR(model({20}, gd.ParameterValues())[0], 30, 0.1);
}

// TEST(GradientDescentTest, TwoXPlusOneStochastic) {
//   auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
//   GradientDescent gd(model, SquaredLoss<float>(), 0.01);
//   gd.SetTrainingData({{{-2}, {-3}}, {{2}, {5}}});
//   for (auto [loss, iteration] : gd.Train(0.001, 2)) {
//     ASSERT_LT(iteration, 500);
//     ASSERT_FALSE(std::isnan(loss));
//     ASSERT_FALSE(std::isinf(loss));
//   }
//   auto parameters = gd.ParameterValues();
//   EXPECT_NEAR(parameters[0], 2, 0.05);
//   EXPECT_NEAR(parameters[1], 1, 0.25);
//   auto r = model({7}, parameters);
//   EXPECT_NEAR(r[0], 15, 0.08);
// }

// TEST(GradientDescentTest, TwentyMinus5x) {
//   constexpr auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
//   GradientDescent gd(model, SquaredLoss<float>(), 0.0075);
//   gd.SetTrainingData(
//       {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10},
//       {-30}}});
//   for (auto [loss, iteration] : gd.Train(0.001, 0)) {
//     ASSERT_LT(iteration, 500) << loss;
//   }
//   auto parameters = gd.ParameterValues();
//   EXPECT_NEAR(parameters[0], -5, 0.01);
//   EXPECT_NEAR(parameters[1], 20, 0.035);
//   EXPECT_NEAR(model({7}, parameters)[0], -15, 0.04);
// }

// TEST(GradientDescentTest, BatchesDecreaseIterations) {
//   constexpr auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
//   GradientDescent gd(model, SquaredLoss<float>(), 0.0075);
//   gd.SeedParameters(1);
//   gd.SetTrainingData(
//       {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10},
//       {-30}}});
//   float loss1;
//   for (auto [loss, iteration] : gd.Train(0.001, 0)) {
//     if (iteration == 10) {
//       loss1 = loss;
//       break;
//     }
//   }
//   gd.SeedParameters(1);
//   for (auto [loss, iteration] : gd.Train(0.001, 1)) {
//     if (iteration == 10) {
//       EXPECT_LT(loss1, loss);
//       break;
//     }
//   }
// }

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}