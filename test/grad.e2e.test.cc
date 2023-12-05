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

namespace uchen::testing {
namespace {

TEST(GradientDescentTest, DISABLED_LinearRegression) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<2> |
               layers::Relu | layers::Linear<1>;
  std::random_device rd;
  std::default_random_engine re(rd());
  std::uniform_real_distribution<float> dist(-1, 1);
  GradientDescent gd(model, SquaredLoss<float>(), 0.01);
  gd.SetTrainingData({{{-20}, {-40}}, {{5}, {10}}, {{10}, {20}}, {{15}, {10}}});
  gd.SeedParameters([&]() { return dist(re); });
  for (auto [loss, iteration] : gd.Train(0.0001, 1)) {
    std::ostringstream ss;
    ss << "{";
    bool first = true;
    for (auto& p : gd.ParameterValues()) {
      if (!first) {
        ss << ", ";
      }
      ss << p;
      first = false;
    }
    ss << "}";
    LOG(INFO) << "Iteration " << iteration << ": loss = " << loss
              << " params = " << ss.str();
    ASSERT_LT(iteration, 5);
  }
  ASSERT_FALSE(true);
}

TEST(GradientDescentTest, TwoXPlusOneStochastic) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  GradientDescent gd(model, SquaredLoss<float>(), 0.1);
  gd.SetTrainingData({{{2}, {5}}, {{100}, {201}}});
  for (auto [loss, iteration] : gd.Train(0.00001, 1)) {
    LOG(INFO) << "Iteration " << iteration << ": loss = " << loss;
    ASSERT_LT(iteration, 5);
  }
  auto parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 2, 0.05);
  EXPECT_NEAR(parameters[1], 1, 0.25);
  auto r = model({7}, parameters);
  EXPECT_NEAR(r[0], 15, 0.08);
}

TEST(GradientDescentTest, TwentyMinus5x) {
  constexpr auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  GradientDescent gd(model, SquaredLoss<float>(), 0.0075);
  gd.SetTrainingData(
      {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10}, {-30}}});
  for (auto [loss, iteration] : gd.Train(0.001, 0)) {
    ASSERT_LT(iteration, 500) << loss;
  }
  auto parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], -5, 0.01);
  EXPECT_NEAR(parameters[1], 20, 0.035);
  EXPECT_NEAR(model({7}, parameters)[0], -15, 0.04);
}

TEST(GradientDescentTest, BatchesDecreaseIterations) {
  constexpr auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  GradientDescent gd(model, SquaredLoss<float>(), 0.0075);
  gd.SeedParameters(1);
  gd.SetTrainingData(
      {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10}, {-30}}});
  float loss1;
  for (auto [loss, iteration] : gd.Train(0.001, 0)) {
    if (iteration == 10) {
      loss1 = loss;
      break;
    }
  }
  gd.SeedParameters(1);
  for (auto [loss, iteration] : gd.Train(0.001, 1)) {
    if (iteration == 10) {
      EXPECT_LT(loss1, loss);
      break;
    }
  }
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}