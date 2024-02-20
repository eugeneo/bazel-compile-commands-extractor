#include "uchen/training/grad.h"

#include <array>
#include <cmath>
#include <coroutine>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <valarray>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "uchen/core.h"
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
  auto inputs = GenerateLinearSeq<float>(-10, 0, 1, -0.5, 0);
  auto second_half = GenerateLinearSeq<float>(0, 10, 1, 1.5, 0);
  std::copy(second_half.begin(), second_half.end(), std::back_inserter(inputs));
  EXPECT_EQ(model.all_parameters_count(), 7);
  std::random_device rd;
  std::default_random_engine re(rd());
  std::uniform_real_distribution<float> dist(-10, 10);
  SquaredLoss loss_fn;
  GradientDescent gd(&model, &loss_fn, inputs, {inputs.front(), inputs.back()},
                     1);
  gd.set_parameters({&model, {-5, 0, 5, 0, 0, 0, 0}});
  while (gd.Step(0.0001) > 0.0001) {
    ASSERT_FALSE(std::isnan(gd.loss()));
    ASSERT_LT(gd.generation(), 500);
  }
  EXPECT_NEAR(model({-20}, gd.parameters())[0], 10, 0.15);
  EXPECT_NEAR(model({0}, gd.parameters())[0], 0, 0.2);
  EXPECT_NEAR(model({20}, gd.parameters())[0], 30, 1.1);
}

TEST(GradientDescentTest, TwoXPlusOneStochastic) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  SquaredLoss loss_fn;
  GradientDescent gd(&model, &loss_fn, {{{-2}, {-3}}, {{2}, {5}}},
                     {{{5}, {11}}}, 2);
  gd.set_parameters({&model, {1, -1}});
  while (gd.Step(0.01) > 0.0001) {
    ASSERT_LT(gd.generation(), 500) << " loss is " << gd.loss();
    ASSERT_FALSE(std::isnan(gd.loss()));
    ASSERT_FALSE(std::isinf(gd.loss()));
  }
  EXPECT_NEAR(model({7}, gd.parameters())[0], 15, 0.08);
  EXPECT_NEAR(model({10}, gd.parameters())[0], 21, 0.08);
}

TEST(GradientDescentTest, TwentyMinus5x) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;
  std::valarray<float> parameter_store = {-10, 10};
  SquaredLoss loss_fn;
  GradientDescent gd(
      &model, &loss_fn,
      {{{-20}, {120}}, {{-10}, {70}}, {{2}, {10}}, {{0}, {20}}, {{10}, {-30}}},
      {{{3}, {5}}}, 1);
  gd.set_parameters({&model, {-10, 10}});
  while (gd.Step(0.005) > 0.005) {
    ASSERT_LT(gd.generation(), 1000) << " loss is " << gd.loss();
    ASSERT_FALSE(std::isnan(gd.loss()));
    ASSERT_FALSE(std::isinf(gd.loss()));
  }
  EXPECT_NEAR(model({0}, gd.parameters())[0], 20, 0.1);
  EXPECT_NEAR(model({7}, gd.parameters())[0], -15, 0.1);
}

// TEST(GradientDescentTest, Categories) {
//   using std::string_view_literals::operator""sv;
//   Model model =
//       layers::SimpleInput<float, 1> | layers::Linear<10> | layers::Relu |
//       layers::Categories(std::array{"negative"sv, "positive"sv, "zero"sv});

//   CrossEntropy<std::string_view> loss_fn;
//   std::vector<std::pair<decltype(model)::input_t, std::string_view>>
//       training_data = {
//           {{-2}, "negative"sv}, {{2}, "positive"sv},
//           //  {{0}, "zero"sv},
//           //  {{-5}, "negative"sv},
//           //  {{1}, "positive"sv}
//       };
//   GradientDescent gd(&model, &loss_fn, training_data, 1);
//   gd.set_parameters(RandomParameters(&model, -5, 5));
//   while (gd.Step(0.0001) > 0.1) {
//     ASSERT_LT(gd.generation(), 1000) << " loss is " << gd.loss();
//     LOG(INFO) << "Generation: " << gd.generation() << " loss " << gd.loss();
//   }
//   ASSERT_FALSE(std::isnan(gd.loss()));
//   ASSERT_FALSE(std::isinf(gd.loss()));
//   EXPECT_EQ(model({-2}, gd.parameters()), "negative");
//   // EXPECT_EQ(model({10}, gd.parameters()), "positive");
// }

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}