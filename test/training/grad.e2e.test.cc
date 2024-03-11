#include "uchen/training/grad.h"

#include <array>
#include <cmath>
#include <coroutine>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <type_traits>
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
  std::vector<std::pair<Vector<T, 1>, Vector<T, 1>>> result;
  for (T i = start; i < end; i++) {
    auto y = k * (i * step) + b;
    result.emplace_back(std::valarray<T>{i}, Vector<T, 1>{y});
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
  std::random_device rd;
  std::default_random_engine re(rd());
  std::uniform_real_distribution<float> dist(-10, 10);
  std::vector validation = {inputs.front(), inputs.back()};
  GradientDescent gd(&model, inputs, validation, 1);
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
  Model model = layers::Input<Vector<float, 1>> | layers::Linear<1>;
  GradientDescent gd(&model, {{{-2}, {-3}}, {{2}, {5}}}, {{{5}, {11}}}, 2);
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
  Model model = layers::Input<Vector<float, 1>> | layers::Linear<1>;
  std::valarray<float> parameter_store = {-10, 10};
  GradientDescent gd(
      &model,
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

TEST(GradientDescentTest, Categories) {
  constexpr std::string_view kPositive = "positive";
  std::string_view kNegative = "negative";
  using std::string_view_literals::operator""sv;
  Model model = layers::Input<Vector<float, 1>> | layers::Linear<5> |
                layers::Relu |
                layers::Categories(std::array{kNegative, kPositive});

  std::vector<std::pair<typename decltype(model)::input_t, std::string_view>>
      training_data = {
          {{-2}, kNegative},   {{2}, kPositive},   {{-5}, kNegative},
          {{5}, kPositive},    {{-10}, kNegative}, {{10}, kPositive},
          {{-0.7}, kNegative}, {{0.7}, kPositive},
      };
  GradientDescent gd(&model, training_data,
                     {{{-2}, kNegative},
                      {{5}, kPositive},
                      {{-25}, kNegative},
                      {{25}, kPositive},
                      {{-0.7}, kNegative},
                      {{0.7}, kPositive}},
                     training_data.size());
  // Using random parameters may cause flaky test
  gd.set_parameters(
      {&model,
       {0.384627,  0.761345, 0.920828,  0.508303,    0.0441102, -0.712674,
        0.443869,  0.690705, 0.445741,  0.271055,    -0.520066, 0.275034,
        -0.113698, 0.692197, -0.808566, -0.00220008, -0.474052, -0.260813,
        -0.736804, 0.567592, 0.382297,  0.00242864}});
  while (gd.Step(0.03) > 0.5 && gd.generation() < 1000) {
  }
  EXPECT_EQ(model({5.3}, gd.parameters()), "positive");
}

TEST(GradientDescentTest, Rnn) {
  struct Provider {
    size_t ind = 3;

    std::optional<Vector<float, 5>> Next() {
      if (--ind >= 0) {
        return Vector<float, 5>::OneHot(ind);
      }
      return std::nullopt;
    }
  };
  constexpr Model m =
      layers::Rnn<Provider, 10>(layers::Linear<50> | layers::Relu |
                                layers::Linear<20>) |
      layers::Categories(std::array<int, 3>({1, 2, 3}));
  ModelParameters pars = RandomParameters(&m, -0.5, 0.5);
  std::vector<std::pair<Provider, int>> data = {
      std::make_pair<Provider, int>({.ind = 1}, 2)};
  GradientDescent gd(&m, data, data, data.size());
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}