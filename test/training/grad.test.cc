#include "uchen/training/grad.h"

#include <array>
#include <cstddef>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "test/test_lib.h"
#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"

namespace uchen::training::testing {

namespace {

using ::uchen::testing::EqValarray;

TEST(GradTest, Grad) {
  auto model =
      layers::Input<Vector<float, 1>> | layers::Linear<1>;  // y = 2x + 1
  ModelParameters parameters(&model, {1, 1});
  std::vector<std::pair<const Vector<float, 1>, const Vector<float, 1>>> arr = {
      {{2}, {5}},
  };
  GradientDescent gd(&model, arr, arr, 1);
  gd.set_parameters({&model, {1, 1}});
  EXPECT_FLOAT_EQ(gd.Step(0.1), 0);
  EXPECT_THAT(gd.parameters().array(),
              EqValarray(std::valarray<float>({1.8, 1.4})));
  EXPECT_THAT(model({2}, gd.parameters()),
              EqValarray(std::valarray<float>{5.f}));
  EXPECT_FLOAT_EQ(gd.Step(0.1), 0);
  EXPECT_THAT(gd.parameters().array(),
              EqValarray(std::valarray<float>({1.8, 1.4})));
}

TEST(GradTest, GradientCalculator) {
  Model m = layers::Input<Vector<_Float16, 2>> | layers::Linear<3>;
  ModelParameters parameters(&m, 1);
  EXPECT_THAT(m({.5, 1.5}, parameters), ::testing::ElementsAre(3, 3, 3));
  SquaredLoss<_Float16, 3> loss_fn;
  ModelGradientCalculator evaluator(&m);
  auto [result, backpass] =
      evaluator.ForwardPass({.5f, 1.5f}, parameters, nullptr);
  EXPECT_THAT(result, ::testing::ElementsAre(3, 3, 3));
  EXPECT_FLOAT_EQ(loss_fn(result, {2, 3, 4}), 0.66650391);
  std::valarray<float> gradients =
      backpass(loss_fn.gradient(result, {2, 3, 4})).parameter_gradients;
  EXPECT_THAT(std::vector(&gradients[3], &gradients[6]),
              ::testing::ElementsAre(0, 0, 0));
}

// This is inspired by https://www.youtube.com/watch?v=xBEh66V9gZo&t=364s
TEST(GradTest, EntropyLossFromVideo) {
  using std::string_view_literals::operator""sv;
  Model model =
      layers::Input<Vector<float, 2>> | layers::Linear<2> | layers::Relu |
      layers::Categories(std::array{"Setosa"sv, "Versicolor"sv, "Virginica"sv});
  ModelParameters parameters(&model, {-2.5, 0.6, 1.6, -1.5, 0.4, 0.7, -0.1, 1.5,
                                      -2, 2.4, -5.2, 0, -2.2, 3.7, 1});
  CrossEntropy<std::string_view> loss_fn;

  CategoricalResult result = model({0.04, 0.42}, parameters);
  EXPECT_THAT(result.Softmax(),
              EqValarray(std::valarray<float>{0.150879, 0.39658, 0.452541}));
  EXPECT_NEAR(loss_fn(result, "Setosa"), 1.89, 0.01f);
  EXPECT_THAT(loss_fn.gradient(result, "Setosa"),
              EqValarray(std::valarray<float>{-0.849, 0.396, 0.452}));

  result = model({0.5, 0.37}, parameters);
  EXPECT_THAT(result.Softmax(),
              EqValarray(std::valarray<float>{0.040801, 0.653346, 0.305853}));
  EXPECT_NEAR(loss_fn(result, "Versicolor"), 0.425, 0.01f);
  EXPECT_THAT(loss_fn.gradient(result, "Versicolor"),
              EqValarray(std::valarray<float>{0.04, -0.35, 0.305}));

  result = model({1, 0.54}, parameters);
  EXPECT_THAT(result.Softmax(),
              EqValarray(std::valarray<float>{0.035119, 0.259496, 0.705384}));
  EXPECT_NEAR(loss_fn(result, "Virginica"), 0.349, 0.01f);
  EXPECT_THAT(loss_fn.gradient(result, "Virginica"),
              EqValarray(std::valarray<float>{0.035, 0.259, -0.295}));
}

}  // namespace

}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}