#include "uchen/training/backprop.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "test/test_lib.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/parameters.h"
#include "uchen/training/grad.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

TEST(Backprop, LinearClear) {
  Model<Linear<Vector<float, 2>, 2>> model;
  ModelParameters parameters(
      &model, ::uchen::testing::RearrangeLinear({{2, 0, 1}, {0, 1, 1}}));
  LayerGradient lg(&model.layer<0>(), {2, 3}, parameters.layer_parameters<0>());
  EXPECT_THAT(lg.Forward(nullptr), ::testing::ElementsAre(5, 4));
  const auto [input_gradients, parameter_gradients] = lg.Backward({5, 6});
  EXPECT_THAT(input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({10, 6})));
  EXPECT_THAT(parameter_gradients,
              ::uchen::testing::EqValarray(
                  std::valarray<float>({5, 6, 10, 12, 15, 18})));
}

TEST(Backprop, LinearParameter) {
  Model<Linear<Vector<float, 2>, 3>> model;
  ModelParameters parameters(&model, 0);
  LayerGradient gradient(&model.layer<0>(), {3, -2},
                         parameters.layer_parameters<0>());
  std::valarray result =
      gradient.Backward({2.f, 2.5f, 3.f}).parameter_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::uchen::testing::EqValarray(std::valarray<float>{
                  2, 2.5f, 3.f, 6, 7.5f, 9.f, -4, -5.f, -6.f}));
}

TEST(Backprop, LinearSimpleParameters) {
  Model<Linear<Vector<float, 1>, 1>> model;
  ModelParameters parameters(&model, 0);
  LayerGradient gradient(&model.layer<0>(), {5},
                         parameters.layer_parameters<0>());
  std::valarray result = gradient.Backward({5}).parameter_gradients;
  EXPECT_THAT(result,
              ::uchen::testing::EqValarray(std::valarray<float>{5, 25}));
}

TEST(Backprop, LinearSimpleInputs) {
  Model<Linear<Vector<float, 1>, 1>> model;
  ModelParameters parameters(&model, 5);
  LayerGradient gradient(&model.layer<0>(), {3},
                         parameters.layer_parameters<0>());
  std::valarray result = gradient.Backward({5}).input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(Backprop, LinearInputs) {
  Model<Linear<Vector<float, 2>, 3>> model;
  ModelParameters parameters(&model, {-1, 2, -3, -4, 5, -6, 7, -8, 9});
  LayerGradient gradient(&model.layer<0>(), {},
                         parameters.layer_parameters<0>());
  std::valarray result = gradient.Backward({0.1, -0.2, 0.3}).input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-3.2, 5));
}

TEST(Backprop, Relu) {
  ElementWise<Vector<float, 10>, Relu> layer;
  LayerGradient gradient(&layer, {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  auto [input_gradients, parameter_gradients] =
      gradient.Backward({.1, .2, .5, .4, .5, 6, 0, 8, 0, 10});
  EXPECT_THAT((Vector<float, 10>(input_gradients)),
              ::testing::ElementsAre(0, .2, 0, .4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax1Cat) {
  Categories<std::string, float, 1> layer({"a"});
  auto [input_gradients, parameter_gradients] =
      LayerGradient(&layer, {1}).Backward({1});
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax2Cat) {
  Categories<std::string, float, 3> layer({"a", "b", "c"});
  auto [input_gradients, parameter_gradients] =
      LayerGradient(&layer, {1, 2, 3}).Backward({1, 2, 3});
  // Used PyTorch to confirm the expected values. Don't question them!
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1, 2, 3));
  EXPECT_EQ(parameter_gradients.size(), 0);
}

TEST(Backprop, Linear2x1) {
  Model<Linear<Vector<float, 2>, 1>> model;
  ModelParameters params(&model, {1, .5, 1});
  LayerGradient gradient(&model.layer<0>(), {.5, .5},
                         params.layer_parameters<0>());
  auto gradients = gradient.Backward({2});
  EXPECT_THAT(gradients.input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 2})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({2, 1, 1})));
}

TEST(Backprop, Sigmoid) {
  Vector<double, 4> v = {0.5, 1, 0, 0.731};
  Model m = layers::Input<decltype(v)> | layers::Sigmoid;
  LayerGradient gradient(&m.layer<1>(), std::move(v));
  auto grads = gradient.Backward({1, 0.2e-10, 3, 4});
  EXPECT_THAT(grads.parameter_gradients, ::testing::SizeIs(0));
  EXPECT_THAT(
      (Vector<float, 4>(grads.input_gradients)),
      ::testing::ElementsAre(0.25, 0, std::numeric_limits<float>::min() * 3,
                             ::testing::FloatNear(0.196639 * 4, 0.000001)));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}