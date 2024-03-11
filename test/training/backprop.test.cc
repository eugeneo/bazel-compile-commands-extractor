#include "uchen/training/backprop.h"

#include <array>
#include <cstddef>
#include <iterator>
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
#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/training/grad.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training::testing {

namespace {

TEST(Backprop, LinearParameter) {
  Model<Linear<Vector<float, 2>, 3>> model;
  ModelParameters parameters(&model, 0);
  LayerGradient gradient(&model.layer<0>(), {3, -2},
                         parameters.layer_parameters<0>());
  std::valarray result =
      gradient.Backward({2.f, 2.5f, 3.f}).parameter_gradients;
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(Backprop, LinearSimpleParameters) {
  Model<Linear<Vector<float, 1>, 1>> model;
  ModelParameters parameters(&model, 0);
  LayerGradient gradient(&model.layer<0>(), {5},
                         parameters.layer_parameters<0>());
  std::valarray result = gradient.Backward({5}).parameter_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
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
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Backprop, Relu) {
  Relu<Vector<float, 10>> layer;
  LayerGradient gradient(&layer, {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  auto [input_gradients, parameter_gradients] =
      gradient.Backward({0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax1Cat) {
  Categories<std::string, 1> layer({"a"});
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
  Categories<std::string, 3> layer({"a", "b", "c"});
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
              ::uchen::testing::EqValarray(std::valarray<float>({2, 1})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 1, 2})));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}