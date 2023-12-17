#include "uchen/training/backprop.h"

#include <array>
#include <cstddef>
#include <span>
#include <string>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/utils.h"

namespace uchen::training::testing {

namespace {

TEST(Backprop, LinearParameter) {
  Linear<float, 2, 3> layer;
  layer.SetParameters(std::valarray(0.f, 9));
  std::valarray result =
      ComputeGradients(layer, {3, -2}, {2.f, 2.5f, 3.f}).parameter_gradients();
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(Backprop, LinearSimpleParameters) {
  Linear<float, 1, 1> layer;
  layer.SetParameters({0, 0});
  std::valarray result =
      ComputeGradients(layer, {5}, {5}).parameter_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(Backprop, LinearSimpleInputs) {
  Linear<float, 1, 1> linear;
  linear.SetParameters({5, 100});
  std::valarray result = ComputeGradients(linear, {3}, {5}).input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(Backprop, LinearInputs) {
  Linear<float, 2, 3> linear;
  linear.SetParameters({-1, 2, -3, -4, 5, -6, 7, -8, 9});
  std::valarray result =
      ComputeGradients(linear, {}, {0.1, -0.2, 0.3}).input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Backprop, Relu) {
  auto result =
      ComputeGradients(Relu<float, 10>(), {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10},
                       {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(std::vector(std::begin(result.input_gradients()),
                          std::end(result.input_gradients())),
              ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(result.parameter_gradients()),
                          std::end(result.parameter_gradients())),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax1Cat) {
  auto result =
      ComputeGradients(Softmax<float, 1, std::string>({"a"}), {1}, {1});
  EXPECT_THAT(std::vector(std::begin(result.input_gradients()),
                          std::end(result.input_gradients())),
              ::testing::ElementsAre(0));
  EXPECT_THAT(std::vector(std::begin(result.parameter_gradients()),
                          std::end(result.parameter_gradients())),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax2Cat) {
  auto [input_gradients, parameter_gradients] =
      ComputeGradients(Softmax<float, 3, std::string>({"a", "b", "c"}),
                       {1, 2, 3}, {.1, .75, -.5});
  // Used PyTorch to confirm the expected values. Don't question them!
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(0.0216137357, 0.217825755, -0.239439458));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}