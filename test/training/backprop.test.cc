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

namespace uchen::training {

namespace testing {

namespace {

using ::uchen::testing::MakeParametersAndValues;

TEST(Backprop, LinearParameter) {
  Model<Linear<float, 2, 3>> model;
  LayerGradient gradient(&model.layer<0>(), {3, -2});
  std::valarray result =
      gradient.Backward(MakeParametersAndValues<9>(0)->first, {2.f, 2.5f, 3.f})
          .parameter_gradients;
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(Backprop, LinearSimpleParameters) {
  Model<Linear<float, 1, 1>> model;
  LayerGradient gradient(&model.layer<0>(), {5});
  std::valarray result =
      gradient.Backward(MakeParametersAndValues<2>(0)->first, {5})
          .parameter_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(Backprop, LinearSimpleInputs) {
  Model<Linear<float, 1, 1>> model;
  LayerGradient gradient(&model.layer<0>(), {3});
  std::valarray result =
      gradient.Backward(MakeParametersAndValues<2>(5)->first, {5})
          .input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(Backprop, LinearInputs) {
  Model<Linear<float, 2, 3>> model;
  LayerGradient gradient(&model.layer<0>(), {});
  std::valarray result =
      gradient
          .Backward(MakeParametersAndValues<9>({-1, 2, -3, -4, 5, -6, 7, -8, 9})
                        ->first,
                    {0.1, -0.2, 0.3})
          .input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Backprop, Relu) {
  Relu<float, 10> layer;
  LayerGradient gradient(&layer, {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  auto [input_gradients, parameter_gradients] = gradient.Backward(
      Parameters<0>(nullptr), {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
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
      LayerGradient(&layer, {1}).Backward(Parameters<0>(nullptr), {1});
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
      LayerGradient(&layer, {1, 2, 3})
          .Backward(Parameters<0>(nullptr), {1, 2, 3});
  // Used PyTorch to confirm the expected values. Don't question them!
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1, 2, 3));
  EXPECT_EQ(parameter_gradients.size(), 0);
}

TEST(Backprop, Linear2x1) {
  Model<Linear<float, 2, 1>> model;
  LayerGradient gradient(&model.layer<0>(), {.5, .5});
  auto gradients =
      gradient.Backward(MakeParametersAndValues<3>({1, .5, 1})->first, {2});
  EXPECT_THAT(gradients.input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({2, 1})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 1, 2})));
}

TEST(Backprop, MappedLayer2x2) {
  Model model = layers::VectorInput<_Float16, 1, 2> |
               layers::Mapped<2>(layers::Linear<1> | layers::Relu);
  MappedModel mapped_layer = std::get<1>(model.layers());
  EXPECT_EQ(decltype(mapped_layer)::parameter_count, 2);
  auto parameters_store = MakeParametersAndValues<2>(1);
  EXPECT_THAT(mapped_layer({1, -2}, parameters_store->first),
              ::testing::ElementsAre(2, 0));
  LayerGradient gradient(&mapped_layer, {1, -2});
  EXPECT_EQ(mapped_layer.parameter_count, parameters_store->first.size());
  EXPECT_THAT(gradient.Forward(parameters_store->first),
              ::testing::ElementsAre(2, 0));
  auto gradients = gradient.Backward({3, -1}, parameters_store->first, {1, -2});
  EXPECT_THAT(gradients.input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 0})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 1})));
}

}  // namespace
}  // namespace testing
}  // namespace uchen::training

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}