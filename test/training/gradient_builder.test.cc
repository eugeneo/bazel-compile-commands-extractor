#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/strings/str_format.h"

#include "uchen/linear.h"
#include "uchen/model.h"
#include "uchen/training/grad.h"

namespace uchen::training::testing {

namespace {

TEST(GradientBuilderTest, SingleLayer) {
  Model<InputLayer<float, 3>, Linear<float, 3, 1>> model =
      layers::SimpleInput<float, 3> | layers::Linear<1>;
  internal::GradientBuilder builder;
  std::valarray<float> parameters = {5, 6, 7, 8};
  model.SetParameters(parameters);
  auto result = model.infer(&builder, {2, 3, 4});
  EXPECT_THAT(result, ::testing::ElementsAre(64));
  std::valarray<float> gradients = builder.GetParameterGradients(&model, {10});
  EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
              ::testing::ElementsAre(20, 30, 40, 10));
}

TEST(GradientBuilderTest, ThreeLayers) {
  auto model =
      layers::SimpleInput<float, 1> | layers::Linear<2> | layers::Linear<1>;
  internal::GradientBuilder builder;
  std::valarray<float> parameters = {1, 2, 3, 4, 5, 6, 7};
  model.SetParameters(parameters);
  auto result = model.infer(&builder, {2});
  EXPECT_THAT(result, ::testing::ElementsAre(87));
  std::valarray<float> gradients = builder.GetParameterGradients(&model, {10});
  EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
              ::testing::ElementsAre(100, 50, 120, 60, 40, 100, 10));
}

}  // namespace

}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}