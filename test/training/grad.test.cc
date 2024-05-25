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
#include "uchen/layers.h"
#include "uchen/parameters.h"
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

using ::uchen::testing::EqValarray;

TEST(GradTest, Grad) {
  auto model =
      layers::Input<Vector<float, 1>> | layers::Linear<1>;  // y = 2x + 1
  ModelParameters parameters(&model, {1, 1});
  std::vector<std::pair<const Vector<float, 1>, const Vector<float, 1>>> arr = {
      std::make_pair<Vector<float, 1>, Vector<float, 1>>({2}, {5}),
  };
  GradientDescent gd(&model, arr, 1);
  gd.set_parameters({&model, {1, 1}});
  EXPECT_FLOAT_EQ(gd.Step(arr, 0.1), 0);
  EXPECT_THAT(gd.parameters().data(), ::testing::ElementsAre(1.4, 1.8));
  EXPECT_THAT(model({2}, gd.parameters()),
              EqValarray(std::valarray<float>{5.f}));
  EXPECT_FLOAT_EQ(gd.Step(arr, 0.1), 0);
  EXPECT_THAT(gd.parameters(), ::testing::ElementsAre(1.4, 1.8));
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
  EXPECT_NEAR(loss_fn(result, {2, 3, 4}), 0.666, 0.001);
  std::valarray<float> gradients =
      backpass(loss_fn.gradient(result, {2, 3, 4})).parameter_gradients;
  EXPECT_THAT(std::vector({gradients[1], gradients[4], gradients[7]}),
              ::testing::ElementsAre(0, 0, 0));
}

}  // namespace

}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}