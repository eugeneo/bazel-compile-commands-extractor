#include "uchen/training/grad.h"

#include <array>
#include <cstddef>
#include <span>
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
#include "uchen/training/backprop.h"
#include "uchen/training/loss.h"

namespace uchen::training::testing {

namespace {

using ::uchen::testing::EqValarray;

TEST(GradTest, Grad) {
  auto model = layers::SimpleInput<float, 1> | layers::Linear<1>;  // y = 2x + 1
  SquaredLoss loss_fn;
  model.SetParameters({1, 1});
  GradientDescent gd(&model, &loss_fn, {{{2}, {5}}}, 1);
  EXPECT_FLOAT_EQ(gd.Generation(0.1), 4);
  EXPECT_THAT(model.GetParameters(),
              EqValarray(std::valarray<float>({1.8, 1.4})));
  EXPECT_THAT(model({2}), EqValarray(std::valarray<float>{5.f}));
  EXPECT_FLOAT_EQ(gd.Generation(0.1), 0);
  EXPECT_THAT(model.GetParameters(),
              EqValarray(std::valarray<float>({1.8, 1.4})));
}

TEST(GradTest, GradientCalculator) {
  Model m = layers::SimpleInput<_Float16, 2> | layers::Linear<3>;
  m.SetParameters({1, 1, 1, 1, 1, 1, 1, 1, 1});
  EXPECT_THAT(m({.5, 1.5}), ::testing::ElementsAre(3, 3, 3));
  SquaredLoss loss_fn;
  ModelGradientCalculator evaluator{&m};
  auto [result, backpass] = evaluator.ForwardPass({.5f, 1.5f});
  EXPECT_THAT(result, ::testing::ElementsAre(3, 3, 3));
  EXPECT_FLOAT_EQ(loss_fn(result, {2, 3, 4}), 0.66650391);
  std::valarray<float> gradients =
      backpass(loss_fn.gradient(result, {2, 3, 4})).parameter_gradients;
  EXPECT_THAT(std::vector(&gradients[3], &gradients[6]),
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