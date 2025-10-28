#include "uchen/training/training_pass.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "gmock/gmock.h"
#include "uchen/layers.h"
#include "uchen/linear.h"
#include "uchen/parameters.h"
#include "uchen/training/loss.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

TEST(TrainingPassTest, Basic) {
  Model model =
      Model<Linear<Vector<float, 1>, 2>>() | layers::Relu | layers::Linear<1>;
  Vector<float, 1> input(2);
  uchen::training::TrainingPass forward_pass(
      input,
      ModelParameters<decltype(model)>{&model, {1, -1, 1, -1, -3, 3, -3}},
      SquaredLoss{});
  auto [loss, input_gradients, parameter_gradients] =
      forward_pass.BackPass(Vector<float, 1>{-1});
  EXPECT_NEAR(loss, 49, .1);
  EXPECT_THAT(forward_pass.result(), ::testing::ElementsAre(6));
  EXPECT_THAT(parameter_gradients,
              ::testing::ElementsAre(42, 0, 84, 0, 14, 42, 0));
  EXPECT_THAT(input_gradients, ::testing::ElementsAre(42));
}

TEST(TrainingPassTest, GradientCalculator) {
  Model m = layers::Input<Vector<float, 2>> | layers::Linear<3>;
  ModelParameters parameters(&m, 1);
  EXPECT_THAT(m({.5, 1.5}, parameters), ::testing::ElementsAre(3, 3, 3));
  SquaredLoss loss_fn;
  Vector<float, 2> input = {.5f, 1.5f};
  TrainingPass fp(input, parameters, loss_fn);
  auto [loss, input_gradients, parameter_gradients] =
      fp.BackPass(Vector<float, 3>{2, 3, 4});

  EXPECT_THAT(fp.result(), ::testing::ElementsAre(3, 3, 3));
  EXPECT_NEAR(loss, 0.666, 0.001);
  EXPECT_THAT(std::vector({parameter_gradients[1], parameter_gradients[4],
                           parameter_gradients[7]}),
              ::testing::Each(0));
  EXPECT_THAT(input_gradients, ::testing::ElementsAre(0, 0));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}