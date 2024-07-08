#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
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
#include "uchen/training/model_gradients.h"
#include "uchen/training/training.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

TEST(GradTest, Grad) {
  auto model =
      layers::Input<Vector<float, 1>> | layers::Linear<1>;  // y = 2x + 1
  TrainingData<Vector<float, 1>, Vector<float, 1>> arr = {
      {{0}, {1}},
      {{1}, {3}},
      {{2}, {5}},
  };
  Training training(&model, {-2.f, 2});
  EXPECT_EQ(training.Loss(arr), 9);
  training = training.Generation(arr, 0.1);
  EXPECT_THAT(training.parameters(), ::testing::ElementsAre(-1.4, 2.6));
  EXPECT_NEAR(training.Loss(arr), 3.48, 0.001);
}

TEST(GradTest, GradientCalculator) {
  Model m = layers::Input<Vector<_Float16, 2>> | layers::Linear<3>;
  ModelParameters parameters(&m, 1);
  EXPECT_THAT(m({.5, 1.5}, parameters), ::testing::ElementsAre(3, 3, 3));
  SquaredLoss<_Float16, 3> loss_fn;
  Vector<_Float16, 2> input = {.5f, 1.5f};
  ForwardPassResult fp(&m, input, parameters);
  EXPECT_THAT(fp.result(), ::testing::ElementsAre(3, 3, 3));
  EXPECT_NEAR(loss_fn.Loss(fp.result(), {2, 3, 4}), 0.666, 0.001);
  Vector loss_gradients = loss_fn.Gradient(fp.result(), {2, 3, 4});
  auto gradients = fp.CalculateParameterGradients(loss_gradients).second;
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