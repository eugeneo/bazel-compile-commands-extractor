#include <cstddef>
#include <limits>
#include <numeric>
#include <valarray>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "test/uchen_test_lib.h"
#include "uchen/grad.h"
#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/model.h"
#include "uchen/multiplication.h"
#include "uchen/nonlinear.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

// TEST(GradientDescentTest, LinearRegression) {
//   using m3 = Linear<float, Relu<float, Linear<float, InputLayer<float, 3>,
//   2>>>; static_assert(std::is_same_v<m3::Output, float>);
//   GradientDescent<float, m3, SquaredLoss> gd(
//       {{MakeTensor<float, 3>({2, -3, 4}), 10}});
//   gd.SetParameterValues(
//       std::array<float, 11>({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}));
//   constexpr float target_loss = 0.1;
//   constexpr float learning_rate = 0.01;
//   constexpr size_t max_iterations = 5;
//   size_t iteration = 0;
//   for (float loss = FLT_MAX; loss > target_loss;
//        loss = gd.Step(learning_rate)) {
//     ASSERT_LT(++iteration, max_iterations);
//     gd.Explain();
//   }
// }

TEST(GradientDescentTest, TwoXPlusOne) {
  using m1 = Linear<float, InputLayer<float, 1>>;
  GradientDescent<float, m1, SquaredLoss> gd(
      {{MakeTensor<float, 1>({2}), 5}, {MakeTensor<float, 1>({10}), 21}});
  gd.SetParameterValues(std::array<float, 2>({0, 0}));
  constexpr float target_loss = 0.0001;
  constexpr float learning_rate = 0.01;
  constexpr size_t max_iterations = 500;
  size_t iteration = 0;
  for (float loss = std::numeric_limits<float>::max(); loss > target_loss;
       loss = gd.Step(learning_rate)) {
    ASSERT_LT(++iteration, max_iterations);
  }
  std::valarray<float> parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 1, 0.1);
  EXPECT_NEAR(parameters[1], 2, 0.05);
  float r = m1::eval(MakeTensor<float, 1>({7}), &parameters);
  EXPECT_NEAR(r, 15, 0.05);
}

TEST(GradientDescentTest, TwentyMinus5x) {
  using m1 = Linear<float, InputLayer<float, 1>>;
  GradientDescent<float, m1, SquaredLoss> gd({{MakeTensor<float, 1>({2}), 10},
                                              {MakeTensor<float, 1>({1}), 15},
                                              {MakeTensor<float, 1>({4}), 0}});
  constexpr float target_loss = 0.0001;
  constexpr float learning_rate = 0.1;
  constexpr size_t max_iterations = 500;
  size_t iteration = 0;
  for (float loss = std::numeric_limits<float>::max(); loss > target_loss;
       loss = gd.Step(learning_rate)) {
    ASSERT_LT(++iteration, max_iterations);
  }
  std::valarray<float> parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 20, 0.05);
  EXPECT_NEAR(parameters[1], -5, 0.05);
  float r = m1::eval(MakeTensor<float, 1>({7}), &parameters);
  EXPECT_NEAR(r, -15, 0.05);
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}