#include <coroutine>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <valarray>
#include <vector>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "uchen/grad.h"
#include "uchen/loss.h"
#include "uchen/v2.h"

namespace uchen::testing {
namespace {

// TEST(GradientDescentTest, LinearRegression) {
//   auto model = layer::TensorInput<float, 1> | layer::Linear<2> | layer::Relu
//   |
//                layer::Linear<1>;

//   GradientDescent gd(model, loss::SquaredLoss<float>, 0.01);
//   gd.SetTrainingData({{MakeTensor<float, 1>({5}), 10},
//                       {MakeTensor<float, 1>({10}), 20},
//                       {MakeTensor<float, 1>({15}), 10}});
//   // for (auto [loss, iteration] : gd.Train(0.0001)) {
//   //   std::ostringstream ss;
//   //   ss << "{";
//   //   bool first = true;
//   //   for (auto& p : gd.ParameterValues()) {
//   //     if (!first) {
//   //       ss << ", ";
//   //     }
//   //     ss << p;
//   //     first = false;
//   //   }
//   //   ss << "}";
//   //   LOG(INFO) << "Iteration " << iteration << ": loss = " << loss
//   //             << " params = " << ss.str();
//   //   ASSERT_LT(iteration, 500);
//   // }
//   // ASSERT_FALSE(true);
// }

TEST(GradientDescentTest, TwoXPlusOne) {
  auto model = v2::layers::SimpleInput<float, 1> | v2::layers::Linear<1>;

  GradientDescent gd(model, loss::SquaredLoss<float>, 0.01);
  gd.SetTrainingData({{{2}, {5}}, {{10}, {21}}});

  for (auto [loss, iteration] : gd.Train(0.0001)) {
    LOG(INFO) << "Iteration " << iteration << ": loss = " << loss;
    ASSERT_LT(iteration, 500);
  }

  auto parameters = gd.ParameterValues();
  EXPECT_NEAR(parameters[0], 2, 0.05);
  EXPECT_NEAR(parameters[1], 1, 0.15);
  auto r = model({7}, parameters);
  EXPECT_NEAR(r[0], 15, 0.07);
}

// TEST(GradientDescentTest, TwentyMinus5x) {
//   constexpr auto model = layer::TensorInput<float, 1> | layer::Linear<1>;

//   GradientDescent gd(model, loss::SquaredLoss<float>, 0.1);

//   gd.SetTrainingData({{MakeTensor<float, 1>({2}), 10},
//                       {MakeTensor<float, 1>({1}), 15},
//                       {MakeTensor<float, 1>({4}), 0}});

//   for (auto [loss, iteration] : gd.Train(0.0001)) {
//     ASSERT_LT(iteration, 500);
//   }

//   auto parameters = gd.ParameterValues();
//   EXPECT_NEAR(parameters[0], 20, 0.15);
//   EXPECT_NEAR(parameters[1], -5, 0.05);
//   float r = model(MakeTensor<float, 1>({7}), &parameters);
//   EXPECT_NEAR(r, -15, 0.05);
// }

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}