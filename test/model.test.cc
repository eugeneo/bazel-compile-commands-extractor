#include "uchen/model.h"

#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "test/uchen_test_lib.h"
#include "uchen/extras.h"
#include "uchen/linear.h"
#include "uchen/loss.h"
#include "uchen/multiplication.h"
#include "uchen/nonlinear.h"
#include "uchen/tensor.h"

namespace uchen::testing {
namespace {

TEST(ModelTest, LinearRegressionInference) {
  auto input = MakeTensor<int, 3>({2, 3, 4});
  std::array p = {1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11};
  std::span parameters(p.begin(), p.end());
  using m1 = Linear<int, InputLayer<int, 3>>;
  static_assert(m1::ParameterCount == 4);
  EXPECT_EQ(m1::eval(input, parameters), 4);
  using m2 = Linear<int, InputLayer<int, 3>, 2>;
  auto expected = MakeTensor<int, 2>({15, -25});
  EXPECT_THAT(m2::eval(input, std::span(parameters)), EqualsTensor(expected));
  using m3 = Linear<int, Relu<int, m2>>;
  EXPECT_EQ(m3::ParameterCount, 11);
  EXPECT_THAT(m3::eval(input, std::span(parameters)), 146);
}

TEST(ModelTest, Relu) {
  auto input = MakeTensor<int, 5>({1, -1, 0, -100, 200});
  using M = Relu<int, InputLayer<int, 5>>;
  EXPECT_THAT(M::eval(input, std::span<int>{}),
              EqualsTensor(MakeTensor<int, 5>({1, 0, 0, 0, 200})));
}

TEST(ModelTest, SquaredLoss) {
  EXPECT_EQ(SquaredLoss::apply(0, 5), 25);
  EXPECT_EQ(SquaredLoss::apply(5.f, 0.f), 25);
  EXPECT_EQ(SquaredLoss::apply(5, 5), 0);
  EXPECT_EQ(SquaredLoss::apply(-5, 0), 25);
}

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}