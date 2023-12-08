#include "uchen/linear.h"

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/backprop.h"

namespace uchen {
namespace {

TEST(Linear, ThreeInputsOneOutputOneBatch) {
  auto result = Linear<float, 3, 1>::Fn({1, -2, 3}, {-1, 2, -3, 4});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(Linear, ThreeInputsOneOutputTwoBatches) {
  auto result = Linear<float, 3, 1>::Fn({1, -2, 3, -4, 5, -6}, {-1, 2, -3, 4});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 9 + 4, 4 + 10 + 18 + 4));
}

TEST(Linear, TwoInputsThreeOutputsOneBatch) {
  auto result =
      Linear<float, 2, 3>::Fn({1, -2}, {-1, 2, -3, -4, 5, -6, 7, -8, 9});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(Linear, TwoInputsThreeOutputsTwoBatches) {
  auto result =
      Linear<float, 2, 3>::Fn({1, -2, 3, -4}, {-1, 2, -3, -4, 5, -6, 7, -8, 9});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-8, -20, 32, -14, -38, 62));
}

TEST(LinearGradients, ParameterGradients) {
  auto result = Backprop<Linear<float, 2, 3>>::ParameterGradients(
      {1, -2, 3, -4}, {0.1, -0.2, 0.3, -0.4, 0.5, -0.6});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1.1, 1.4, -0.3, 1.3, -1.6, 0.3, -1.5,
                                     1.80000007, -0.3));
}

TEST(LinearGradients, ParameterGradientsOneToOne) {
  auto result = Backprop<Linear<float, 1, 1>>::ParameterGradients({5}, {5});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(LinearGradients, InputGradientsOneToOne) {
  auto result =
      Backprop<Linear<float, 1, 1>>::InputGradients({3}, {5, 100}, {5});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(LinearGradients, InputGradients) {
  auto result = Backprop<Linear<float, 2, 3>>::InputGradients(
      {}, {-1, 2, -3, -4, 5, -6, 7, -8, 9}, {0.1, -0.2, 0.3, -0.4, 0.5, -0.6});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4, 0.4 - 2 - 4.2,
                                     -0.8 + 2.5 + 4.8));
}

TEST(Relu, TenElements) {
  auto result = Relu<float, 10>::Fn({-1, 2, -3, 4, -5, 6, -7, 8, -9, 10}, {});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
}

TEST(Relu, BackpropInputs) {
  auto result = Backprop<Relu<float, 10>>::InputGradients(
      {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10}, {},
      {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  result = Backprop<Relu<float, 10>>::ParameterGradients({1, 2}, {3, 4});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::IsEmpty());
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}