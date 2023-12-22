#include "uchen/training/loss.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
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

namespace uchen::training::testing {

namespace {

TEST(SquaredLoss, Forward) {
  auto result =
      SquaredLoss<float>()(Vector<float, 3>({-1.5, 0, 2.5}), {0.5, 1, 2});
  EXPECT_FLOAT_EQ(result, (4 + 1 + 0.25) / 3);
}

TEST(SquaredLoss, Backward) {
  auto result = SquaredLoss<float>().gradient<float, 4>({-1.5, 0, 2.5, 0},
                                                        {0.5, 1, 2, 0});
  EXPECT_THAT(result, ::uchen::testing::EqValarray(
                          std::valarray<float>{1, 0.5, -0.25, 0}));
}

TEST(CrossEntropy, Case1) {
  CrossEntropy loss;
  CategoricalResult<float, std::string, 2> result = {std::make_pair("a", 0.5),
                                                     std::make_pair("b", 0.5)};
  EXPECT_FLOAT_EQ(loss(result, "a"), 0.693147);
  auto gradients = loss.gradient(result, "a");
  EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
              ::testing::ElementsAre(-0.5, 0.5));
}

TEST(CrossEntropy, Case2) {
  Categories<float, std::string, 4> cats({"a", "b", "c", "d"});
  CrossEntropy loss;
  CategoricalResult<float, std::string, 4> arg = {
      {{"a", 0}, {"b", 0}, {"c", 1}, {"d", 0}}};
  EXPECT_FLOAT_EQ(loss(arg, "b"), 1.7436684);
  auto loss_gradient = loss.gradient(arg, "b");
  EXPECT_THAT(std::vector(std::begin(loss_gradient), std::end(loss_gradient)),
              ::testing::ElementsAre(0.174877703, -0.825122297, 0.47536689,
                                     0.174877703));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}