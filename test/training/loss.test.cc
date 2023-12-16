#include "uchen/training/loss.h"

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
#include "test/test_lib.h"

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

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}