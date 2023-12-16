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

namespace uchen {
namespace {

TEST(Linear, ThreeInputsOneOutputOneBatch) {
  Linear<float, 3, 1> model;
  model.SetParameters({-1, 2, -3, 4});
  EXPECT_THAT(model({1, -2, 3}), ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(Linear, TwoInputsThreeOutputsOneBatch) {
  Linear<float, 2, 3> model;
  model.SetParameters({-1, 2, -3, -4, 5, -6, 7, -8, 9});
  EXPECT_THAT(model({1, -2}),
              ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(Relu, TenElements) {
  auto result =
      Relu<float, 10>()(Vector<float, 10>{-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  EXPECT_THAT(result, ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}