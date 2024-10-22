#include <cstdio>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep

#include "gmock/gmock.h"
#include "test/math/matrix-utils.h"
#include "uchen/math/matrix.h"

namespace uchen::math::testing {

namespace {

TEST(Matrix2Test, Add) {
  ColumnMatrix<2, 3> m = numbers<2, 3>() * 2;
  std::vector<float> v;
  for (float f : m) {
    v.push_back(f);
  }
  EXPECT_THAT(v, ::testing::ElementsAre(0, 2, 4, 6, 8, 10));
}

}  // namespace

}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}