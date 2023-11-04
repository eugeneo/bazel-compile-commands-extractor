#include "uchen/index.h"

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "absl/log/check.h"
#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace uchen {
namespace {

TEST(IndexTest, Comparison) {
  Index<4, 5, 6> index({2, 3, 5});
  EXPECT_EQ(index[0], 2);
  EXPECT_EQ(index[1], 3);
  EXPECT_EQ(index[2], 5);
  EXPECT_EQ(index.absolute_index(), 83);
}

TEST(IndexTest, IncrementDecrement) {
  Index<4, 5, 6> index({2, 3, 5});
  EXPECT_EQ(index.absolute_index(), 83);
  ++index[0];
  EXPECT_EQ(index.absolute_index(), 113);
  -- --index[0];
  EXPECT_EQ(index.absolute_index(), 53);
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}