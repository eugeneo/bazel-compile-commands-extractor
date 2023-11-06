#include "uchen/index.h"

#include <bits/ranges_algobase.h>

#include <array>
#include <cstddef>
#include <ranges>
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

TEST(IndexTest, Simple) {
  Index<4, 5, 6> index(2, 3, 5);
  EXPECT_EQ(index[0], 2);
  EXPECT_EQ(index[1], 3);
  EXPECT_EQ(index[2], 5);
  EXPECT_EQ(index.absolute_index(), 83);
}

TEST(IndexTest, IncrementDecrement) {
  Index<4, 5, 6> index(2, 3, 5);
  EXPECT_EQ(index.absolute_index(), 83);
  ++index[0];
  EXPECT_EQ(index.absolute_index(), 113);
  -- --index[0];
  EXPECT_EQ(index.absolute_index(), 53);
}

TEST(IndexTest, IndexFromAbsolute) {
  auto index = IndexFromAbsolute<4, 5, 6>(37);
  Index<4, 5, 6> expected(1, 1, 1);
  EXPECT_EQ(index, expected);
}

TEST(IndexTest, Transpose2d) {
  Index<4, 5> index(2, 3);
  EXPECT_EQ(Transpose2d(index), decltype(Transpose2d(index))(3, 2));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}