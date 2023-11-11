#include "uchen/index.h"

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

size_t TakesIndex(Index<4, 5, 6> index) { return index.absolute_index(); }

TEST(IndexTest, Simple) {
  Index<4, 5, 6> index(2, 3, 5);
  EXPECT_EQ(index[0], 2);
  EXPECT_EQ(index[1], 3);
  EXPECT_EQ(index[2], 5);
  EXPECT_EQ(index.absolute_index(), 83);
}

TEST(IndexTest, DecrementIndex) {
  using Index = Index<4, 5, 6>;
  Index index(3, 2, 1);
  EXPECT_EQ(--index, Index(3, 2, 0));
  EXPECT_EQ(index--, Index(3, 2, 0));
  EXPECT_EQ(index, Index(3, 1, 5));
}

TEST(IndexTest, IncrementIndex) {
  using Index = Index<4, 5, 6>;
  Index index(2, 3, 4);
  EXPECT_EQ(++index, Index(2, 3, 5));
  EXPECT_EQ(index++, Index(2, 3, 5));
  EXPECT_EQ(index, Index(2, 4, 0));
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

TEST(IndexTest, IsEnd) {
  using Ind = Index<1, 2, 3>;
  EXPECT_FALSE(Ind(0, 1, 2).is_end());
  EXPECT_TRUE(Ind(0, 1, 3).is_end());
}

TEST(IndexTest, InitializerList) {
  Index<4, 5, 6> index = {2, 3, 5};
  EXPECT_EQ(index.absolute_index(), 83);
  EXPECT_EQ(TakesIndex({2, 3, 4}), 82);
}

TEST(IndexTest, Add) {
  using Ind = Index<10, 10, 10>;
  EXPECT_EQ(Ind(1, 2, 3) + 222, Ind(3, 4, 5));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}