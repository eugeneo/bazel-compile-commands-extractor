#include "uchen/operations.h"

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/extras.h"
#include "uchen/tensor.h"

namespace uchen {
namespace {
TEST(OperationsTest, Flatten) {
  auto v = MakeTensor<float, 2, 3>({{1, 2, 3}, {4, 5, 6}});
  auto flat = Flatten(v);
  EXPECT_EQ(flat.size(), 6);
  for (size_t i = 0; i < flat.size(); i++) {
    EXPECT_EQ(flat[i], i + 1) << "i = " << i;
  }
  flat[4] = 42;
  EXPECT_EQ(v[1][1], 42);
}

TEST(OperationsTest, Transpose) {
  auto v = MakeTensor<float, 2, 3>({{1, 2, 3}, {4, 5, 6}});
  auto t = Transpose(v);
  EXPECT_EQ(t.size(), 3);
  for (size_t i = 0; i < t.size(); i++) {
    EXPECT_EQ(t[i].size(), 2);
    for (size_t j = 0; j < t[i].size(); j++) {
      EXPECT_EQ(t[i][j], v[j][i]) << absl::StrFormat("[%d, %d]", i, j);
    }
  }
  t[2][1] = 42;
  EXPECT_EQ(v[1][2], 42);
}

TEST(OperationsTest, FlattenTranspose) {
  auto v = MakeTensor<float, 2, 3>({{1, 2, 3}, {4, 5, 6}});
  auto r = Flatten(Transpose(v));
  EXPECT_EQ(r.size(), 6);
  EXPECT_EQ(r[0], 1);
  EXPECT_EQ(r[1], 4);
  EXPECT_EQ(r[2], 2);
  EXPECT_EQ(r[3], 5);
  EXPECT_EQ(r[4], 3);
  EXPECT_EQ(r[5], 6);
  r[1] = 42;
  EXPECT_EQ(v[1][0], 42);
}

TEST(OperationsTest, IterateTransposed) {
  Tensor<int, 2, 3> t = extras::Generate<int, 2, 3>(
      [](const Index<2, 3>& ind) { return ind.absolute_index() + 1; });
  auto transposed = Transpose(t);
  EXPECT_THAT(std::vector<int>(transposed.begin(), transposed.end()),
              testing::ElementsAre(1, 4, 2, 5, 3, 6));
}

TEST(OperationsTest, IterateFlatten) {
  Tensor<int, 2, 3> t = extras::Generate<int, 2, 3>(
      [](const Index<2, 3>& ind) { return ind.absolute_index() + 1; });
  auto flattened = Flatten(t);
  EXPECT_THAT(std::vector<int>(flattened.begin(), flattened.end()),
              testing::ElementsAre(1, 2, 3, 4, 5, 6));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}