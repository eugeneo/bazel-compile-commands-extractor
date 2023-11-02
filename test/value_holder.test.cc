#include "uchen/value_holder.h"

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

namespace uchen {
namespace {

TEST(ValueHolderTest, SingleDimension) {
  internal::ValueHolder<float, 4> holder({1, 2, 3, 4, 5});
  holder[0] = 42;
  EXPECT_EQ(holder[0], 42);
  EXPECT_EQ(holder[1], 2);
  EXPECT_EQ(holder[2], 3);
}

TEST(ValueHolderTest, ThreeDimensions) {
  internal::ValueHolder<float, 2, 3, 4> holder = {{{29, 3}, {4, 42}}, {{5}}};
  holder[1][2][3] = 88;
  std::map<std::array<size_t, 3>, float> expected = {
      {{{0, 0, 0}}, 29}, {{{0, 0, 1}}, 3},  {{{0, 1, 0}}, 4},
      {{{1, 0, 0}}, 5},  {{{0, 1, 1}}, 42}, {{1, 2, 3}, 88}};
  for (size_t i = 0; i < 2; ++i) {
    for (size_t j = 0; j < 3; ++j) {
      for (size_t k = 0; k < 4; ++k) {
        std::array<size_t, 3> index = {i, j, k};
        EXPECT_EQ(holder[i][j][k], expected[index])
            << absl::StreamFormat("(%ld, %ld, %ld)", i, j, k);
      }
    }
  }
}

TEST(ValueHolderTest, TwoDimensions) {
  internal::ValueHolder<int, 2, 3> holder = {{{1, 2, 3}, {4, 5, 6}}};
  auto t = Transpose2d(holder);
  for (size_t i = 0; i < 2; i++) {
    for (size_t j = 0; j < 3; j++) {
      EXPECT_EQ(holder[i][j], t[j][i]);
    }
  }
  t[1][0] = 24;
  EXPECT_EQ(holder[0][1], 24);
}

TEST(ValueHolderTest, InitFunction) {
  auto tensor = internal::MakeTensor<int, 2, 3>(
      [](const auto& index) { return index[0] * 3 + index[1]; });
  EXPECT_EQ(tensor[0][0], 0);
  EXPECT_EQ(tensor[0][1], 1);
  EXPECT_EQ(tensor[0][2], 2);
  EXPECT_EQ(tensor[1][0], 3);
  EXPECT_EQ(tensor[1][1], 4);
  EXPECT_EQ(tensor[1][2], 5);
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}