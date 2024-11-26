#include "uchen/math/matrix.h"

#include <sys/stat.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <iterator>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep
#include "absl/strings/str_cat.h"

#include "gmock/gmock.h"

namespace uchen::math::testing {

namespace {

TEST(RowWiseMatrixTest, DefaultConstructor) {
  constexpr RowMajorMatrix<3, 4> m(
      std::array<float, 12>{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1});
  EXPECT_THAT(m, ::testing::ElementsAre(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1));
}

TEST(RowWiseMatrixTest, StrCat) {
  std::array<float, 80> data;
  data.fill(1);
  RowMajorMatrix<20, 4> m(std::move(data));
  static_assert(std::random_access_iterator<decltype(m.begin())>);
  std::string s = absl::StrCat(m);
  EXPECT_EQ(s, "(20,4){1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,...}");
}

TEST(FnMatrixTest, Basics) {
  auto m = MakeMatrix<3, 2>(
      +[](uint32_t r, uint32_t c) { return static_cast<float>(r * 10 + c); });
  static_assert(std::bidirectional_iterator<decltype(m.begin())>);
  EXPECT_EQ(m.GetRowMajor(0), 0);
  EXPECT_EQ(m.GetRowMajor(1), 1);
  EXPECT_EQ(m.GetRowMajor(2), 10);
  EXPECT_EQ(m.GetRowMajor(5), 21);
  EXPECT_THAT(m, ::testing::ElementsAre(0, 1, 10, 11, 20, 21));
  EXPECT_EQ(absl::StrCat(m), "(3,2){0,1,10,11,20,21}");
}

TEST(RowWiseMatrixTest, AssignRowMatrix) {
  RowMajorMatrix<2, 3> a(std::array<float, 6>{1, 2, 3, 4, 5, 6});
  RowMajorMatrix<2, 3> b = a;
  EXPECT_THAT(b, ::testing::ElementsAre(1, 2, 3, 4, 5, 6));
}

TEST(RowWiseMatrixTest, AssignFnMatrix) {
  auto a = MakeMatrix<2, 3>(
      +[](uint32_t r, uint32_t c) { return static_cast<float>(r * 10 + c); });
  RowMajorMatrix<2, 3> b = a;
  EXPECT_THAT(b, ::testing::ElementsAre(0, 1, 2, 10, 11, 12));
}

TEST(RowWiseMatrixTest, AssignOps) {
  RowMajorMatrix<2, 3> a(std::array<float, 6>{1, 2, 3, 4, 5, 6});
  RowMajorMatrix<2, 3> b(std::array<float, 6>{10, 20, 30, 40, 50, 60});
  a += b;
  EXPECT_THAT(a, ::testing::ElementsAre(11, 22, 33, 44, 55, 66));
  a -= MakeMatrix<2, 3>(
      +[](uint32_t r, uint32_t c) { return static_cast<float>(r * 10 + c); });
  EXPECT_THAT(a, ::testing::ElementsAre(11, 21, 31, 34, 44, 54));
  a *= 4;
  EXPECT_THAT(a, ::testing::ElementsAre(44, 84, 124, 136, 176, 216));
  a /= 2;
  EXPECT_THAT(a, ::testing::ElementsAre(22, 42, 62, 68, 88, 108));
}

TEST(RowWiseMatrixTest, AssignToFn) {
  std::array<float, 6> data;
  auto a = MakeMatrix<3, 2>([&](size_t i) -> float& { return data[i]; });
  a = MakeMatrix<3, 2>([](size_t i) -> float { return i; });
  EXPECT_THAT(data, ::testing::ElementsAre(0, 1, 2, 3, 4, 5));
}

TEST(RowWiseMatrixTest, AssignToIterator) {
  RowMajorMatrix<3, 2> a(std::array<float, 6>{1, 2, 3, 4, 5, 6});
  *a.begin() = 10;
  EXPECT_THAT(a, ::testing::ElementsAre(10, 2, 3, 4, 5, 6));
}

TEST(Concepts, Iterable) { static_assert(Iterable<std::array<float, 3>>); }

}  // namespace

}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}