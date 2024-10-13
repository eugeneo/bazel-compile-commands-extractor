#include <cstdio>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep

#include "test/math/matrix-utils.h"
#include "uchen/math/matrix.h"

namespace uchen::math::testing {
namespace {

TEST(MatrixAddTest, AddAssign) {
  Matrix m1 = numbers<2, 3>();
  Matrix m3 = numbers<3, 2>();
  m1 += m3.transposed();
  EXPECT_THAT(m1, ::testing::ElementsAre(0, 3, 6, 4, 7, 10));
}

TEST(MatrixAddTest, Add) {
  Matrix m1 = numbers<2, 3>();
  Matrix m3 = numbers<3, 2>();
  RowMatrix<2, 3> matrix = m1 + m3.transposed();
  EXPECT_THAT(matrix, ::testing::ElementsAre(0, 3, 6, 4, 7, 10));
}

TEST(MatrixAddTest, Add4) {
  Matrix m1 = numbers<2, 3, false>();
  Matrix m3 = numbers<3, 2, false>();
  ColumnMatrix<2, 3> matrix = m1 + m3.transposed() + m1 + m3.transposed();
  EXPECT_THAT(matrix, ::testing::ElementsAre(0, 6, 12, 8, 14, 20));
}

TEST(MatrixAddTest, AddAssign3) {
  Matrix m1 = numbers<2, 3, false>();
  Matrix m3 = numbers<3, 2, false>();
  m1 += m3.transposed() + m1 + m3.transposed();
  EXPECT_THAT(m1, ::testing::ElementsAre(0, 6, 12, 8, 14, 20));
}

TEST(MatrixAddTest, Brackets) {
  Matrix m1 = numbers<2, 3, false>();
  Matrix m3 = numbers<3, 2, false>();
  ColumnMatrix<2, 3> matrix = (m1 + m3.transposed()) + (m1 - m3.transposed());
  EXPECT_THAT(matrix, ::testing::ElementsAre(0, 2, 4, 6, 8, 10));
}

TEST(MatrixAddTest, SubAssign) {
  Matrix m1 = numbers<2, 3, false>();
  Matrix m3 = numbers<3, 2, false>();
  m1 -= m1 - m3.transposed();
  EXPECT_EQ(m1, m3.transposed());
}

TEST(MatrixAddTest, ScalarMulAssign) {
  Matrix m1 = numbers<2, 3, false>();
  m1 *= 5;
  EXPECT_THAT(m1, ::testing::ElementsAre(0, 5, 10, 15, 20, 25));
}

TEST(MatrixAddTest, Mul) {
  Matrix m1 = numbers<2, 3, false>();
  Matrix m3 = numbers<3, 2, false>();
  ColumnMatrix<2, 3> matrix = 2 * (m1 - m3.transposed()) * 5;
  EXPECT_THAT(matrix, ::testing::ElementsAre(0, -10, -20, 20, 10, 0));
}

TEST(MatrixAddTest, DivAssign) {
  Matrix m1 = numbers<2, 3, false>();
  m1 /= 2;
  EXPECT_THAT(m1, ::testing::ElementsAre(0, .5, 1, 1.5, 2, 2.5));
}

}  // namespace
}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}