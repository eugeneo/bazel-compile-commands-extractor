#include "uchen/math/softmax.h"

#include <array>
#include <cstddef>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/math/matrix.h"

namespace uchen::math::testing {
namespace {

TEST(SoftmaxTest, SingleColumn) {
  auto m = FnMatrix<16, 1>(
      +[](uint32_t r, uint32_t c) { return 1.f + static_cast<float>(r == 4); });
  ColumnMajorMatrix<16, 1> s = Softmax(m);
  std::array<float, 16> expected;
  expected.fill(0.0564389);
  expected[4] = 0.153417;
  size_t i = 0;
  for (auto it1 = s.begin_across(), it2 = expected.begin();
       it1 != s.end_across(); ++it1, ++it2) {
    EXPECT_NEAR(*it1, *it2, 1e-3) << "element #" << i;
    ++i;
  }
}

TEST(SoftmaxTest, ThirtyOneByThirtyOneColumn) {
  constexpr size_t N = 31;
  ColumnMajorMatrix<N, N> m = FnMatrix<N, N>(
      +[](uint32_t r, uint32_t c) { return 1.f + static_cast<float>(r == c); });
  ColumnMajorMatrix<N, N> s = Softmax(m);
  std::array<float, N * N> expected;
  expected.fill(0.03f);
  for (size_t i = 0; i < N; ++i) {
    expected[i * N + i] = 0.083f;
  }
  auto it = s.begin_across();
  for (size_t c = 0; c < N; ++c) {
    for (size_t r = 0; r < N; ++r) {
      EXPECT_NEAR(*it++, expected[c * N + r], 1e-3)
          << "element " << r << ", " << c;
    }
  }
}

TEST(SoftmaxTest, ThirtyOneByThirtyOneRow) {
  constexpr size_t N = 31;
  RowMajorMatrix<N, N> m = FnMatrix<N, N>(
      +[](uint32_t r, uint32_t c) { return 1.f + static_cast<float>(r == c); });
  RowMajorMatrix<N, N> s = Softmax(m);
  std::array<float, N * N> expected;
  expected.fill(0.03f);
  for (size_t i = 0; i < N; ++i) {
    expected[i * N + i] = 0.083f;
  }
  auto it = s.begin_across();
  for (size_t c = 0; c < N; ++c) {
    for (size_t r = 0; r < N; ++r) {
      EXPECT_NEAR(*it++, expected[c * N + r], 1e-3)
          << "element " << r << ", " << c;
    }
  }
}

TEST(SoftmaxTest, ThirtyOneByThirtyOneDiff) {
  constexpr size_t N = 31;
  ColumnMajorMatrix<N, N> m = FnMatrix<N, N>(
      +[](uint32_t r, uint32_t c) { return 1.f + static_cast<float>(r == c); });
  RowMajorMatrix<N, N> s = Softmax(m);
  std::array<float, N * N> expected;
  expected.fill(0.03f);
  for (size_t i = 0; i < N; ++i) {
    expected[i * N + i] = 0.083f;
  }
  auto it = s.begin_across();
  for (size_t c = 0; c < N; ++c) {
    for (size_t r = 0; r < N; ++r) {
      EXPECT_NEAR(*it++, expected[c * N + r], 1e-3)
          << "element " << r << ", " << c;
    }
  }
}

TEST(SoftmaxTest, ThirtyOneByThirtyOneFromFn) {
  constexpr size_t N = 31;
  auto m = FnMatrix<N, N>(
      +[](uint32_t r, uint32_t c) { return 1.f + static_cast<float>(r == c); });
  RowMajorMatrix<N, N> s = Softmax(m);
  std::array<float, N * N> expected;
  expected.fill(0.03f);
  for (size_t i = 0; i < N; ++i) {
    expected[i * N + i] = 0.083f;
  }
  auto it = s.begin_across();
  for (size_t c = 0; c < N; ++c) {
    for (size_t r = 0; r < N; ++r) {
      EXPECT_NEAR(*it++, expected[c * N + r], 1e-3)
          << "element " << r << ", " << c;
    }
  }
}

}  // namespace
}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}