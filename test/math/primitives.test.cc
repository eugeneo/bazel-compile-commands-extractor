#include "uchen/math/primitives.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep

#include "gmock/gmock.h"

namespace uchen::math::testing {

TEST(PrimitivesTest, DotProduct) {
  std::vector<float> a(31, 1.0f);
  std::vector<float> b(31, 2.0f);
  float sum = DotProduct(a, b);
  EXPECT_FLOAT_EQ(sum, 62.f);
}

TEST(PrimitivesTest, DotProduct_2LengthNoCrash) {
  std::vector<float> a({1.f, 3.f});
  std::vector<float> b({2.f, 4.f});
  float sum = DotProduct(a, b);
  EXPECT_FLOAT_EQ(sum, 14.f);
}

TEST(PrimitivesTest, DotProduct_MulLarge) {
  // Make it not a power of 2. Some SIMD pain.
  constexpr uint32_t N = 1024 * 512 - 3;
  std::array<float, N> a;
  std::array<float, N> b;
  for (size_t i = 0; i < N; ++i) {
    a[i] = 1.f / static_cast<float>(i + 2);
    b[i] = static_cast<float>(i + 2) / static_cast<float>(N);
  }
  float sum = DotProduct(a, b);
  EXPECT_NEAR(sum, 1, 0.0001);
}

TEST(PrimitivesTest, ColumnsByRow) {
  std::array<float, 64> a;
  std::array<float, 8> b = {1.f, -2.f, 3.f, -4.f, 5.f, -6.f, 7.f, -8.f};
  for (size_t c = 0; c < 8; ++c) {
    for (size_t r = 0; r < 8; ++r) {
      a[c * 8 + r] = static_cast<float>(r / std::abs(b[c]));
    }
  }
  std::array<float, 8> out;
  out.fill(0.f);
  MatrixByVector(a, b, out);
  EXPECT_THAT(out, ::testing::Each(::testing::FloatEq(0.f)));
}

TEST(PrimitivesTest, ColumnsByRow2x1) {
  std::array<float, 2> a = {1.f, 2.f};
  std::array<float, 1> b = {3.f};
  std::array<float, 2> out;
  out.fill(0.f);
  MatrixByVector(a, b, out);
  EXPECT_THAT(out,
              ::testing::ElementsAre(3.f, ::testing::FloatNear(6.f, 0.00001f)));
}

}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}