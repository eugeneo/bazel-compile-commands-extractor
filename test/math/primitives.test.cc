#include "uchen/math/primitives.h"

#include <array>
#include <cmath>
#include <cstdint>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"  // IWYU pragma: keep

namespace uchen::math::testing {

TEST(DotProductTest, DotProduct) {
  std::vector<float> a(31, 1.0f);
  std::vector<float> b(31, 2.0f);
  float sum = DotProduct(a, b);
  EXPECT_FLOAT_EQ(sum, 62.f);
}

TEST(DotProductTest, TwoLengthNoCrash) {
  std::vector<float> a({1.f, 3.f});
  std::vector<float> b({2.f, 4.f});
  float sum = DotProduct(a, b);
  EXPECT_FLOAT_EQ(sum, 14.f);
}

TEST(DotProductTest, MulLarge) {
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

}  // namespace uchen::math::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}