#include <valarray>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "test/test_lib.h"
#include "uchen/parameters.h"

namespace uchen::testing {

TEST(ParametersTest, ZeroOffset) {
  std::valarray<float> store = {1, 2, 3, 4, 5, 6, 7, 8};
  Parameters<6> p(std::make_shared<std::valarray<float>>(store));
  EXPECT_THAT(p, ::testing::SizeIs(6));
  EXPECT_EQ(p[0], 1);
  EXPECT_EQ(p[3], 4);
  EXPECT_EQ(p.sum(), 1 + 2 + 3 + 4 + 5 + 6);
}

TEST(ParametersTest, NonZeroOffset) {
  std::valarray<float> store = {1, 2, 3, 4, 5, 6, 7, 8};
  Parameters<6> p1(std::make_shared<std::valarray<float>>(store));
  auto p = p1.starting<2>();
  EXPECT_THAT(p, ::testing::ElementsAre(3, 4, 5, 6));
  EXPECT_EQ(p[0], 3);
  EXPECT_EQ(p[3], 6);
  EXPECT_EQ(p.sum(), 3 + 4 + 5 + 6);
  EXPECT_THAT((p.starting<1, 1>()), ::testing::ElementsAre(4));
  EXPECT_EQ((p.starting<1, 1>()).sum(), 4);
}

}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}