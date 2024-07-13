#include "uchen/parameters.h"

#include <bits/iterator_concepts.h>

#include <array>
#include <concepts>
#include <valarray>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "test/test_lib.h"
#include "uchen/layers.h"
#include "uchen/linear.h"

namespace uchen::testing {

TEST(ModelParameters, IsIterable) {
  Model m = layers::Input<Vector<float, 10>> | layers::Linear<10> |
            layers::Linear<10>;
  ModelParameters parameters(&m);
  static_assert(std::forward_iterator<typename decltype(parameters)::Iterator>);
  EXPECT_THAT(parameters,
              ::testing::SizeIs(decltype(m)::all_parameters_count()));
}

TEST(ParametersTest, ZeroOffset) {
  std::array<float, 8> store = {1, 2, 3, 4, 5, 6, 7, 8};
  Parameters<6> p(store);
  EXPECT_THAT(p, ::testing::SizeIs(6));
  EXPECT_EQ(p[0], 1);
  EXPECT_EQ(p[3], 4);
  EXPECT_EQ(p.sum(), 1 + 2 + 3 + 4 + 5 + 6);
}

TEST(ParametersTest, NonZeroOffset) {
  std::array<float, 8> store = {1, 2, 3, 4, 5, 6, 7, 8};
  Parameters<6> p1(store);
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