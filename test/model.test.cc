#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>

#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"

#include "gmock/gmock.h"
#include "uchen/core.h"
#include "uchen/v2.h"

namespace uchen::testing {
namespace {

TEST(ModelTest, LinearModel) {
  auto m = v2::layer::InputLayer<float, 3>;
  std::valarray<float> p = m(std::valarray<float>{1, -2, 3, -4, 5, -6}, {});
  EXPECT_THAT(std::vector(std::begin(p), std::end(p)),
              ::testing::ElementsAre(1, -2, 3, -4, 5, -6));
  auto m2 = m | v2::layer::Linear<2>;
  EXPECT_EQ(decltype(m2)::parameter_count_v, 8);
  // p = m2(std::valarray<float>{1, -2, 3, -4, 5, -6}, {});
  // EXPECT_THAT(std::vector(std::begin(p), std::end(p)),
  //             ::testing::ElementsAre(1, -2, 3, -4, 5, -6, 0, 0));
}

// TEST(ModelTest, LinearRegressionInference) {
//   auto input = MakeTensor<int, 3>({2, 3, 4});
//   std::vector p = {1, -2, 3, -4, 5, -6, -7, 8, 9, -10, 11};
//   auto m1 = layer::TensorInput<int, 3> | layer::Linear<1>;

//   // Linear<InputLayer<int, 3>>;
//   static_assert(decltype(m1)::M::ParameterCount == 4);
//   EXPECT_EQ(m1(input, &p), 1 - 4 + 9 - 16);
//   auto m2 = layer::TensorInput<int, 3> | layer::Linear<2>;
//   auto expected = MakeTensor<int, 2>({1 - 4 + 9 - 16, 4});
//   EXPECT_THAT(m2(input, &p), EqualsTensor(expected));
//   auto m3 = m2 | layer::Relu | layer::Linear<1>;
//   EXPECT_EQ(decltype(m3)::M::ParameterCount, 11);
//   EXPECT_THAT(m3(input, &p), 9 + 0 + 4 * 11);
// }

// TEST(ModelTest, Relu) {
//   auto input = MakeTensor<int, 5>({1, -1, 0, -100, 200});
//   using M = Relu<InputLayer<int, 5>>;
//   std::vector<int> p;
//   EXPECT_THAT(M::eval(input, &p),
//               EqualsTensor(MakeTensor<int, 5>({1, 0, 0, 0, 200})));
// }

// TEST(ModelTest, SquaredLoss) {
//   EXPECT_EQ(SquaredLoss<float>::apply(0, 5), 25);
//   EXPECT_EQ(SquaredLoss<float>::apply(5.f, 0.f), 25);
//   EXPECT_EQ(SquaredLoss<float>::apply(5, 5), 0);
//   EXPECT_EQ(SquaredLoss<float>::apply(-5, 0), 25);
// }

}  // namespace
}  // namespace uchen::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}