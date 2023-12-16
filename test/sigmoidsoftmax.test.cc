#include "uchen/sigmoidsoftmax.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/linear.h"
#include "uchen/model.h"

namespace uchen {
namespace {

TEST(SigmoidTest, Sigmoid) {
  std::valarray result = Sigmoid<float, 3>::Fn({-100, -1, 0, 1, 100}, {});
  EXPECT_EQ(result.size(), 5);
  EXPECT_FLOAT_EQ(result[0], 0);
  EXPECT_NEAR(result[1], 0.27, 0.01);
  EXPECT_FLOAT_EQ(result[2], 0.5);
  EXPECT_NEAR(result[3], 0.73, 0.01);
  EXPECT_FLOAT_EQ(result[4], 1);
}

// TEST(SoftmaxTest, Softmax) {
//   std::valarray<float> a = {1};
//   std::valarray b = a.apply([](float x) { return x * 5; });
//   EXPECT_EQ(a[0], 1);
//   EXPECT_EQ(b[0], 5);

//   std::valarray<float> inputs = {1, -2, 4, 1, 2, -3};
//   std::valarray<float> actual = Softmax<float, 6>::Fn(inputs, {});
//   EXPECT_FLOAT_EQ(actual.sum(), 1);
//   EXPECT_EQ(actual.size(), 6);
//   EXPECT_NEAR(actual[0], 0.04, 0.001);
//   EXPECT_NEAR(actual[1], 0.002, 0.0001);
//   EXPECT_NEAR(actual[2], 0.8, 0.01);
//   EXPECT_NEAR(actual[3], 0.04, 0.001);
//   EXPECT_NEAR(actual[4], 0.11, 0.01);
//   EXPECT_NEAR(actual[5], 0.0007, 0.00005);
// }

TEST(SoftmaxTest, ForwardPass) {
  Model<InputLayer<float, 2>, Softmax<float, 2, 3, std::string>> model =
      layers::SimpleInput<float, 2> |
      layers::Softmax<std::string, 3>({"a", "b", "c"});
  model.SetParameters({1, .5, 0, .5, .5, 0, .5, 1, 0});
  auto r = model({1.f, 2.f});
  EXPECT_EQ(r, "c");
  EXPECT_THAT(r.details(),
              testing::ElementsAre(std::make_pair("c", 0.506480396),
                                   std::make_pair("a", 0.307195902),
                                   std::make_pair("b", 0.186323732)));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}