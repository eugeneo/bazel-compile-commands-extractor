#include "uchen/layers.h"

#include <array>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace uchen {
namespace {

TEST(LayersTest, LinearThreeInputsOneOutput) {
  Linear<float, 3, 1> model;
  model.SetParameters({-1, 2, -3, 4});
  EXPECT_THAT(model({1, -2, 3}), ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(LayersTest, LinearTwoInputsThreeOutputs) {
  Linear<float, 2, 3> model;
  model.SetParameters({-1, 2, -3, -4, 5, -6, 7, -8, 9});
  EXPECT_THAT(model({1, -2}),
              ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(LayersTest, ReluTenElements) {
  auto result =
      Relu<float, 10>()(Vector<float, 10>{-1, 2, -3, 4, -5, 6, -7, 8, -9, 10});
  EXPECT_THAT(result, ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
}

TEST(LayersTest, Softmax) {
  Model<InputLayer<float, 2>, Linear<float, 2, 3>,
        Softmax<float, 3, std::string>>
      model = layers::SimpleInput<float, 2> |
              layers::Softmax<std::string, 3>({"a", "b", "c"});
  model.SetParameters({1, .5, 0, .5, .5, 0, .5, 1, 0});
  auto r = model({1.f, 2.f});
  EXPECT_EQ(r, "c");
  auto details = r.MatchDetails();
  EXPECT_THAT(details, testing::ElementsAre(std::make_pair("c", 0.506480396),
                                            std::make_pair("a", 0.307195902),
                                            std::make_pair("b", 0.186323732)));
  EXPECT_EQ(
      std::reduce(details.begin(), details.end(), std::make_pair("a", 0.f),
                  [](const auto& a, const auto& b) {
                    return std::make_pair("", a.second + b.second);
                  })
          .second,
      1);
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}