#include "uchen/softmax.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <numeric>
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

TEST(SoftmaxTest, ForwardPass) {
  Model<InputLayer<float, 2>, Linear<float, 2, 3>,
        Softmax<float, 3, std::string>>
      model = layers::SimpleInput<float, 2> |
              layers::Softmax<std::string, 3>({"a", "b", "c"});
  model.SetParameters({1, .5, 0, .5, .5, 0, .5, 1, 0});
  auto r = model({1.f, 2.f});
  EXPECT_EQ(r, "c");
  auto details = r.details();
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