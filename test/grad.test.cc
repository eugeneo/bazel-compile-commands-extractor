#include "uchen/grad.h"

#include <array>
#include <cstddef>
#include <span>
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
#include "test/test_lib.h"
#include "uchen/backprop.h"
#include "uchen/model.h"

namespace uchen {

namespace {

class TestModel {
 public:
  using input_t = int;
  using output_t = int;
  constexpr static size_t parameter_count = 1;

  int operator()(int input, const std::valarray<float>& parameters) const {
    EXPECT_EQ(parameters.size(), parameter_count);
    return input * parameters[0];
  }
};

class TestLoss {
 public:
  float operator()(int prediction, int expected) {
    return prediction - expected;
  }

  std::valarray<float> gradient(int prediction, int expected) {
    return {static_cast<float>(expected - prediction)};
  }
};

TEST(GradTest, Grad) {
  GradientDescent gd(Model<TestModel>(), TestLoss(), 0.1);
  gd.SeedParameters(1);
  gd.SetTrainingData({{2, 10}});
  auto it = gd.Train(0.2, 1).begin();
  EXPECT_EQ(*it, std::make_pair(-8.f, static_cast<size_t>(0)));
  EXPECT_THAT(gd.ParameterValues(),
              testing::EqValarray(std::valarray<float>({2.6})));
  for (size_t i = 0; i < 5; ++i) {
    it++;
  }
  EXPECT_EQ(*it, std::make_pair(-1.f, static_cast<size_t>(5)));
  EXPECT_FLOAT_EQ(gd.ParameterValues()[0], 5.f);
}

TEST(GradTest, DISABLED_GradBatchOfThree) {
  GradientDescent gd(Model<TestModel>(), TestLoss(), 0.1);
  gd.SeedParameters(1);
  gd.SetTrainingData({{2, 10}, {-2, 10}, {100, 500}});
  for (auto [loss, iteration] : gd.Train(0.2, 3)) {
    if (iteration == 10) {
      EXPECT_EQ(loss, 5.f);
    }
  }
  EXPECT_FLOAT_EQ(gd.ParameterValues()[0], 5.f);
}

}  // namespace

template <>
struct Backprop<TestModel> {
  static std::valarray<float> ParameterGradients(
      int input, const std::valarray<float>& loss_gradients) {
    EXPECT_EQ(loss_gradients.size(), 1);
    return {input * loss_gradients[0]};
  }

  static std::valarray<float> InputGradients(
      int input, const std::valarray<float>& parameters,
      const std::valarray<float>& loss_gradients) {
    return {};
  }
};

}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}