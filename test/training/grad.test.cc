#include "uchen/training/grad.h"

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
#include "uchen/training/backprop.h"

namespace uchen::training::testing {

namespace {

class TestModel {
 public:
  using input_t = int;
  using output_t = int;
  constexpr static size_t parameter_count = 1;

  int operator()(int input) const { return input * parameters_[0]; }

  void SetParameters(const std::valarray<float>& parameters) {
    parameters_ = parameters[std::slice(0, 1, 1)];
  }

  std::valarray<float> GetParameters() const { return parameters_; }

 private:
  std::valarray<float> parameters_ = {0};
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

Gradients ComputeGradients(const TestModel& model, int input,
                           const std::valarray<float>& parameters,
                           const std::valarray<float>& gradients) {
  return Gradients({input * gradients[0]}, {});
}

TEST(GradTest, Grad) {
  Model<TestModel> model;
  GradientDescent gd(&model, TestLoss(), 0.1);
  gd.SeedParameters(1);
  gd.SetTrainingData({{2, 10}});
  auto it = gd.Train(0.2, 1).begin();
  EXPECT_EQ(*it, std::make_pair(-8.f, static_cast<size_t>(0)));
  EXPECT_THAT(gd.ParameterValues(),
              ::uchen::testing::EqValarray(std::valarray<float>({2.6})));
  for (size_t i = 0; i < 5; ++i) {
    it++;
  }
  EXPECT_EQ(*it, std::make_pair(-1.f, static_cast<size_t>(5)));
  EXPECT_FLOAT_EQ(gd.ParameterValues()[0], 5.f);
}

}  // namespace

}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}