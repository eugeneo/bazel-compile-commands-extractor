#include "uchen/linear.h"

#include <array>
#include <cstddef>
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
#include "uchen/training/backprop.h"

namespace uchen::training::testing {

namespace {

TEST(LinearGradients, ParameterGradients) {
  std::valarray result =
      ComputeGradients(Linear<float, 2, 3>(), {3, -2}, std::valarray(0.f, 9),
                       {2.f, 2.5f, 3.f})
          .parameter_gradients();
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(LinearGradients, ParameterGradientsOneToOne) {
  std::valarray result =
      ComputeGradients(Linear<float, 1, 1>(), {5}, {0, 0}, {5})
          .parameter_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(LinearGradients, InputGradientsOneToOne) {
  std::valarray result =
      ComputeGradients(Linear<float, 1, 1>(), {3}, {5, 100}, {5})
          .input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(LinearGradients, InputGradients) {
  std::valarray result =
      ComputeGradients(Linear<float, 2, 3>(), {},
                       {-1, 2, -3, -4, 5, -6, 7, -8, 9}, {0.1, -0.2, 0.3})
          .input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Relu, BackpropInputs) {
  auto result =
      ComputeGradients(Relu<float, 10>(), {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10},
                       {}, {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(std::vector(std::begin(result.input_gradients()),
                          std::end(result.input_gradients())),
              ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(result.parameter_gradients()),
                          std::end(result.parameter_gradients())),
              ::testing::IsEmpty());
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}