#include "uchen/training/rnn.h"  // IWYU pragma: keep - provides overloads

#include <array>
#include <cstddef>
#include <optional>
#include <valarray>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "gmock/gmock.h"
#include "uchen/linear.h"
#include "uchen/parameters.h"
#include "uchen/rnn.h"
#include "uchen/training/loss.h"
#include "uchen/training/training_pass.h"
#include "uchen/vector.h"

namespace uchen::training {

namespace testing {

namespace {

struct TestInput {
  size_t ind = 2;

 public:
  using value_type = Vector<float, 1>;
  class Iterator {};

  std::optional<Vector<float, 1>> Next() {
    if (--ind > 0) {
      return std::make_optional<Vector<float, 1>>(static_cast<float>(ind));
    }
    return std::nullopt;
  }
};

TEST(RnnTrainingTest, SmallGradient) {
  Model m =
      layers::Rnn<std::span<const Vector<float, 1>>, 1>(layers::Linear<1>);
  std::array input = {Vector<float, 1>{.5}, Vector<float, 1>{-.5}};
  std::span<const Vector<float, 1>> s = input;
  ModelParameters parameters(&m, std::valarray{0.f, 1.f, .2f, 0.f, 2.f});
  TrainingPass fp(&m, s, parameters, SquaredLoss{});
  EXPECT_THAT(fp.result(), ::testing::ElementsAre(-.3));
  EXPECT_THAT(fp.BackPass(Vector<float, 1>{1}).parameter_gradients,
              ::testing::ElementsAre(::testing::FloatNear(-3.64, .01f), 0.78,
                                     -2.6, -0.52, -0.26));
}

TEST(RnnTrainingTest, NewImplementation) {
  Model m =
      layers::Rnn<std::span<const Vector<float, 1>>, 2>(layers::Linear<1>);
  std::array data = {Vector<float, 1>{2}, Vector<float, 1>{1}};
  EXPECT_THAT(m(data, ModelParameters(&m, 1)), ::testing::ElementsAre(10));
  ModelParameters parameters(&m, 1);
  std::span<const Vector<float, 1>> span = data;
  TrainingPass forward_pass(&m, span, parameters, SquaredLoss{});
  EXPECT_THAT(forward_pass.result(), ::testing::ElementsAre(10));
  auto parameter_gradients =
      forward_pass.BackPass(Vector<float, 1>{2}).parameter_gradients;
  EXPECT_THAT(parameter_gradients,
              ::testing::ElementsAre(48, 80, 64, 64, 16, 16, 48, 48));
}

}  // namespace
}  // namespace testing
}  // namespace uchen::training

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}