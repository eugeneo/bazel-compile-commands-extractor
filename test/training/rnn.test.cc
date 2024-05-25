#include "uchen/training/rnn.h"

#include <array>
#include <cstddef>
#include <optional>
#include <valarray>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "test/test_lib.h"
#include "uchen/layers.h"
#include "uchen/parameters.h"
#include "uchen/training/backprop.h"
#include "uchen/training/grad.h"
#include "uchen/vector.h"

namespace uchen::training ::testing {
namespace {

struct TestInput {
  size_t ind = 2;

 public:
  using value_type = Vector<float, 1>;
  class Iterator {};

  std::optional<Vector<float, 1>> Next() {
    if (--ind > 0) {
      return std::make_optional<Vector<float, 1>>(ind);
    }
    return std::nullopt;
  }
};

TEST(RnnTrainingTest, Basic) {
  Model m =
      layers::Rnn<std::span<const Vector<float, 1>>, 2>(layers::Linear<1>);
  std::array data = {Vector<float, 1>{2}, Vector<float, 1>{1}};
  EXPECT_THAT(m(data, ModelParameters(&m, 1)), ::testing::ElementsAre(10));
  ModelParameters parameters(&m, 1);
  LayerGradient gradient(&m.layer<0>(), data, parameters.layer_parameters<0>());
  EXPECT_THAT(gradient.Forward(nullptr), ::testing::ElementsAre(10));
  Gradients grads = gradient.Backward({2.f});
  EXPECT_THAT(grads.input_gradients, ::testing::SizeIs(0));
  EXPECT_THAT(grads.parameter_gradients,
              ::uchen::testing::EqValarray(
                  std::valarray<float>({6, 10, 8, 8, 2, 2, 6, 6})));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}