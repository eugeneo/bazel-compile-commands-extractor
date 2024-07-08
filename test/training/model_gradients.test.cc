#include "uchen/training/model_gradients.h"

#include <array>
#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <valarray>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"

#include "uchen/layer_traits.h"
#include "uchen/layers.h"
#include "uchen/linear.h"
#include "uchen/memory.h"
#include "uchen/parameters.h"
#include "uchen/training/backprop.h"
#include "uchen/vector.h"

namespace uchen::training::testing {

namespace {

TEST(ModelGradientsTest, Basic) {
  Model model =
      Model<Linear<Vector<float, 1>, 2>>() | layers::Relu | layers::Linear<1>;
  Vector<float, 1> input(2);
  uchen::training::ForwardPassResult forward_pass(&model, input,
                                                  {1, -1, 1, -1, -3, 3, -3});
  EXPECT_THAT(forward_pass.result(), ::testing::ElementsAre(6));
  EXPECT_THAT(forward_pass.CalculateParameterGradients({-1}).second,
              ::testing::ElementsAre(-3, 0, -6, 0, -1, -3, 0));
}

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}