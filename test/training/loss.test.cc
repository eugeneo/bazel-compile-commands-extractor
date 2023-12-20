#include "uchen/training/loss.h"

#include <array>
#include <cstddef>
#include <iterator>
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
#include "test/test_lib.h"
#include "uchen/layers.h"
#include "uchen/training/backprop.h"

namespace uchen::training::testing {

namespace {

TEST(SquaredLoss, Forward) {
  auto result =
      SquaredLoss<float>()(Vector<float, 3>({-1.5, 0, 2.5}), {0.5, 1, 2});
  EXPECT_FLOAT_EQ(result, (4 + 1 + 0.25) / 3);
}

TEST(SquaredLoss, Backward) {
  auto result = SquaredLoss<float>().gradient<float, 4>({-1.5, 0, 2.5, 0},
                                                        {0.5, 1, 2, 0});
  EXPECT_THAT(result, ::uchen::testing::EqValarray(
                          std::valarray<float>{1, 0.5, -0.25, 0}));
}

TEST(CrossEntropy, Case1) {
  // Vector<float, 2> y = {0.5, 0.5};
  // Vector<float, 2> y_hat = {1, 0};
  CrossEntropy loss;
  Softmax<float, 2, std::string> softmax{"a", "b"};
  EXPECT_FLOAT_EQ(loss(softmax({0.5, 0.5}), "a"), 0.693147);
  // auto gradients = loss.gradient(y, y_hat);
  // EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
  //             ::testing::ElementsAre(-0.5, 0.5));
}

TEST(CrossEntropy, Case2) {
  Softmax<float, 4, std::string> softmax{"a", "b", "c", "d"};
  CrossEntropy loss;
  // Pytorch always does Softmax when calculating entropy loss. Uchen can not,
  // as the output layer is needed in the inference-only binaries while loss
  // functions are not. That's the reason loss functions have the gradient
  // machinery baked in.
  auto sm = softmax({0, 1, 0, 0});
  EXPECT_FLOAT_EQ(loss(sm, "c"), 1.7436684);
  auto [input_gradients, _] =
      ComputeGradients(softmax, {0, 1, 0, 0}, loss.gradient(sm, "c"));
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(0.1749, -0.8251, 0.4754, 0.1749));
}

// TEST(CrossEntropy, Forward) {
//   auto result = CrossEntropy<float, 3>()({0.2, 0.8, 0.6}, {0.1, 1, 0.1});
//   // PyTorch :)
//   EXPECT_FLOAT_EQ(result, 0.4542);
// }

// TEST(CrossEntropy, Backward) {
//   // Loss for above: [ 0.4167, -0.4167,  0.8333]
//   auto result = CrossEntropy<float, 3>().gradient({0.2, 0.8, 0.6}, {0, 1,
//   0}); EXPECT_THAT(result, ::uchen::testing::EqValarray(
//                           std::valarray<float>{1 / -1.5, 1, -1 / 2.5, 0}));
// }

}  // namespace
}  // namespace uchen::training::testing

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}