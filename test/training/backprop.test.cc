#include "uchen/training/backprop.h"

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>
#include <valarray>
#include <vector>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "absl/strings/str_format.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "uchen/core.h"
#include "uchen/layers.h"
#include "uchen/model.h"
#include "uchen/training/grad.h"
#include "uchen/training/loss.h"
#include "uchen/utils.h"

namespace uchen::training {

template <size_t Rs, typename NM>
class LayerGradient<MappedModel<Rs, NM>> {
 public:
  explicit LayerGradient(const MappedModel<Rs, NM>* layer) : layer_(layer) {}

  auto Forward(const typename MappedModel<Rs, NM>::input_t& input) const {
    return (*layer_)(input);
  }

  Gradients Backward(const typename MappedModel<Rs, NM>::input_t& input,
                     const std::valarray<float>& gradients) const {
    return {{}, {}};
  }

 private:
  const MappedModel<Rs, NM>* layer_;
};

namespace testing {

namespace {

TEST(Backprop, LinearParameter) {
  Linear<float, 2, 3> layer;
  layer.SetParameters(std::valarray(0.f, 9));
  std::valarray result =
      ComputeGradients(layer, {3, -2}, {2.f, 2.5f, 3.f}).parameter_gradients();
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(Backprop, LinearSimpleParameters) {
  Linear<float, 1, 1> layer;
  layer.SetParameters({0, 0});
  std::valarray result =
      ComputeGradients(layer, {5}, {5}).parameter_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(Backprop, LinearSimpleInputs) {
  Linear<float, 1, 1> linear;
  linear.SetParameters({5, 100});
  std::valarray result = ComputeGradients(linear, {3}, {5}).input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(Backprop, LinearInputs) {
  Linear<float, 2, 3> linear;
  linear.SetParameters({-1, 2, -3, -4, 5, -6, 7, -8, 9});
  std::valarray result =
      ComputeGradients(linear, {}, {0.1, -0.2, 0.3}).input_gradients();
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Backprop, Relu) {
  auto [input_gradients, parameter_gradients] =
      ComputeGradients(Relu<float, 10>(), {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10},
                       {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax1Cat) {
  auto [input_gradients, parameter_gradients] =
      ComputeGradients(Categories<float, std::string, 1>({"a"}), {1}, {1});
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax2Cat) {
  auto [input_gradients, parameter_gradients] =
      ComputeGradients(Categories<float, std::string, 3>({"a", "b", "c"}),
                       {1, 2, 3}, {.1, .75, -.5});
  // Used PyTorch to confirm the expected values. Don't question them!
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1, 2, 3));
  EXPECT_EQ(parameter_gradients.size(), 0);
}

TEST(Backprop, DISABLED_MappedLayer2x2) {
  auto model =
      MakeModel(std::make_tuple(MappedModel<2, Model<Linear<float, 2, 1>>>{
          Model<Linear<float, 2, 1>>()}));
  EXPECT_EQ(model.parameters_count(), 3);
  model.SetParameters({1, 1, 1});
  EXPECT_THAT(model({1, 2, 2, 1}), ::testing::ElementsAre(4, 4));
  // SquaredLoss loss_fn;
  internal::GradientCalculator calculator(&model);
  // auto [gradients, loss] = calculator.Evaluate({1, 2, 2, 1}, {3, 5});
  // EXPECT_FLOAT_EQ(loss, 1);
  // EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
  //             ::testing::ElementsAre(1, 1, 1));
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