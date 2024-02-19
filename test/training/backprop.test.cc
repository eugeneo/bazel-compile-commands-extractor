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
#include "test/test_lib.h"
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
  using layer_t = MappedModel<Rs, NM>;

  explicit LayerGradient(const layer_t* layer) : layer_(layer) {}

  typename layer_t::output_t Forward(
      const typename layer_t::input_t& input,
      const Parameters<NM::all_parameters_count()>& parameters) {
    ModelGradientCalculator calc(&layer_->model());
    std::vector inputs = input.template split<Rs>();
    typename layer_t::output_t result;
    std::vector outputs = result.template split<Rs>();
    for (size_t i = 0; i < Rs; ++i) {
      auto [output, gradient_fn] = calc.ForwardPass(
          inputs[i], ModelParameters(&layer_->model(), parameters.array()));
      outputs[i] = std::move(output);
      backpasses_[i] = std::move(gradient_fn);
    }
    return result;
  }

  Gradients Backward(const typename layer_t::input_t& input,
                     const std::valarray<float>& gradients) {
    DCHECK_EQ(gradients.size() % Rs, 0);
    std::valarray<float> input_gradients;
    std::valarray<float> parameter_gradients(0.f, layer_->parameter_count);
    size_t outputs = gradients.size() / Rs;
    for (size_t i = 0; i < Rs; ++i) {
      auto g = backpasses_[i](gradients[std::slice(i * outputs, outputs, 1)]);
      size_t inputs = g.input_gradients.size();
      if (input_gradients.size() == 0) {
        input_gradients.resize(inputs * Rs);
      }
      input_gradients[std::slice(inputs * i, inputs, 1)] += g.input_gradients;
      parameter_gradients += g.parameter_gradients;
    }
    return {.input_gradients = input_gradients,
            .parameter_gradients = parameter_gradients};
  }

 private:
  const layer_t* layer_;
  std::array<
      typename ModelGradientCalculator<typename layer_t::model_t>::calculator_t,
      Rs>
      backpasses_;
};

namespace testing {

namespace {

using ::uchen::testing::MakeParametersAndValues;

TEST(Backprop, LinearParameter) {
  Model<Linear<float, 2, 3>> model;
  std::valarray result =
      ComputeGradients(model.layer<0>(), MakeParametersAndValues<9>(0)->first,
                       {3, -2}, {2.f, 2.5f, 3.f})
          .parameter_gradients;
  EXPECT_THAT(
      std::vector(std::begin(result), std::end(result)),
      ::testing::ElementsAre(6, -4, 2, 7.5f, -5.f, 2.5f, 9.f, -6.f, 3.f));
}

TEST(Backprop, LinearSimpleParameters) {
  Model<Linear<float, 1, 1>> model;
  std::valarray result =
      ComputeGradients(model.layer<0>(), MakeParametersAndValues<2>(0)->first,
                       {5}, {5})
          .parameter_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25, 5));
}

TEST(Backprop, LinearSimpleInputs) {
  Model<Linear<float, 1, 1>> model;
  std::valarray result =
      ComputeGradients(model.layer<0>(), MakeParametersAndValues<2>(5)->first,
                       {3}, {5})
          .input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(25));
}

TEST(Backprop, LinearInputs) {
  Model<Linear<float, 2, 3>> linear;
  std::valarray result =
      ComputeGradients(
          linear.layer<0>(),
          MakeParametersAndValues<9>({-1, 2, -3, -4, 5, -6, 7, -8, 9})->first,
          {}, {0.1, -0.2, 0.3})
          .input_gradients;
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4));
}

TEST(Backprop, Relu) {
  auto [input_gradients, parameter_gradients] = ComputeGradients(
      Relu<float, 10>(), Parameters<0>(nullptr),
      {-1, 2, -3, 4, -5, 6, -7, 8, -9, 10}, {0, 2, 0, 4, 0, 6, 0, 8, 0, 10});
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(0, 2, 0, 4, 0, 6, 0, 8, 0, 10));
  EXPECT_THAT(std::vector(std::begin(parameter_gradients),
                          std::end(parameter_gradients)),
              ::testing::IsEmpty());
}

TEST(Backprop, Softmax1Cat) {
  auto [input_gradients, parameter_gradients] =
      ComputeGradients(Categories<float, std::string, 1>({"a"}),
                       Parameters<0>(nullptr), {1}, {1});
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
                       Parameters<0>(nullptr), {1, 2, 3}, {.1, .75, -.5});
  // Used PyTorch to confirm the expected values. Don't question them!
  EXPECT_THAT(
      std::vector(std::begin(input_gradients), std::end(input_gradients)),
      ::testing::ElementsAre(1, 2, 3));
  EXPECT_EQ(parameter_gradients.size(), 0);
}

TEST(Backprop, Linear2x1) {
  Model<Linear<float, 2, 1>> model;
  auto gradients = ComputeGradients(
      model.layer<0>(), MakeParametersAndValues<3>({1, .5, 1})->first, {.5, .5},
      {2});
  EXPECT_THAT(gradients.input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({2, 1})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 1, 2})));
}

TEST(Backprop, MappedLayer2x2) {
  auto model = layers::SimpleInput<_Float16, 1> | layers::Linear<2> |
               layers::Mapped<2>(layers::Linear<1> | layers::Relu);
  MappedModel mapped_layer = std::get<2>(model.layers());
  EXPECT_EQ(decltype(mapped_layer)::parameter_count, 2);
  auto parameters_store = MakeParametersAndValues<2>(1);
  EXPECT_THAT(mapped_layer({1, -2}, parameters_store->first),
              ::testing::ElementsAre(2, 0));
  LayerGradient gradient(&mapped_layer);
  EXPECT_EQ(mapped_layer.parameter_count, parameters_store->first.size());
  EXPECT_THAT(gradient.Forward({1, -2}, parameters_store->first),
              ::testing::ElementsAre(2, 0));
  auto gradients = gradient.Backward({3, -1}, {1, -2});
  EXPECT_THAT(gradients.input_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 0})));
  EXPECT_THAT(gradients.parameter_gradients,
              ::uchen::testing::EqValarray(std::valarray<float>({1, 1})));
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