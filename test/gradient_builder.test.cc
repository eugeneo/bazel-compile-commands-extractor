#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <valarray>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/log/globals.h"
#include "absl/log/initialize.h"
#include "absl/strings/str_format.h"

#include "uchen/backprop.h"
#include "uchen/linear.h"
#include "uchen/model.h"

namespace uchen {
namespace {

class GradientBuilder {
 public:
  template <typename M, typename I, typename O>
  void operator()(const M& model, const I& input, const O& output) {
    layer_records_.emplace_back(
        std::make_unique<LayerGradientsImpl<typename M::input_layer_t, I, O>>(
            input, output));
  }

  std::valarray<float> GetParameterGradients(
      const std::valarray<float>& parameter_values,
      std::valarray<float> output_gradients) {
    size_t last_parameter = parameter_values.size();
    std::valarray<float> result(0.f, parameter_values.size());
    for (auto it = layer_records_.rbegin(); it != layer_records_.rend(); ++it) {
      size_t parameter_count = (*it)->parameter_count();
      std::slice parameter_range(last_parameter - parameter_count,
                                 parameter_count, 1);
      auto gradients = (*it)->operator()(parameter_values[parameter_range],
                                         output_gradients);
      output_gradients = std::move(gradients.input_gradients);
      result[parameter_range] = std::move(gradients.parameter_gradients);
      last_parameter -= parameter_count;
    }
    return result;
  }

 private:
  struct Gradients {
    std::valarray<float> parameter_gradients;
    std::valarray<float> input_gradients;
  };

  class LayerGradients {
   public:
    virtual ~LayerGradients() = default;
    virtual Gradients operator()(
        const std::valarray<float>& parameter_values,
        const std::valarray<float>& output_gradients) = 0;
    virtual size_t parameter_count() const = 0;
  };

  template <typename Layer, typename I, typename O>
  class LayerGradientsImpl : public LayerGradients {
   public:
    explicit LayerGradientsImpl(const I& input, const O& output)
        : input_(input), output_(output) {}

    Gradients operator()(
        const std::valarray<float>& parameter_values,
        const std::valarray<float>& output_gradients) override {
      Gradients gradients;
      gradients.input_gradients = Backprop<Layer>::InputGradients(
          input_, parameter_values, output_gradients);
      gradients.parameter_gradients =
          Backprop<Layer>::ParameterGradients(input_, output_gradients);
      return gradients;
    }

    size_t parameter_count() const override { return Layer::parameter_count; }

   private:
    I input_;
    O output_;
  };

  std::vector<std::unique_ptr<LayerGradients>> layer_records_;
};

TEST(GradientBuilderTest, SingleLayer) {
  auto model = layers::SimpleInput<float, 3> | layers::Linear<1>;
  GradientBuilder builder;
  std::valarray<float> parameters = {5, 6, 7, 8};
  auto result = model.infer(&builder, {2, 3, 4}, parameters);
  EXPECT_THAT(result, testing::ElementsAre(64));
  std::valarray<float> gradients =
      builder.GetParameterGradients(parameters, {10});
  EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
              testing::ElementsAre(20, 30, 40, 10));
}

TEST(GradientBuilderTest, ThreeLayers) {
  auto model =
      layers::SimpleInput<float, 1> | layers::Linear<2> | layers::Linear<1>;
  //  | layers::Linear<1> | layers::Linear<1>;
  GradientBuilder builder;
  std::valarray<float> parameters = {1, 2, 3, 4, 5, 6, 7};
  auto result = model.infer(&builder, {2}, parameters);
  EXPECT_THAT(result, testing::ElementsAre(87));
  std::valarray<float> gradients =
      builder.GetParameterGradients(parameters, {10});
  EXPECT_THAT(std::vector(std::begin(gradients), std::end(gradients)),
              testing::ElementsAre(100, 50, 120, 60, 40, 100, 10));
}

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}