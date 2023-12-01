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
#include "uchen/model.h"

namespace uchen {
namespace {

template <size_t Inputs, size_t Outputs>
  requires(Inputs > 0 && Outputs > 0)
class LinearParameters {
 public:
  explicit LinearParameters(std::valarray<float>* parameters)
      : parameters_(parameters) {
    DCHECK_EQ(parameters->size(), (Inputs + 1) * Outputs);
  }

  float& weight(size_t output, size_t input) {
    DCHECK_LT(output, Outputs);
    DCHECK_LE(input, Inputs);
    return (*parameters_)[output * (Inputs + 1) + input];
  }

  float& bias(size_t output) {
    DCHECK_LT(output, Outputs);
    return weight(output, Inputs);
  }

 private:
  std::valarray<float>* parameters_;
};

template <Arithmetic V, size_t Is, size_t Outputs>
  requires(Is > 0 && Outputs > 0)
struct Linear {
  static std::valarray<V> Fn(const std::valarray<V>& inputs,
                             LinearParameters<Is, Outputs> parameters) {
    // Input layout: {{x_1_1, ..., x_1_n}, ..., {x_b_1, ..., x_b_n}}
    // Parameter layout: {{w1_1, ..., w1_n, b1}, ...,{{wm_1, ..., wm_n, bm}}}}
    // Output layout: {{y_1_1, ..., y_1_m}, ..., {y_b_1, ..., y_b_m}}
    DCHECK_EQ(inputs.size() % Is, 0);
    size_t num_batches = inputs.size() / Is;
    DCHECK_GT(num_batches, 0);
    std::valarray<V> outputs(V{}, num_batches * Outputs);
    for (size_t output = 0; output < Outputs; ++output) {
      std::slice output_ind(output, num_batches, Outputs);
      // Init output to bias.
      outputs[output_ind] = parameters.bias(output);
      for (size_t input = 0; input < Is; ++input) {
        std::slice input_ind(input, num_batches, Is);
        outputs[output_ind] +=
            inputs[input_ind] * parameters.weight(output, input);
      }
    }
    return outputs;
  }
};

template <typename L>
struct Backprop {};

template <Arithmetic V, size_t Inputs, size_t Outputs>
struct Backprop<Linear<V, Inputs, Outputs>> {
  static std::valarray<float> ParameterGradients(
      const std::valarray<V>& inputs, const std::valarray<float>& gradients) {
    DCHECK_GT(inputs.size(), 0);
    DCHECK_EQ(inputs.size() % Inputs, 0);
    DCHECK_EQ(gradients.size(), Outputs * inputs.size() / Inputs);
    std::valarray<float> parameter_gradients((Inputs + 1) * Outputs);
    parameter_gradients[std::slice(Inputs, Outputs, Inputs + 1)] = gradients;
    for (size_t output = 0; output < Outputs; ++output) {
      parameter_gradients[output * (Inputs + 1) + Inputs] =
          gradients[std::slice(output, gradients.size() / Outputs, Outputs)]
              .sum();
      for (size_t input = 0; input < Inputs; ++input) {
        parameter_gradients[input + output * (Inputs + 1)] =
            (inputs[std::slice(input, inputs.size() / Inputs, Inputs)] *
             gradients[std::slice(output, gradients.size() / Outputs, Outputs)])
                .sum();
      }
    }
    return parameter_gradients;
  }

  static std::valarray<V> InputGradients(
      LinearParameters<Inputs, Outputs> parameters,
      std::valarray<V> output_gradients) {
    DCHECK_GT(output_gradients.size(), 0);
    DCHECK_EQ(output_gradients.size() % Outputs, 0);
    size_t batches = output_gradients.size() / Outputs;
    std::valarray<V> input_gradients(batches * Inputs);
    for (size_t batch = 0; batch < batches; ++batch) {
      for (size_t input = 0; input < Inputs; ++input) {
        for (size_t output = 0; output < Outputs; ++output) {
          input_gradients[batch * Inputs + input] +=
              output_gradients[batch * Outputs + output] *
              parameters.weight(output, input);
        }
      }
    }
    return input_gradients;
  }
};

TEST(Linear, ThreeInputsOneOutputOneBatch) {
  std::valarray<float> parameters = {-1, 2, -3, 4};
  auto result =
      Linear<float, 3, 1>::Fn({1, -2, 3}, LinearParameters<3, 1>(&parameters));
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 9 + 4));
}

TEST(Linear, ThreeInputsOneOutputTwoBatches) {
  std::valarray<float> parameters = {-1, 2, -3, 4};
  auto result = Linear<float, 3, 1>::Fn({1, -2, 3, -4, 5, -6},
                                        LinearParameters<3, 1>(&parameters));
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 9 + 4, 4 + 10 + 18 + 4));
}

TEST(Linear, TwoInputsThreeOutputsOneBatch) {
  std::valarray<float> parameters = {-1, 2, -3, -4, 5, -6, 7, -8, 9};
  auto result =
      Linear<float, 2, 3>::Fn({1, -2}, LinearParameters<2, 3>(&parameters));
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1 - 4 - 3, -4 - 10 - 6, 7 + 16 + 9));
}

TEST(Linear, TwoInputsThreeOutputsTwoBatches) {
  std::valarray<float> parameters = {-1, 2, -3, -4, 5, -6, 7, -8, 9};
  auto result = Linear<float, 2, 3>::Fn({1, -2, 3, -4},
                                        LinearParameters<2, 3>(&parameters));
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-8, -20, 32, -14, -38, 62));
}

TEST(LinearGradients, ParameterGradients) {
  auto result = Backprop<Linear<float, 2, 3>>::ParameterGradients(
      {1, -2, 3, -4}, {0.1, -0.2, 0.3, -0.4, 0.5, -0.6});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(-1.1, 1.4, -0.3, 1.3, -1.6, 0.3, -1.5,
                                     1.80000007, -0.3));
}

TEST(LinearGradients, InputGradients) {
  std::valarray<float> params = {-1, 2, -3, -4, 5, -6, 7, -8, 9};

  auto result = Backprop<Linear<float, 2, 3>>::InputGradients(
      LinearParameters<2, 3>(&params), {0.1, -0.2, 0.3, -0.4, 0.5, -0.6});
  EXPECT_THAT(std::vector(std::begin(result), std::end(result)),
              ::testing::ElementsAre(2.80000019, 0.2 - 1 - 2.4, 0.4 - 2 - 4.2,
                                     -0.8 + 2.5 + 4.8));
}

// TEST(LinearGradient, TwoInputsOneParameterOneBatch) {
// #error Implement me!
// }

}  // namespace
}  // namespace uchen

int main() {
  absl::InitializeLog();
  absl::SetStderrThreshold(absl::LogSeverity::kInfo);
  ::testing::InitGoogleTest();
  return RUN_ALL_TESTS();
}